"""Best-effort live traffic endpoint for the RailConnect Loco Pilot dashboard.

Uses RailRadar live status and station live board. Positions are route-aligned
estimates, NOT signalling data and NOT confirmation of same physical track.
"""
from __future__ import annotations

import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Query

from api.live import get_live_train_status

router = APIRouter(prefix="/loco-pilot", tags=["Loco Pilot live traffic"])
BASE_URL = "https://api.railradar.in/v1"


def _coords(loc: Any) -> Optional[tuple[float, float]]:
    if not isinstance(loc, dict):
        return None
    c = loc.get("coordinates")
    if isinstance(c, dict):
        lat, lon = c.get("lat", c.get("latitude")), c.get("lng", c.get("lon", c.get("longitude")))
        if lat is not None and lon is not None:
            try:
                return float(lat), float(lon)
            except (TypeError, ValueError):
                pass
    lat, lon = loc.get("lat", loc.get("latitude")), loc.get("lng", loc.get("lon", loc.get("longitude")))
    if lat is not None and lon is not None:
        try:
            return float(lat), float(lon)
        except (TypeError, ValueError):
            return None
    return None


def _line_coords(geometry: Any) -> list[tuple[float, float]]:
    """GeoJSON [lon,lat] to [(lat,lon)]."""
    if not isinstance(geometry, dict):
        return []
    g = geometry.get("geojson") if isinstance(geometry.get("geojson"), dict) else geometry
    if g.get("type") == "Feature":
        g = g.get("geometry") or {}
    coords = g.get("coordinates") if isinstance(g, dict) else None
    if not isinstance(coords, list):
        return []
    # Rail route geometry is expected to be a LineString; accept a single nested line.
    if coords and isinstance(coords[0], list) and coords[0] and isinstance(coords[0][0], list):
        coords = coords[0]
    out = []
    for p in coords:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                out.append((float(p[1]), float(p[0])))
            except (TypeError, ValueError):
                continue
    return out


def _project_on_line(point: tuple[float, float], line: list[tuple[float, float]]) -> Optional[dict]:
    """Project lat/lon to a polyline using local equirectangular kilometres."""
    if len(line) < 2:
        return None
    lat, lon = point
    coslat = max(0.01, math.cos(math.radians(lat)))
    def xy(p):
        return ((p[1] - lon) * 111.32 * coslat, (p[0] - lat) * 110.574)
    best = None
    walked = 0.0
    for i in range(len(line) - 1):
        a, b = line[i], line[i + 1]
        ax, ay = xy(a); bx, by = xy(b)
        seg = math.hypot(bx - ax, by - ay)
        if seg < 1e-6:
            continue
        t = max(0.0, min(1.0, -(ax * (bx - ax) + ay * (by - ay)) / (seg * seg)))
        px, py = ax + t * (bx - ax), ay + t * (by - ay)
        cross = math.hypot(px, py)
        if best is None or cross < best["cross_track_km"]:
            best = {"progress_km": walked + t * seg, "cross_track_km": cross}
        walked += seg
    return best


def _safe_train_summary(number: str, payload: dict, own_line: list[tuple[float, float]]) -> Optional[dict]:
    loc = payload.get("currentLocation") or {}
    point = _coords(loc)
    if not point:
        return None
    projection = _project_on_line(point, own_line)
    if not projection:
        return None
    # Candidate must be close to the selected train's reported route geometry.
    if projection["cross_track_km"] > 5.0:
        return None
    updated = payload.get("lastUpdatedAt")
    status = str(payload.get("status") or loc.get("status") or "unknown").lower()
    # Do not label a train moving from a timetable's speed-to-next-station field.
    speed = None
    for obj in (payload, loc, payload.get("train") or {}):
        for key in ("currentSpeedKmph", "speedKmph", "speed_kmh", "speed"):
            val = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(val, (int, float)) and 0 <= val <= 250:
                speed = float(val)
                break
        if speed is not None:
            break
    return {
        "train_number": str(payload.get("trainNumber") or (payload.get("train") or {}).get("number") or ""),
        "train_name": payload.get("trainName") or (payload.get("train") or {}).get("name") or "Unknown train",
        "status": status,
        "movement_status": "STANDING" if any(w in status for w in ("halt", "stationary", "stopped")) else ("MOVING/REPORTED RUNNING" if any(w in status for w in ("running", "departed", "enroute", "en_route")) else "UNKNOWN"),
        "speed_kmh": speed,
        "latitude": point[0], "longitude": point[1],
        "station": loc.get("stationName"),
        "station_code": loc.get("stationCode"),
        "last_updated_at": updated,
        "route_progress_km_estimate": round(projection["progress_km"], 2),
        "cross_track_km_estimate": round(projection["cross_track_km"], 2),
        "delay_minutes": payload.get("delayMinutes"),
        "source": "RailRadar live API",
        "track_verified": False,
    }


def _station_board_summary(item: Any) -> Optional[dict]:
    if not isinstance(item, dict):
        return None
    train = item.get("train") or {}
    location = item.get("currentLocation") or item.get("location") or {}
    if not isinstance(train, dict):
        train = {}
    if not isinstance(location, dict):
        location = {}

    number = train.get("number") or item.get("trainNumber") or item.get("number")
    if not number:
        return None

    return {
        "train_number": str(number),
        "train_name": train.get("name") or item.get("trainName") or "Unknown train",
        "status": item.get("status") or item.get("runningStatus") or location.get("status"),
        "station": location.get("stationName") or item.get("stationName"),
        "station_code": location.get("stationCode") or item.get("stationCode"),
        "delay_minutes": next(
            (item[key] for key in ("delayMinutes", "delay") if item.get(key) is not None),
            None,
        ),
        "last_updated_at": item.get("lastUpdatedAt") or item.get("updatedAt"),
        "journey_date": _board_journey_date(item),
    }


def _board_journey_date(item: dict) -> Optional[str]:
    train = item.get("train") or {}
    if not isinstance(train, dict):
        train = {}
    for source in (item, train):
        for key in ("journeyDate", "journey_date", "serviceDate", "service_date", "originDate", "origin_date"):
            value = source.get(key)
            if not isinstance(value, str):
                continue
            candidate = value[:10]
            try:
                return datetime.strptime(candidate, "%Y-%m-%d").date().isoformat()
            except ValueError:
                continue
    return None


def _classify_candidate_run(
    candidate_run: dict,
    own_line: list[tuple[float, float]],
    own_progress_km: float,
) -> tuple[Optional[dict], Optional[dict]]:
    number = candidate_run["train_number"]
    journey_date = candidate_run["journey_date"]
    try:
        payload = get_live_train_status(
            number,
            journey_date=journey_date,
            include_coordinates=True,
            include_geometry=True,
            timeout_seconds=10,
        )
    except Exception as exc:
        return None, {
            "train_number": number,
            "journey_date": journey_date,
            "reason": f"Live status unavailable: {type(exc).__name__}",
        }

    candidate = _safe_train_summary(number, payload, own_line)
    if not candidate:
        return None, {
            "train_number": number,
            "journey_date": journey_date,
            "reason": "No usable live coordinates or not close enough to selected route geometry",
        }

    delta = candidate["route_progress_km_estimate"] - own_progress_km
    if abs(delta) < 0.3:
        return None, {
            "train_number": number,
            "journey_date": journey_date,
            "reason": "Route progress too close to classify",
        }

    candidate["gap_km_estimate"] = round(abs(delta), 2)
    candidate["journey_date"] = journey_date
    candidate["relative_position"] = "AHEAD_ON_ROUTE_ESTIMATE" if delta > 0 else "BEHIND_ON_ROUTE_ESTIMATE"
    candidate["classification_note"] = "Route-aligned estimate only; same physical track is NOT verified"
    return candidate, None


@router.get("/stations/{station_code}")
def get_loco_pilot_station_board(
    station_code: str,
    hours: int = Query(4, ge=1, le=24),
):
    """Return provider-reported station traffic; physical track is unknown."""
    code = station_code.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{2,6}", code):
        raise HTTPException(status_code=422, detail="Invalid station code")

    load_dotenv(override=True)
    key = os.getenv("RAILRADAR_API_KEY")
    if not key:
        raise HTTPException(status_code=500, detail="RAILRADAR_API_KEY is missing from .env")

    try:
        response = requests.get(
            f"{BASE_URL}/stations/{code}/live",
            headers={"Authorization": f"Bearer {key}"},
            params={"hours": hours},
            timeout=15,
        )
        response.raise_for_status()
        board = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not fetch live station board for {code}: {type(exc).__name__}",
        ) from exc

    if not isinstance(board, dict) or not board.get("success", True):
        message = board.get("message", "Station board request failed") if isinstance(board, dict) else "Invalid station board response"
        raise HTTPException(status_code=502, detail=f"Could not fetch live station board for {code}: {message}")

    data = board.get("data") or {}
    board_trains = data.get("trains", []) if isinstance(data, dict) else None
    if not isinstance(board_trains, list):
        raise HTTPException(status_code=502, detail=f"Station board response for {code} has an invalid shape")

    trains = [
        summary for item in board_trains
        if (summary := _station_board_summary(item)) is not None
    ]
    return {
        "station_code": code,
        "as_of": datetime.now(timezone.utc).isoformat(),
        "hours": hours,
        "train_count": len(trains),
        "trains": trains,
        "data_note": "Provider-reported station board; the physical track is not identified.",
    }


@router.get("/live/{train_number}")
def get_loco_pilot_live_traffic(
    train_number: str,
    journey_date: Optional[str] = Query(None, alias="date"),
    max_candidates: int = Query(4, ge=1, le=8),
):
    """Return live own-train status and route-near train candidates.

    Ahead/behind are route-progress estimates only; no track occupancy or
    collision-avoidance guarantee is implied.
    """
    if journey_date:
        try:
            journey_date = datetime.strptime(journey_date, "%Y-%m-%d").date().isoformat()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Journey date must use YYYY-MM-DD.") from exc

    try:
        own = get_live_train_status(
            str(train_number),
            journey_date=journey_date,
            include_coordinates=True,
            include_geometry=True,
            timeout_seconds=10,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch selected train live status: {exc}") from exc

    own_loc = own.get("currentLocation") or {}
    own_point = _coords(own_loc)
    own_line = _line_coords(own.get("geometry"))
    if not own_point:
        raise HTTPException(status_code=502, detail="RailRadar did not return usable coordinates for the selected train")
    if len(own_line) < 2:
        raise HTTPException(status_code=502, detail="RailRadar did not return usable route geometry; cannot estimate ahead/behind")
    own_proj = _project_on_line(own_point, own_line)
    if not own_proj:
        raise HTTPException(status_code=502, detail="Could not project selected train onto its route geometry")

    station_code = own_loc.get("stationCode")
    if not station_code:
        raise HTTPException(status_code=502, detail="No current station code returned; cannot discover station-board candidates")

    load_dotenv(override=True)
    key = os.getenv("RAILRADAR_API_KEY")
    if not key:
        raise HTTPException(status_code=500, detail="RAILRADAR_API_KEY is missing from .env")
    try:
        response = requests.get(
            f"{BASE_URL}/stations/{station_code}/live",
            headers={"Authorization": f"Bearer {key}"},
            params={"hours": 4}, timeout=10,
        )
        response.raise_for_status()
        board = response.json()
        if not board.get("success", True):
            raise RuntimeError(board.get("message", "Station board request failed"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch live station board for {station_code}: {exc}") from exc

    data = board.get("data") or {}
    board_trains = data.get("trains") or []
    candidate_runs = []
    seen_candidate_runs = set()
    for item in board_trains:
        if not isinstance(item, dict):
            continue
        train = item.get("train") or {}
        if not isinstance(train, dict):
            train = {}
        n = str(train.get("number") or item.get("trainNumber") or "")
        candidate_date = _board_journey_date(item)
        run_key = (n, candidate_date)
        if not n or run_key in seen_candidate_runs:
            continue
        if n == str(train_number) and (not candidate_date or candidate_date == journey_date):
            continue
        seen_candidate_runs.add(run_key)
        candidate_runs.append({"train_number": n, "journey_date": candidate_date})
    candidate_runs = candidate_runs[:max_candidates]

    own_summary = _safe_train_summary(str(train_number), own, own_line)
    if own_summary is None:
        own_summary = {
            "train_number": str(train_number), "train_name": own.get("trainName"),
            "status": own.get("status"), "movement_status": str(own.get("status") or "UNKNOWN").upper(),
            "speed_kmh": None, "latitude": own_point[0], "longitude": own_point[1],
            "station": own_loc.get("stationName"), "station_code": station_code,
            "last_updated_at": own.get("lastUpdatedAt"),
            "route_progress_km_estimate": round(own_proj["progress_km"], 2),
            "cross_track_km_estimate": round(own_proj["cross_track_km"], 2),
            "delay_minutes": own.get("delayMinutes"), "source": "RailRadar live API", "track_verified": False,
        }
    own_summary["journey_date"] = journey_date

    ahead, behind, skipped = [], [], []
    if candidate_runs:
        with ThreadPoolExecutor(max_workers=min(4, len(candidate_runs))) as executor:
            futures = {
                executor.submit(
                    _classify_candidate_run,
                    candidate_run,
                    own_line,
                    own_summary["route_progress_km_estimate"],
                ): candidate_run
                for candidate_run in candidate_runs
            }
            for future in as_completed(futures):
                candidate, reason = future.result()
                if reason:
                    skipped.append(reason)
                elif candidate:
                    (ahead if candidate["relative_position"] == "AHEAD_ON_ROUTE_ESTIMATE" else behind).append(candidate)

    ahead.sort(key=lambda x: x["gap_km_estimate"])
    behind.sort(key=lambda x: x["gap_km_estimate"])
    return {
        "mode": "REAL_RAILRADAR_DATA",
        "as_of": datetime.now(timezone.utc).isoformat(),
        "journey_date": journey_date,
        "own_train": own_summary,
        "route_geometry": [{"latitude": lat, "longitude": lon} for lat, lon in own_line],
        "route_stops": own.get("route") if isinstance(own.get("route"), list) else [],
        "ahead": ahead[:3], "behind": behind[:3],
        "station_board_trains": [
            summary for item in board_trains
            if (summary := _station_board_summary(item)) is not None
        ],
        "candidates_checked": len(candidate_runs),
        "candidates_skipped": skipped,
        "station_board_station": station_code,
        "data_freshness_note": "Check each last_updated_at field; stale data may not reflect current position.",
        "safety_note": "Not railway signalling, track-occupancy, or collision-avoidance data. Physical track identity is not verified.",
    }
