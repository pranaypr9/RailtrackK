"""Compatibility entry point for the RailConnect FastAPI application.

Run the API with:
    python -m uvicorn api.main:app --reload --port 8001
"""
from pathlib import Path

from fastapi.responses import FileResponse

from api.loco_pilot_live import router as loco_pilot_live_router
from .main_ALL_TRAINS import app

app.include_router(loco_pilot_live_router)

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"

@app.get("/loco-pilot.html", include_in_schema=False)
def loco_pilot_page():
    return FileResponse(DASHBOARD_DIR / "loco-pilot.html")


__all__ = ["app"]
