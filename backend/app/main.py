"""FastAPI app.

JWT_SECRET_KEY=change-me uvicorn backend.app.main:app --reload
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from backend.app.api import auth, cameras, events
from backend.app.config import get_settings
from backend.app.db import init_db

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db(get_settings().database_url)
    yield


app = FastAPI(title="Suspicious Activity Tracker", version="0.2.0", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(cameras.router)
app.include_router(events.router)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")
