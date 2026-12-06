import shutil
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.db import get_db
from backend.app.models import Camera, Job, Zone
from backend.app.schemas import CameraIn, CameraOut, JobOut, ZoneIn, ZoneOut
from backend.app.security import admin_only, current_user
from backend.app.services import analyzer

router = APIRouter(prefix="/api/cameras", tags=["cameras"])

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def _out(cam: Camera) -> CameraOut:
    o = CameraOut.model_validate(cam)
    o.calibrated = bool(cam.model_path)
    return o


def _get(db: Session, camera_id: int) -> Camera:
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(404, "camera not found")
    return cam


@router.get("", response_model=list[CameraOut])
def list_cameras(db: Session = Depends(get_db), _=Depends(current_user)):
    return [_out(c) for c in db.scalars(select(Camera).order_by(Camera.id))]


@router.post("", response_model=CameraOut, status_code=201)
def create_camera(body: CameraIn, db: Session = Depends(get_db), _=Depends(admin_only)):
    cam = Camera(**body.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    return _out(cam)


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(camera_id: int, db: Session = Depends(get_db), _=Depends(current_user)):
    return _out(_get(db, camera_id))


@router.delete("/{camera_id}", status_code=204)
def delete_camera(camera_id: int, db: Session = Depends(get_db), _=Depends(admin_only)):
    db.delete(_get(db, camera_id))
    db.commit()


@router.post("/{camera_id}/zones", response_model=ZoneOut, status_code=201)
def add_zone(camera_id: int, body: ZoneIn, db: Session = Depends(get_db), _=Depends(admin_only)):
    cam = _get(db, camera_id)
    z = Zone(camera_id=cam.id, name=body.name, polygon=[list(p) for p in body.polygon])
    db.add(z)
    db.commit()
    db.refresh(z)
    return z


@router.delete("/{camera_id}/zones/{zone_id}", status_code=204)
def delete_zone(camera_id: int, zone_id: int, db: Session = Depends(get_db), _=Depends(admin_only)):
    z = db.get(Zone, zone_id)
    if z is None or z.camera_id != camera_id:
        raise HTTPException(404, "zone not found")
    db.delete(z)
    db.commit()


def _save_upload(f: UploadFile) -> str:
    ext = "." + (f.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type, use one of {sorted(VIDEO_EXT)}")
    # never use the client's filename for the path
    path = get_settings().data_dir / "videos" / f"{uuid.uuid4().hex}{ext}"
    with open(path, "wb") as out:
        shutil.copyfileobj(f.file, out)
    return str(path)


def _start(kind, camera_id, video, bg, db):
    cam = _get(db, camera_id)
    job = Job(camera_id=cam.id, kind=kind, video_path=_save_upload(video))
    db.add(job)
    db.commit()
    db.refresh(job)
    bg.add_task(analyzer.analyze if kind == "analyze" else analyzer.calibrate, job.id)
    return job


@router.post("/{camera_id}/analyze", response_model=JobOut, status_code=202)
def analyze(
    camera_id: int,
    bg: BackgroundTasks,
    video: UploadFile = File(...),
    db: Session = Depends(get_db),
    _=Depends(current_user),
):
    return _start("analyze", camera_id, video, bg, db)


@router.post("/{camera_id}/calibrate", response_model=JobOut, status_code=202)
def calibrate(
    camera_id: int,
    bg: BackgroundTasks,
    video: UploadFile = File(...),
    db: Session = Depends(get_db),
    _=Depends(admin_only),
):
    """Upload a video of normal activity for this camera; fits its anomaly model."""
    return _start("calibrate", camera_id, video, bg, db)
