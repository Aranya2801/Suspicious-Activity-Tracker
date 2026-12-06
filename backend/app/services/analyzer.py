"""Runs the AI pipeline over an uploaded video and stores the results.

These run as FastAPI background tasks, which is fine for one machine and a
handful of cameras. For live RTSP streams you would put this loop in a
separate worker process per camera; the code below would not change much.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import cv2
import numpy as np

from ai_models.anomaly import OCSVM, HybridModel
from ai_models.anomaly.models import load, save
from ai_models.behavior import Zone as ZoneGeom
from ai_models.detection import MotionDetector
from ai_models.pipeline import Pipeline
from ai_models.tracking import SortTracker, track_points
from backend.app.config import get_settings
from backend.app.db import SessionLocal
from backend.app.models import Camera, Event, Job

log = logging.getLogger("sat.analyzer")


def make_detector():
    if os.environ.get("SAT_DETECTOR", "motion") == "yolo":
        from ai_models.detection import YoloDetector

        return YoloDetector(os.environ.get("YOLO_WEIGHTS", "yolov8n.pt"))
    return MotionDetector()


def _frames(path: str):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open video {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def _zones(cam: Camera) -> list[ZoneGeom]:
    return [ZoneGeom(z.name, np.array(z.polygon, dtype=float)) for z in cam.zones]


def _finish(db, job: Job, status: str, message: str = ""):
    job.status = status
    job.message = message[:500]
    job.finished_at = datetime.now(timezone.utc)
    db.commit()


def analyze(job_id: int) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        cam = db.get(Camera, job.camera_id)
        job.status = "running"
        db.commit()

        model = load(cam.model_path) if cam.model_path and os.path.exists(cam.model_path) else None
        pipe = Pipeline(
            cam.fps,
            zones=_zones(cam),
            detector=make_detector(),
            anomaly_model=model,
            anomaly_threshold=get_settings().anomaly_threshold,
        )
        n = 0
        found = []
        for frame in _frames(job.video_path):
            found += pipe.process_frame(frame)
            n += 1
        found += pipe.finish()

        for e in found:
            db.add(
                Event(
                    camera_id=cam.id,
                    job_id=job.id,
                    kind=e.kind,
                    track_id=e.track_id,
                    frame_idx=e.frame_idx,
                    video_time_s=round(e.frame_idx / cam.fps, 2),
                    score=e.score,
                    details=e.details,
                )
            )
        job.frames = n
        note = "" if model else "camera not calibrated, only zone and loitering rules were used"
        _finish(db, job, "done", f"{len(found)} events. {note}".strip())
    except Exception as exc:  # job must not stay "running" forever
        log.exception("analysis job %s failed", job_id)
        db.rollback()
        _finish(db, db.get(Job, job_id), "failed", str(exc))
    finally:
        db.close()


def calibrate(job_id: int, min_track_s: float = 2.0) -> None:
    """Fit the camera's anomaly model on footage of normal activity.

    The model is trained on tracker output from this camera, not on clean
    trajectories; experiment 3 in the README shows why that matters.
    """
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        cam = db.get(Camera, job.camera_id)
        job.status = "running"
        db.commit()

        det = make_detector()
        tracker = SortTracker(max_age=int(cam.fps * 0.5))
        min_len = int(min_track_s * cam.fps)
        tracks, n, size = [], 0, None
        for frame in _frames(job.video_path):
            size = size or (frame.shape[1], frame.shape[0])
            tracker.update(det(frame))
            tracks += tracker.pop_finished(min_len=min_len)
            n += 1
        tracks += tracker.flush()
        trajs = [p for p in (track_points(t, size) for t in tracks) if len(p) >= min_len]
        job.frames = n

        if len(trajs) < 40:
            _finish(
                db, job, "failed", f"only {len(trajs)} usable tracks, need at least 40. Upload a longer normal video."
            )
            return

        model = HybridModel(_zones(cam), cam.fps, detector=OCSVM()).fit(trajs)
        path = str(get_settings().data_dir / "models" / f"camera_{cam.id}.joblib")
        save(model, path)
        cam.model_path = path
        _finish(db, job, "done", f"model fitted on {len(trajs)} tracks")
    except Exception as exc:
        log.exception("calibration job %s failed", job_id)
        db.rollback()
        _finish(db, db.get(Job, job_id), "failed", str(exc))
    finally:
        db.close()
