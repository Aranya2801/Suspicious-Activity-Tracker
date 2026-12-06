from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.db import get_db
from backend.app.models import Event, Job
from backend.app.schemas import EventOut, EventReview, JobOut
from backend.app.security import current_user

router = APIRouter(prefix="/api", tags=["events"])


@router.get("/events", response_model=list[EventOut])
def list_events(
    camera_id: int | None = None,
    kind: str | None = None,
    status: str | None = None,
    min_score: float = 0.0,
    limit: int = Query(100, le=1000),
    offset: int = 0,
    db: Session = Depends(get_db),
    _=Depends(current_user),
):
    q = select(Event).where(Event.score >= min_score)
    if camera_id is not None:
        q = q.where(Event.camera_id == camera_id)
    if kind:
        q = q.where(Event.kind == kind)
    if status:
        q = q.where(Event.status == status)
    q = q.order_by(Event.created_at.desc(), Event.id.desc()).limit(limit).offset(offset)
    return list(db.scalars(q))


@router.patch("/events/{event_id}", response_model=EventOut)
def review_event(event_id: int, body: EventReview, db: Session = Depends(get_db), _=Depends(current_user)):
    ev = db.get(Event, event_id)
    if ev is None:
        raise HTTPException(404, "event not found")
    ev.status = body.status
    ev.note = body.note
    db.commit()
    return ev


@router.get("/stats")
def stats(db: Session = Depends(get_db), _=Depends(current_user)):
    by_kind = dict(db.execute(select(Event.kind, func.count()).group_by(Event.kind)).all())
    by_status = dict(db.execute(select(Event.status, func.count()).group_by(Event.status)).all())
    # share of reviewed alerts that operators confirmed; the number to watch
    # when tuning the threshold
    reviewed = by_status.get("confirmed", 0) + by_status.get("dismissed", 0)
    precision = by_status.get("confirmed", 0) / reviewed if reviewed else None
    return {"by_kind": by_kind, "by_status": by_status, "reviewed_precision": precision}


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: int, db: Session = Depends(get_db), _=Depends(current_user)):
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job
