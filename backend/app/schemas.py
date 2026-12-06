from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)
    role: str = "operator"

    @field_validator("role")
    @classmethod
    def _role(cls, v):
        if v not in ("admin", "operator"):
            raise ValueError("role must be admin or operator")
        return v


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    username: str
    role: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ZoneIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    polygon: list[tuple[float, float]]

    @field_validator("polygon")
    @classmethod
    def _poly(cls, v):
        if len(v) < 3:
            raise ValueError("a zone needs at least 3 points")
        return v


class ZoneOut(ZoneIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    location: str = ""
    fps: float = Field(default=10.0, gt=0, le=120)


class CameraOut(CameraIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    zones: list[ZoneOut] = []
    calibrated: bool = False


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    camera_id: int
    kind: str
    status: str
    frames: int
    message: str
    created_at: datetime
    finished_at: datetime | None


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    camera_id: int
    job_id: int | None
    kind: str
    track_id: int
    frame_idx: int
    video_time_s: float
    score: float
    details: dict
    status: str
    note: str
    created_at: datetime


class EventReview(BaseModel):
    status: str
    note: str = ""

    @field_validator("status")
    @classmethod
    def _status(cls, v):
        if v not in ("new", "confirmed", "dismissed"):
            raise ValueError("status must be new, confirmed or dismissed")
        return v
