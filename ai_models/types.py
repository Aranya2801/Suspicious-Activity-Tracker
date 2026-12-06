from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One bounding box from a detector, in pixel coords (x1, y1, x2, y2)."""

    box: np.ndarray
    score: float = 1.0
    label: str = "person"
    # only set by the simulated detector, used for evaluation
    gt_id: int | None = None

    @property
    def foot_point(self) -> tuple[float, float]:
        # bottom-centre of the box. For people seen from a raised camera this
        # is a much better proxy for ground position than the box centre.
        x1, y1, x2, y2 = self.box
        return (float(x1 + x2) / 2.0, float(y2))


@dataclass
class TrackState:
    """Snapshot of a confirmed track handed out by the tracker each frame."""

    track_id: int
    box: np.ndarray
    age: int
    hits: int
    gt_id: int | None = None

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (float(x1 + x2) / 2.0, float(y2))


@dataclass
class Event:
    kind: str  # zone_intrusion | loitering | anomaly
    track_id: int
    frame_idx: int
    score: float = 1.0
    details: dict = field(default_factory=dict)
