from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ai_models.types import Event, TrackState


def point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Ray casting. poly is (K, 2). Points exactly on an edge may go either way,
    which does not matter for foot points that are noisy anyway."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


@dataclass
class Zone:
    name: str
    polygon: np.ndarray

    def __post_init__(self):
        self.polygon = np.asarray(self.polygon, dtype=float)

    def contains(self, x: float, y: float) -> bool:
        return point_in_polygon(x, y, self.polygon)


class ZoneIntrusionDetector:
    """Raises one event per (track, zone) visit.

    A track has to stay inside for `min_frames` consecutive frames before it
    counts. Without this a box that clips the zone edge for a single frame
    (common when someone walks past the zone) fires a false alarm. After
    the track leaves for `min_frames` frames a new visit can fire again.
    """

    def __init__(self, zones: list[Zone], min_frames: int = 5):
        self.zones = zones
        self.min_frames = min_frames
        self._inside: dict[tuple[int, str], int] = {}
        self._outside: dict[tuple[int, str], int] = {}
        self._fired: set[tuple[int, str]] = set()

    def update(self, tracks: list[TrackState], frame_idx: int) -> list[Event]:
        events = []
        for t in tracks:
            fx, fy = t.foot_point
            for z in self.zones:
                key = (t.track_id, z.name)
                if z.contains(fx, fy):
                    self._inside[key] = self._inside.get(key, 0) + 1
                    self._outside[key] = 0
                    if self._inside[key] >= self.min_frames and key not in self._fired:
                        self._fired.add(key)
                        events.append(Event("zone_intrusion", t.track_id, frame_idx, 1.0, {"zone": z.name}))
                else:
                    self._inside[key] = 0
                    self._outside[key] = self._outside.get(key, 0) + 1
                    if self._outside[key] >= self.min_frames:
                        self._fired.discard(key)
        return events
