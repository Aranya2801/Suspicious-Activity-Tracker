from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from ai_models.types import Event, TrackState


class LoiteringDetector:
    """Flags a track that stays inside a small area for too long.

    Looks at the last `window_s` seconds of foot points. If all of them sit
    within `radius_px` of their mean, the person has not really gone
    anywhere in that time. Using the max distance to the mean (instead of
    the start-to-end displacement) matters: someone pacing back and forth
    has ~0 net displacement but is still loitering, and someone who walked
    in a big circle back to the start is not.

    Short stops (waiting at a crossing, checking a phone) are normal, so
    window_s should be well above a typical stop. 20 s worked on the
    simulator where normal stops are 2-6 s.
    """

    def __init__(self, fps: float, window_s: float = 20.0, radius_px: float = 45.0, cooldown_s: float = 30.0):
        self.fps = fps
        self.window = max(2, int(round(window_s * fps)))
        self.radius = radius_px
        self.cooldown = int(round(cooldown_s * fps))
        self._pts: dict[int, deque] = defaultdict(lambda: deque(maxlen=self.window))
        self._last_fired: dict[int, int] = {}

    def update(self, tracks: list[TrackState], frame_idx: int) -> list[Event]:
        events = []
        for t in tracks:
            buf = self._pts[t.track_id]
            buf.append(t.foot_point)
            if len(buf) < self.window:
                continue
            last = self._last_fired.get(t.track_id)
            if last is not None and frame_idx - last < self.cooldown:
                continue
            pts = np.asarray(buf)
            spread = np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1))
            if spread <= self.radius:
                self._last_fired[t.track_id] = frame_idx
                events.append(
                    Event(
                        "loitering",
                        t.track_id,
                        frame_idx,
                        float(1.0 - spread / self.radius),
                        {"seconds": len(buf) / self.fps, "spread_px": round(float(spread), 1)},
                    )
                )
        return events

    def forget(self, track_id: int) -> None:
        self._pts.pop(track_id, None)
        self._last_fired.pop(track_id, None)


def is_loitering(points: np.ndarray, fps: float, window_s: float = 20.0, radius_px: float = 45.0) -> bool:
    """Offline version for a whole trajectory (used by the rule baseline)."""
    w = int(round(window_s * fps))
    if len(points) < w:
        return False
    # stride of a quarter window is plenty, the condition is not that sharp
    for s in range(0, len(points) - w + 1, max(1, w // 4)):
        seg = points[s : s + w]
        if np.max(np.linalg.norm(seg - seg.mean(axis=0), axis=1)) <= radius_px:
            return True
    return False
