"""Hand-written rules, used as a baseline and as half of the hybrid model.

These are the kind of rules most commercial "video analytics" ship with:
zone entry, loitering, and a speed limit. They are very precise for the
thing they look for and blind to everything else.
"""

from __future__ import annotations

import numpy as np

from ai_models.anomaly.features import _smooth
from ai_models.behavior.loitering import is_loitering
from ai_models.behavior.zones import Zone


class RuleScorer:
    name = "Rules"

    def __init__(self, zones: list[Zone], fps: float, speed_limit: float = 85.0, zone_frames: int = 5):
        self.zones = zones
        self.fps = fps
        self.speed_limit = speed_limit  # px/s; normal walkers in the sim top out ~60
        self.zone_frames = zone_frames

    def score_one(self, points: np.ndarray) -> float:
        p = _smooth(np.asarray(points, float))
        for z in self.zones:
            inside = np.array([z.contains(x, y) for x, y in p])
            if _longest_run(inside) >= self.zone_frames:
                return 1.0
        if is_loitering(p, self.fps):
            return 1.0
        lag = max(1, int(self.fps))
        if len(p) > lag:
            sp = np.linalg.norm(p[lag:] - p[:-lag], axis=1) * self.fps / lag
            if np.median(sp) > self.speed_limit:
                return 1.0
            # partial credit so the score is not a pure step function (AUROC
            # is otherwise just a single operating point)
            return float(np.clip(np.percentile(sp, 90) / self.speed_limit, 0, 1) * 0.5)
        return 0.0

    def score(self, trajs) -> np.ndarray:
        return np.array([self.score_one(t) for t in trajs])


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best
