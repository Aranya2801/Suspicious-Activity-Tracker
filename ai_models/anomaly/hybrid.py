"""The model the pipeline actually uses: rules + a calibrated one-class model.

score = max(rule hit, P(normal score < this score))

Rules catch the things operators explicitly configured (zones, loitering)
with no false positives to speak of; the learned part catches whatever
is unusual for this camera that nobody wrote a rule for. Calibration
against held-out normal tracks puts both on a 0-1 scale, and gives the
threshold a plain meaning: 0.99 = rarer than 99% of normal tracks.
"""

from __future__ import annotations

import copy

import numpy as np

from ai_models.anomaly.features import FeatureExtractor
from ai_models.anomaly.models import OCSVM, calibrate
from ai_models.anomaly.rules import RuleScorer
from ai_models.behavior.zones import Zone


class HybridModel:
    def __init__(self, zones: list[Zone], fps: float, detector=None, use_context: bool = True, seed: int = 0):
        self.fps = fps
        self.features = FeatureExtractor(fps, use_context=use_context, seed=seed)
        self.detector = detector if detector is not None else OCSVM()
        self.rules = RuleScorer(zones, fps)
        self.seed = seed
        self._cal = None

    def fit(
        self,
        normal_trajs: list[np.ndarray],
        folds: int = 5,
        crops_per_track: int = 0,
        min_crop_s: float = 2.0,
    ) -> HybridModel:
        """Fit on normal trajectories.

        Calibration scores are out-of-fold: each track is scored by a model
        fitted on the other folds, then the final model is fitted on
        everything. The first version held out a fixed 20-25% for
        calibration instead, which was fine with 1000 simulated tracks but
        left ~40 calibration tracks on a short real calibration video, too
        few for a 0.99 threshold to mean anything.

        crops_per_track > 0 adds random sub-trajectories of each normal
        track. Use it when the model will score tracker output but was
        trained on complete trajectories: real tracks get cut by occlusions
        and missed detections, and a model that only ever saw full walks
        flags every short fragment.
        """
        rng = np.random.default_rng(self.seed)
        min_len = int(min_crop_s * self.fps)
        idx = rng.permutation(len(normal_trajs))
        cal_scores = []
        for f in range(folds):
            held = [normal_trajs[i] for i in idx[f::folds]]
            rest = [normal_trajs[i] for i in np.setdiff1d(idx, idx[f::folds])]
            if crops_per_track:
                rest = rest + random_crops(rest, crops_per_track, min_len, rng)
                held = held + random_crops(held, crops_per_track, min_len, rng)
            fe = copy.deepcopy(self.features)
            det = copy.deepcopy(self.detector)
            det.fit(fe.fit_transform(rest))
            cal_scores.append(det.score(fe.transform(held)))
        self._cal = np.concatenate(cal_scores)

        train = list(normal_trajs)
        if crops_per_track:
            train = train + random_crops(train, crops_per_track, min_len, rng)
        X = self.features.fit_transform(train)
        self.detector.fit(X)
        self._med = np.median(X, axis=0)
        # MAD is 0 for features that are 0 for most people (stop_frac...),
        # so fall back to a fraction of the std for those
        self._scale = np.maximum(np.median(np.abs(X - self._med), axis=0) * 1.4826, 0.5 * X.std(axis=0)) + 1e-6
        return self

    def ml_score(self, trajs) -> np.ndarray:
        return calibrate(self._cal, self.detector.score(self.features.transform(trajs)))

    def score(self, trajs) -> np.ndarray:
        rule = self.rules.score(trajs)
        return np.maximum(self.ml_score(trajs), (rule >= 1.0).astype(float))

    def explain(self, traj: np.ndarray, top: int = 3) -> list[tuple[str, float]]:
        """Features furthest from normal, in robust z-score units.
        Crude, but it is what an operator reading an alert wants to know."""
        x = self.features.transform([traj])[0]
        z = (x - self._med) / self._scale
        order = np.argsort(-np.abs(z))[:top]
        return [(self.features.names[i], round(float(z[i]), 2)) for i in order]


def random_crops(trajs, k: int, min_len: int, rng) -> list[np.ndarray]:
    out = []
    for t in trajs:
        n = len(t)
        if n <= min_len:
            continue
        for _ in range(k):
            L = int(rng.integers(min_len, n + 1))
            s = int(rng.integers(0, n - L + 1))
            out.append(t[s : s + L])
    return out
