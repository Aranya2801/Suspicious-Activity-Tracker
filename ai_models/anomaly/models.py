"""One-class anomaly scorers. All are trained on normal trajectories only.

Every detector has fit(X) and score(X) -> higher means more anomalous.
`calibrate` turns raw scores into an empirical tail probability against
held-out normal scores, which is what lets the hybrid detector combine
scores that live on very different scales.
"""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


class _Scaled:
    def __init__(self):
        self.scaler = StandardScaler()

    def fit(self, X):
        Z = self.scaler.fit_transform(np.log1p(np.abs(X)) * np.sign(X))
        self._fit(Z)
        return self

    def score(self, X):
        return self._score(self.scaler.transform(np.log1p(np.abs(X)) * np.sign(X)))


class IForest(_Scaled):
    """Isolation Forest (Liu, Ting & Zhou 2008). 300 trees rather than the
    default 100 because score variance between seeds was noticeably lower."""

    name = "IForest"

    def __init__(self, n_estimators=300, seed=0):
        super().__init__()
        self.m = IsolationForest(n_estimators=n_estimators, random_state=seed)

    def _fit(self, Z):
        self.m.fit(Z)

    def _score(self, Z):
        return -self.m.score_samples(Z)


class LOF(_Scaled):
    name = "LOF"

    def __init__(self, k=35):
        super().__init__()
        self.m = LocalOutlierFactor(n_neighbors=k, novelty=True)

    def _fit(self, Z):
        self.m.fit(Z)

    def _score(self, Z):
        return -self.m.score_samples(Z)


class OCSVM(_Scaled):
    name = "OC-SVM"

    def __init__(self, nu=0.05):
        super().__init__()
        self.m = OneClassSVM(nu=nu, gamma="scale")

    def _fit(self, Z):
        self.m.fit(Z)

    def _score(self, Z):
        return -self.m.score_samples(Z)


class Mahalanobis(_Scaled):
    """Single Gaussian with shrunk covariance. Embarrassingly simple, but a
    good sanity baseline: if a fancy model can't beat this, the features
    are doing all the work."""

    name = "Gaussian"

    def _fit(self, Z):
        self.cov = LedoitWolf().fit(Z)

    def _score(self, Z):
        return self.cov.mahalanobis(Z)


class Ensemble:
    """Average of several detectors, each normalised by its own training
    scores (median / MAD), so no single one dominates by scale.

    The reason for this one: the RBF one-class SVM is the best ranker near
    the boundary, but it saturates far from the data (every kernel term
    goes to ~0), so a person circling five times scores about the same as
    a borderline case. The Gaussian score keeps growing with distance.
    Averaging the two keeps the SVM's ranking near the boundary and the
    Gaussian's sense of "how far out".
    """

    def __init__(self, members=None):
        self.members = members if members is not None else [OCSVM(), Mahalanobis()]
        self.name = "Ensemble(" + "+".join(m.name for m in self.members) + ")"

    def fit(self, X):
        self._norm = []
        for m in self.members:
            s = m.fit(X).score(X)
            med = np.median(s)
            self._norm.append((med, np.median(np.abs(s - med)) * 1.4826 + 1e-9))
        return self

    def score(self, X):
        return np.mean([(m.score(X) - a) / b for m, (a, b) in zip(self.members, self._norm)], axis=0)


class TrajectoryAE:
    """Small MLP autoencoder on resampled trajectories (shape_vector).
    Score is reconstruction error. Works on raw shape, so it does not need
    hand-made features, but it also has no notion of absolute speed beyond
    what fits in 32 time samples."""

    name = "Autoencoder"

    def __init__(self, hidden=(64, 12, 64), seed=0):
        self.scaler = StandardScaler()
        self.m = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="tanh",
            alpha=1e-3,
            max_iter=600,
            early_stopping=True,
            random_state=seed,
        )

    def fit(self, X):
        Z = self.scaler.fit_transform(X)
        self.m.fit(Z, Z)
        return self

    def score(self, X):
        Z = self.scaler.transform(X)
        return ((self.m.predict(Z) - Z) ** 2).mean(axis=1)


def calibrate(train_scores: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Map raw scores to "fraction of normal tracks that score lower".

    0.99 means more unusual than 99% of normal traffic. Between calibration
    points the ECDF is linearly interpolated. Above the largest calibration
    score it decays exponentially toward 1 instead of being clipped: my
    first version clipped, and then every strong anomaly got the same
    value, which wrecked the ranking at low false-alarm rates.
    """
    ref = np.sort(np.asarray(train_scores, float))
    n = len(ref)
    scores = np.asarray(scores, float)
    levels = np.arange(1, n + 1) / (n + 1)
    p = np.interp(scores, ref, levels, left=0.0)
    top = ref[-max(2, n // 10) :]
    scale = max(float(top.std()), 1e-6)
    above = scores > ref[-1]
    p[above] = 1.0 - (1.0 / (n + 1)) / (1.0 + (scores[above] - ref[-1]) / scale)
    return p


def save(model, path: str) -> None:
    joblib.dump(model, path)


def load(path: str):
    return joblib.load(path)
