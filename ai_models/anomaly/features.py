"""Turn a trajectory (T x 2 foot points) into fixed-length feature vectors.

Three groups:

kinematic  - how the person moves: speeds, turning, stops, how much ground
             they cover. Position-free, so it transfers between cameras.
context    - where and in which direction they move, scored against a
             ScenePrior fitted on normal traffic for this camera. Needed for
             anomalies that are only odd *here* (wrong way down a one-way
             walkway, walking into a place nobody goes).
shape      - the trajectory itself resampled to a fixed number of points,
             for the autoencoder.
"""

from __future__ import annotations

import numpy as np

KINEMATIC_NAMES = [
    "duration_s",
    "path_len",
    "net_disp",
    "straightness",
    "speed_mean",
    "speed_std",
    "speed_p95",
    "accel_p95",
    "turn_rate_mean",
    "sharp_turns_per_10s",
    "stop_frac",
    "gyration_radius",
    "min_spread_20s",
    "winding",
]
CONTEXT_NAMES = ["occ_nll_mean", "occ_nll_max", "flow_nll_mean", "flow_nll_max"]


def _smooth(points: np.ndarray, k: int = 5) -> np.ndarray:
    if len(points) < k:
        return points
    kernel = np.ones(k) / k
    pad = k // 2
    p = np.pad(points, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, i], kernel, mode="valid") for i in range(2)], axis=1)


def kinematic_features(points: np.ndarray, fps: float) -> np.ndarray:
    p = _smooth(np.asarray(points, dtype=float))
    n = len(p)
    if n < 3:
        return np.zeros(len(KINEMATIC_NAMES))

    v = np.diff(p, axis=0) * fps  # px/s
    speed = np.linalg.norm(v, axis=1)
    acc = np.abs(np.diff(speed)) * fps if len(speed) > 1 else np.zeros(1)
    path_len = float(speed.sum() / fps)
    net = float(np.linalg.norm(p[-1] - p[0]))

    # turning: heading change between ~1 s apart displacement vectors, only
    # where the person is actually moving (heading of a standing person is noise)
    lag = max(1, int(fps))
    d = p[lag:] - p[:-lag]
    moving = np.linalg.norm(d, axis=1) > 5.0 * lag / fps  # faster than ~5 px/s
    heading = np.arctan2(d[:, 1], d[:, 0])
    dh = np.angle(np.exp(1j * (heading[lag:] - heading[:-lag])))
    mv = moving[lag:] & moving[:-lag]
    dh = dh[mv] if mv.any() else np.zeros(1)
    duration = n / fps

    # signed rotation using per-step headings; |winding| ~ number of full loops
    step_h = np.arctan2(v[:, 1], v[:, 0])
    step_dh = np.angle(np.exp(1j * np.diff(step_h)))
    step_mv = (speed[1:] > 5) & (speed[:-1] > 5)
    winding = abs(step_dh[step_mv].sum()) / (2 * np.pi) if step_mv.any() else 0.0

    w = int(20 * fps)
    if n >= w:
        spreads = [
            np.max(np.linalg.norm(p[s : s + w] - p[s : s + w].mean(0), axis=1))
            for s in range(0, n - w + 1, max(1, w // 4))
        ]
        min_spread = float(min(spreads))
    else:
        min_spread = float(np.max(np.linalg.norm(p - p.mean(0), axis=1))) * w / n  # extrapolate

    return np.array(
        [
            duration,
            path_len,
            net,
            net / max(path_len, 1e-6),
            speed.mean(),
            speed.std(),
            np.percentile(speed, 95),
            np.percentile(acc, 95),
            np.abs(dh).mean(),
            (np.abs(dh) > np.pi / 4).sum() / lag / duration * 10,
            (speed < 8).mean(),
            float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean())),
            min_spread,
            winding,
        ]
    )


class ScenePrior:
    """Where people usually are, and which way they usually go there.

    Grid over the image; per cell a visit count and a histogram of motion
    directions (8 bins). Both are Laplace-smoothed. Scoring a trajectory
    gives the mean and worst-window negative log likelihood of its cells and
    of its directions given the cells. This is a simple version of the
    occupancy / flow models in the trajectory clustering literature (e.g.
    Morris & Trivedi 2008), and it is cheap to refit per camera.
    """

    def __init__(self, width: int = 640, height: int = 480, cell: int = 40, n_dir: int = 8, alpha: float = 1.0):
        self.gw, self.gh = int(np.ceil(width / cell)), int(np.ceil(height / cell))
        self.cell = cell
        self.n_dir = n_dir
        self.alpha = alpha
        self.occ = np.zeros((self.gh, self.gw))
        self.flow = np.zeros((self.gh, self.gw, n_dir))

    def _cells(self, p):
        cx = np.clip((p[:, 0] // self.cell).astype(int), 0, self.gw - 1)
        cy = np.clip((p[:, 1] // self.cell).astype(int), 0, self.gh - 1)
        return cy, cx

    def _dirs(self, p, fps):
        lag = max(1, int(fps / 2))
        d = np.zeros_like(p)
        d[:-lag] = p[lag:] - p[:-lag]
        d[-lag:] = d[-lag - 1] if len(p) > lag else 0
        ang = np.arctan2(d[:, 1], d[:, 0])
        b = np.round(ang / (2 * np.pi / self.n_dir)).astype(int) % self.n_dir
        # direction only counts when clearly walking (> ~12 px/s). Lower than
        # that, box jitter on a standing person gives random directions and
        # made people waiting at the crossing look like wrong-way walkers.
        moving = np.linalg.norm(d, axis=1) > 12.0 * lag / fps
        return b, moving

    def fit(self, trajectories: list[np.ndarray], fps: float) -> ScenePrior:
        self.occ[:] = 0
        self.flow[:] = 0
        for t in trajectories:
            p = _smooth(np.asarray(t, float))
            cy, cx = self._cells(p)
            np.add.at(self.occ, (cy, cx), 1)
            b, mv = self._dirs(p, fps)
            np.add.at(self.flow, (cy[mv], cx[mv], b[mv]), 1)
        occ = self.occ + self.alpha
        self._occ_nll = -np.log(occ / occ.sum())
        fl = self.flow + self.alpha
        self._flow_nll = -np.log(fl / fl.sum(axis=2, keepdims=True))
        return self

    def score(self, points: np.ndarray, fps: float) -> np.ndarray:
        p = _smooth(np.asarray(points, float))
        cy, cx = self._cells(p)
        occ = self._occ_nll[cy, cx]
        b, mv = self._dirs(p, fps)
        flow = self._flow_nll[cy, cx, b][mv] if mv.any() else np.zeros(1)
        w = max(1, int(2 * fps))
        return np.array([occ.mean(), _window_max(occ, w), flow.mean(), _window_max(flow, w)])


def _window_max(x: np.ndarray, w: int) -> float:
    if len(x) <= w:
        return float(x.mean())
    c = np.cumsum(np.concatenate([[0.0], x]))
    return float(((c[w:] - c[:-w]) / w).max())


def shape_vector(points: np.ndarray, n: int = 32, width: float = 640, height: float = 480) -> np.ndarray:
    """Resample in time to n points, scale to [0, 1], append velocities."""
    p = np.asarray(points, float)
    t = np.linspace(0, len(p) - 1, n)
    x = np.interp(t, np.arange(len(p)), p[:, 0]) / width
    y = np.interp(t, np.arange(len(p)), p[:, 1]) / height
    return np.concatenate([x, y, np.diff(x) * 10, np.diff(y) * 10])


class FeatureExtractor:
    """Fits the ScenePrior and builds feature matrices.

    For the training set, context features are computed with K-fold
    cross-fitting: each trajectory is scored by a prior that did not see
    it. Otherwise training normals look more typical than unseen normals
    and every downstream model's threshold ends up too tight.
    """

    def __init__(self, fps: float, use_context: bool = True, folds: int = 3, seed: int = 0, **prior_kw):
        self.fps = fps
        self.use_context = use_context
        self.folds = folds
        self.seed = seed
        self.prior_kw = prior_kw
        self.prior: ScenePrior | None = None

    @property
    def names(self) -> list[str]:
        return KINEMATIC_NAMES + (CONTEXT_NAMES if self.use_context else [])

    def fit_transform(self, trajs: list[np.ndarray]) -> np.ndarray:
        K = np.array([kinematic_features(t, self.fps) for t in trajs])
        if not self.use_context:
            return K
        C = np.zeros((len(trajs), len(CONTEXT_NAMES)))
        idx = np.random.default_rng(self.seed).permutation(len(trajs))
        for f in range(self.folds):
            held = idx[f :: self.folds]
            rest = np.setdiff1d(idx, held)
            pr = ScenePrior(**self.prior_kw).fit([trajs[i] for i in rest], self.fps)
            for i in held:
                C[i] = pr.score(trajs[i], self.fps)
        self.prior = ScenePrior(**self.prior_kw).fit(trajs, self.fps)
        return np.hstack([K, C])

    def transform(self, trajs: list[np.ndarray]) -> np.ndarray:
        K = np.array([kinematic_features(t, self.fps) for t in trajs])
        if not self.use_context:
            return K
        C = np.array([self.prior.score(t, self.fps) for t in trajs])
        return np.hstack([K, C])
