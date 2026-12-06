import numpy as np

from ai_models.behavior import LoiteringDetector, Zone, ZoneIntrusionDetector, is_loitering, point_in_polygon
from ai_models.types import TrackState

SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
L_SHAPE = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]], float)


def ts(tid, x, y):
    return TrackState(tid, np.array([x - 5, y - 20, x + 5, y]), 1, 1)


def test_point_in_polygon():
    assert point_in_polygon(5, 5, SQUARE)
    assert not point_in_polygon(15, 5, SQUARE)
    # concave polygon: the notch is outside
    assert point_in_polygon(2, 8, L_SHAPE)
    assert not point_in_polygon(8, 8, L_SHAPE)


def test_zone_needs_dwell_and_fires_once_per_visit():
    det = ZoneIntrusionDetector([Zone("z", [[100, 100], [200, 100], [200, 200], [100, 200]])], min_frames=3)
    path = [50] * 2 + [150] * 2 + [50] * 5 + [150] * 6 + [50] * 5 + [150] * 4
    fired = []
    for f, x in enumerate(path):
        fired += [e.frame_idx for e in det.update([ts(1, x, 150)], f)]
    # 2-frame visit too short; then two real visits
    assert len(fired) == 2


def test_loitering_vs_walking_and_short_stop():
    fps = 10
    rng = np.random.default_rng(0)
    loiter = np.array([100, 100]) + rng.normal(0, 8, (300, 2))
    walk = np.stack([np.linspace(0, 600, 300), np.full(300, 100)], 1)
    stop = np.vstack([walk[:100], np.repeat(walk[100:101], 50, 0), walk[100:]])  # 5 s stop
    assert is_loitering(loiter, fps)
    assert not is_loitering(walk, fps)
    assert not is_loitering(stop, fps)


def test_pacing_counts_as_loitering_online():
    fps = 10
    det = LoiteringDetector(fps, window_s=20, radius_px=45)
    xs = 100 + 30 * np.sin(np.linspace(0, 12 * np.pi, 400))  # pacing back and forth
    events = []
    for f, x in enumerate(xs):
        events += det.update([ts(7, x, 200)], f)
    assert len(events) >= 1 and events[0].kind == "loitering"
    # cooldown: does not fire every frame
    assert len(events) <= 2
