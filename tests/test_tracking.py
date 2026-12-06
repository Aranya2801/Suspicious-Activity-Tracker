import numpy as np

from ai_models.detection import SimulatedDetector
from ai_models.eval import mot_metrics
from ai_models.sim import compose_scene, make_dataset
from ai_models.tracking import GreedyIouTracker, SortTracker, iou_matrix
from ai_models.tracking.kalman import BoxKalman, box_to_z, x_to_box
from ai_models.types import Detection


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_box_state_roundtrip():
    box = np.array([10.0, 20.0, 34.0, 80.0])
    np.testing.assert_allclose(x_to_box(np.r_[box_to_z(box), 0, 0, 0]), box, atol=1e-9)


def test_kalman_learns_velocity():
    kf = BoxKalman(np.array([0, 0, 20, 50.0]))
    for i in range(1, 15):
        kf.predict()
        kf.update(np.array([5 * i, 0, 5 * i + 20, 50.0]))
    pred = kf.predict()
    assert abs(pred[0] - 75) < 1.5  # keeps moving 5 px/frame


def _walker(x0, dx, n, y=100):
    return [np.array([x0 + dx * i, y, x0 + dx * i + 20, y + 50.0]) for i in range(n)]


def test_sort_keeps_id_through_short_gap():
    tr = SortTracker(max_age=5, min_hits=1)
    boxes = _walker(0, 6, 30)
    ids = set()
    for i, b in enumerate(boxes):
        dets = [] if 12 <= i < 15 else [Detection(b)]  # 3 missed frames
        ids |= {t.track_id for t in tr.update(dets)}
    assert ids == {1}


def test_greedy_loses_id_through_gap_sort_does_not():
    boxes = _walker(0, 8, 30)  # moves 24 px during the gap, more than a box width
    g, s = GreedyIouTracker(max_age=3), SortTracker(max_age=4, min_hits=1, distance_gate=0)
    gi, si = set(), set()
    for i, b in enumerate(boxes):
        dets = [] if 10 <= i < 13 else [Detection(b)]
        gi |= {t.track_id for t in g.update(dets)}
        si |= {t.track_id for t in s.update(dets)}
    assert len(si) == 1 and len(gi) > 1


def test_crossing_people_keep_their_ids():
    tr = SortTracker(min_hits=1)
    a, b = _walker(0, 5, 40, y=100), _walker(200, -5, 40, y=104)
    seen = {}
    for ba, bb in zip(a, b):
        out = tr.update([Detection(ba, gt_id=1), Detection(bb, gt_id=2)])
        for t in out:
            seen.setdefault(t.gt_id, set()).add(t.track_id)
    assert all(len(v) == 1 for v in seen.values())


def test_finished_tracks_have_history():
    tr = SortTracker(max_age=2, min_hits=1)
    for b in _walker(0, 4, 20):
        tr.update([Detection(b)])
    for _ in range(4):
        tr.update([])
    done = tr.pop_finished()
    assert len(done) == 1 and len(done[0].history) == 20


def test_mot_metrics_perfect_and_swapped():
    gt = [[(1, np.array([0, 0, 10, 10.0])), (2, np.array([50, 0, 60, 10.0]))] for _ in range(10)]
    perfect = mot_metrics(gt, gt)
    assert perfect["mota"] == 1.0 and perfect["idf1"] == 1.0 and perfect["id_switches"] == 0

    # prediction swaps the two ids halfway
    pred = [[(1 if f < 5 else 2, g[0][1]), (2 if f < 5 else 1, g[1][1])] for f, g in enumerate(gt)]
    m = mot_metrics(gt, pred)
    assert m["id_switches"] == 2
    assert m["idf1"] < 1.0


def test_sort_beats_greedy_on_noisy_scene():
    gt, _ = compose_scene(make_dataset(25, 0, seed=3), 1200, np.random.default_rng(3))
    res = {}
    for T in (GreedyIouTracker, SortTracker):
        det = SimulatedDetector(np.random.default_rng(1), noise_px=3, miss_rate=0.1, fp_per_frame=0.2)
        tr = T()
        pred = [[(t.track_id, t.box) for t in tr.update(det(g))] for g in gt]
        res[T.__name__] = mot_metrics(gt, pred)
    assert res["SortTracker"]["idf1"] > res["GreedyIouTracker"]["idf1"] + 0.2
    assert res["SortTracker"]["id_switches"] < res["GreedyIouTracker"]["id_switches"]


def test_distance_pass_keeps_fast_runner_on_one_track():
    boxes = _walker(0, 16, 30)  # 16 px/frame on a 20 px wide box: IoU ~0.1
    plain, ours = SortTracker(min_hits=1, distance_gate=0), SortTracker(min_hits=1)
    pi, oi = set(), set()
    for b in boxes:
        pi |= {t.track_id for t in plain.update([Detection(b)])}
        oi |= {t.track_id for t in ours.update([Detection(b)])}
    assert len(oi) == 1
    assert len(pi) > 5
