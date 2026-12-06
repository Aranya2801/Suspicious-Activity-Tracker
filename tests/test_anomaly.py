import numpy as np
import pytest

from ai_models.anomaly import LOF, OCSVM, FeatureExtractor, HybridModel, IForest, Mahalanobis, calibrate
from ai_models.anomaly.features import KINEMATIC_NAMES, ScenePrior, kinematic_features
from ai_models.behavior import Zone
from ai_models.eval import anomaly_metrics
from ai_models.sim import ANOMALY_TYPES, FPS, RESTRICTED_ZONE, anomalous_trajectory, make_dataset

ZONES = [Zone("door", RESTRICTED_ZONE)]


@pytest.fixture(scope="module")
def data():
    train = [t.points for t in make_dataset(300, 0, seed=1)]
    test = make_dataset(120, 15, seed=2, subtlety=0.3)
    return train, test


def test_simulator_is_deterministic():
    a = make_dataset(5, 1, seed=42)
    b = make_dataset(5, 1, seed=42)
    assert all(np.array_equal(x.points, y.points) for x, y in zip(a, b))
    assert {t.kind for t in a} == {"normal", *ANOMALY_TYPES}


def test_intrusion_actually_enters_zone_and_normals_do_not():
    rng = np.random.default_rng(0)
    z = ZONES[0]
    for _ in range(10):
        p = anomalous_trajectory("intrusion", rng, subtlety=1.0).points
        assert any(z.contains(x, y) for x, y in p)
    for t in make_dataset(200, 0, seed=5):
        assert not any(z.contains(x, y) for x, y in t.points)


def test_kinematic_features_make_sense():
    t = np.arange(100) / FPS
    walk = np.stack([40 * t, np.full_like(t, 200)], 1)  # 40 px/s, straight
    f = dict(zip(KINEMATIC_NAMES, kinematic_features(walk, FPS)))
    assert f["speed_mean"] == pytest.approx(40, rel=0.05)
    assert f["straightness"] == pytest.approx(1.0, abs=0.02)
    assert f["stop_frac"] == 0
    ang = np.linspace(0, 4 * np.pi, 200)
    circle = 100 + 50 * np.stack([np.cos(ang), np.sin(ang)], 1)
    assert dict(zip(KINEMATIC_NAMES, kinematic_features(circle, FPS)))["winding"] == pytest.approx(2.0, abs=0.15)


def test_scene_prior_flags_wrong_way():
    train = [t.points for t in make_dataset(300, 0, seed=1)]
    prior = ScenePrior().fit(train, FPS)
    rng = np.random.default_rng(3)
    normal_flow = np.mean([prior.score(t.points, FPS)[2] for t in make_dataset(30, 0, seed=9)])
    wrong_flow = np.mean([prior.score(anomalous_trajectory("wrong_way", rng).points, FPS)[2] for _ in range(30)])
    assert wrong_flow > normal_flow + 1.0


def test_calibrate_is_monotone_and_bounded():
    ref = np.random.default_rng(0).normal(size=200)
    s = np.linspace(-5, 10, 500)
    p = calibrate(ref, s)
    assert np.all(np.diff(p) >= 0)
    assert p.min() >= 0 and p.max() < 1
    # strong outliers still keep their order instead of all tying at the top
    assert p[-1] > p[-50] > calibrate(ref, np.array([ref.max()]))[0]


@pytest.mark.parametrize("model", [IForest, LOF, OCSVM, Mahalanobis])
def test_models_beat_chance(data, model):
    train, test = data
    fe = FeatureExtractor(FPS)
    m = model().fit(fe.fit_transform(train))
    y = [t.is_anomaly for t in test]
    assert anomaly_metrics(y, m.score(fe.transform([t.points for t in test])))["auroc"] > 0.85


def test_context_features_help_with_wrong_way(data):
    train, _ = data
    test = make_dataset(120, 30, seed=7, kinds=["wrong_way"])
    y = [t.is_anomaly for t in test]
    res = {}
    for ctx in (False, True):
        fe = FeatureExtractor(FPS, use_context=ctx)
        m = OCSVM().fit(fe.fit_transform(train))
        res[ctx] = anomaly_metrics(y, m.score(fe.transform([t.points for t in test])))["auroc"]
    assert res[True] > res[False] + 0.2


def test_hybrid_scores_rule_hits_as_one_and_explains(data):
    train, _ = data
    h = HybridModel(ZONES, FPS, detector=OCSVM()).fit(train, crops_per_track=1)
    rng = np.random.default_rng(1)
    intr = anomalous_trajectory("intrusion", rng).points
    run = anomalous_trajectory("running", rng).points
    assert h.score([intr])[0] == 1.0
    why = dict(h.explain(run, top=5))
    assert any("speed" in k or "accel" in k for k in why)


def test_hybrid_roundtrip(tmp_path, data):
    from ai_models.anomaly.models import load, save

    train, test = data
    h = HybridModel(ZONES, FPS).fit(train)
    save(h, tmp_path / "m.joblib")
    h2 = load(tmp_path / "m.joblib")
    pts = [t.points for t in test[:20]]
    np.testing.assert_allclose(h.score(pts), h2.score(pts))
