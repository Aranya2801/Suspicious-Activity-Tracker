import cv2
import numpy as np

from ai_models.anomaly import OCSVM, HybridModel
from ai_models.behavior import Zone
from ai_models.detection import MotionDetector, SimulatedDetector
from ai_models.pipeline import Pipeline
from ai_models.sim import FPS, RESTRICTED_ZONE, anomalous_trajectory, compose_scene, make_dataset
from ai_models.sim.render import write_video

ZONES = [Zone("door", RESTRICTED_ZONE)]


def test_pipeline_on_detections_finds_intruder_and_runner():
    rng = np.random.default_rng(2)
    model = HybridModel(ZONES, FPS, detector=OCSVM()).fit(
        [t.points for t in make_dataset(400, 0, seed=1)], crops_per_track=2
    )
    trajs = make_dataset(6, 0, seed=3) + [anomalous_trajectory("intrusion", rng), anomalous_trajectory("running", rng)]
    gt, people = compose_scene(trajs, 900, rng)
    det = SimulatedDetector(np.random.default_rng(0), noise_px=1.5, miss_rate=0.02, fp_per_frame=0.0)
    pipe = Pipeline(FPS, ZONES, anomaly_model=model)

    events = []
    track_to_person = {}
    for g in gt:
        dets = det(g)
        events += pipe.process_frame(detections=dets)
        for t in pipe.tracker.tracks:
            if t.history and t.history[-1][3] is not None:
                track_to_person[t.track_id] = t.history[-1][3]
    events += pipe.finish()

    flagged = {people[track_to_person[e.track_id]].kind for e in events if e.track_id in track_to_person}
    assert "intrusion" in flagged
    assert "running" in flagged
    false_alarms = [
        e for e in events if e.track_id in track_to_person and people[track_to_person[e.track_id]].kind == "normal"
    ]
    assert len(false_alarms) <= 1


def test_motion_detector_on_rendered_video(tmp_path):
    trajs = make_dataset(3, 0, seed=11)
    gt, _ = compose_scene(trajs, 200, np.random.default_rng(0))
    path = str(tmp_path / "v.mp4")
    write_video(path, gt)
    det = MotionDetector()
    cap = cv2.VideoCapture(path)
    hits = total = 0
    for i, g in enumerate(gt):
        ok, frame = cap.read()
        assert ok
        d = det(frame)
        if i > 30:  # background model needs a few frames
            total += len(g)
            hits += min(len(d), len(g))
    assert total > 0 and hits / total > 0.7
