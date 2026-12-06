"""Per-camera online pipeline: detections -> tracks -> events.

Rules (zone, loitering) run every frame on live tracks. The learned
anomaly model needs a whole trajectory, so it runs when a track ends and,
for people who stay in view a long time, every `recheck_s` seconds on the
track so far. Each track raises at most one anomaly event.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ai_models.anomaly.hybrid import HybridModel
from ai_models.behavior import LoiteringDetector, Zone, ZoneIntrusionDetector
from ai_models.tracking import SortTracker, track_points
from ai_models.types import Detection, Event


class Pipeline:
    def __init__(
        self,
        fps: float,
        zones: list[Zone] | None = None,
        detector: Callable | None = None,
        anomaly_model: HybridModel | None = None,
        anomaly_threshold: float = 0.99,
        min_track_s: float = 2.0,
        recheck_s: float = 10.0,
    ):
        self.fps = fps
        self.detector = detector
        self.tracker = SortTracker(max_age=int(fps * 0.5), min_hits=3)
        self.zones = ZoneIntrusionDetector(zones or [], min_frames=max(2, int(fps * 0.5)))
        self.loiter = LoiteringDetector(fps)
        self.model = anomaly_model
        self.threshold = anomaly_threshold
        self.min_len = int(min_track_s * fps)
        self.recheck = max(1, int(recheck_s * fps))
        self.frame_idx = -1
        self.frame_size: tuple[int, int] | None = None
        self._flagged: set[int] = set()

    def process_frame(self, frame: np.ndarray | None = None, detections: list[Detection] | None = None) -> list[Event]:
        """Pass either a frame (needs a detector) or ready-made detections."""
        self.frame_idx += 1
        if frame is not None and self.frame_size is None:
            self.frame_size = (frame.shape[1], frame.shape[0])
        if detections is None:
            if self.detector is None or frame is None:
                raise ValueError("need a frame and a detector, or detections")
            detections = self.detector(frame)

        tracks = self.tracker.update(detections)
        events = self.zones.update(tracks, self.frame_idx) + self.loiter.update(tracks, self.frame_idx)

        if self.model is not None:
            if self.frame_idx % self.recheck == 0:
                live = [t for t in self.tracker.tracks if len(t.history) >= 2 * self.min_len]
                events += self._score(live)
            finished = self.tracker.pop_finished(min_len=self.min_len)
            events += self._score(finished)
            for t in finished:
                self.loiter.forget(t.track_id)
        return events

    def finish(self) -> list[Event]:
        """Call at the end of a video so the last tracks get scored."""
        done = [t for t in self.tracker.flush() if len(t.history) >= self.min_len]
        return self._score(done) if self.model is not None else []

    def run(self, frames: Iterable[np.ndarray]) -> list[Event]:
        events = []
        for f in frames:
            events += self.process_frame(f)
        return events + self.finish()

    def _score(self, tracks) -> list[Event]:
        tracks = [t for t in tracks if t.track_id not in self._flagged]
        trajs = [track_points(t, self.frame_size) for t in tracks]
        keep = [i for i, tr in enumerate(trajs) if len(tr) >= self.min_len]
        tracks, trajs = [tracks[i] for i in keep], [trajs[i] for i in keep]
        if not tracks:
            return []
        scores = self.model.ml_score(trajs)
        out = []
        for t, tr, s in zip(tracks, trajs, scores):
            if s >= self.threshold:
                self._flagged.add(t.track_id)
                out.append(
                    Event(
                        "anomaly",
                        t.track_id,
                        self.frame_idx,
                        float(s),
                        {"why": self.model.explain(tr), "seconds": round(len(tr) / self.fps, 1)},
                    )
                )
        return out
