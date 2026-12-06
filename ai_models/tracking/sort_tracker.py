"""Two multi-object trackers with the same interface.

SortTracker   - Kalman motion model + Hungarian assignment on IoU (SORT).
GreedyIouTracker - no motion model, greedy IoU matching. Kept as the
                   baseline for the tracking experiment, it is what a lot of
                   simple CCTV demos use.

Both keep the full foot-point history of every track, because the
behaviour code downstream works on trajectories, not on single frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ai_models.tracking.iou import iou_matrix
from ai_models.tracking.kalman import BoxKalman
from ai_models.types import Detection, TrackState


@dataclass
class _Track:
    track_id: int
    box: np.ndarray
    kf: BoxKalman | None = None
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    # (frame_idx, foot_x, foot_y, gt_id, x1, y1, x2, y2)
    history: list = field(default_factory=list)

    def record(self, frame_idx: int, gt_id):
        x1, y1, x2, y2 = (float(v) for v in self.box)
        self.history.append((frame_idx, (x1 + x2) / 2.0, y2, gt_id, x1, y1, x2, y2))


class _BaseTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5, min_hits: int = 3):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: list[_Track] = []
        self.frame_idx = -1
        self._next_id = 1
        self._finished: list[_Track] = []

    # -- subclasses implement _predict and _associate
    def _predict(self, t: _Track) -> np.ndarray:
        return t.box

    def _associate(self, iou: np.ndarray) -> list[tuple[int, int]]:
        raise NotImplementedError

    def _new_track(self, det: Detection) -> _Track:
        t = _Track(track_id=self._next_id, box=np.asarray(det.box, dtype=float))
        self._next_id += 1
        return t

    def _update_track(self, t: _Track, det: Detection) -> None:
        t.box = np.asarray(det.box, dtype=float)

    def update(self, detections: list[Detection]) -> list[TrackState]:
        self.frame_idx += 1
        for t in self.tracks:
            t.box = self._predict(t)
            t.age += 1
            t.time_since_update += 1

        det_boxes = np.array([d.box for d in detections], dtype=float).reshape(-1, 4)
        trk_boxes = np.array([t.box for t in self.tracks], dtype=float).reshape(-1, 4)
        iou = iou_matrix(det_boxes, trk_boxes)

        matches = self._associate(iou)
        matched_d = {d for d, _ in matches}

        for d, k in matches:
            t = self.tracks[k]
            self._update_track(t, detections[d])
            t.hits += 1
            t.time_since_update = 0
            t.record(self.frame_idx, detections[d].gt_id)

        for i, det in enumerate(detections):
            if i not in matched_d:
                t = self._new_track(det)
                t.record(self.frame_idx, det.gt_id)
                self.tracks.append(t)

        alive = []
        for t in self.tracks:
            if t.time_since_update > self.max_age:
                self._finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive

        out = []
        for t in self.tracks:
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.frame_idx < self.min_hits):
                gt = t.history[-1][3] if t.history else None
                out.append(TrackState(t.track_id, t.box.copy(), t.age, t.hits, gt))
        return out

    def pop_finished(self, min_len: int = 1) -> list[_Track]:
        """Tracks that were dropped since the last call (too short ones are discarded)."""
        done = [t for t in self._finished if len(t.history) >= min_len]
        self._finished = []
        return done

    def flush(self) -> list[_Track]:
        """End of video: treat every live track as finished."""
        self._finished.extend(self.tracks)
        self.tracks = []
        return self.pop_finished()


class SortTracker(_BaseTracker):
    """SORT, plus one change: detections and tracks left over after the IoU
    matching get a second chance on centre distance (in units of box
    height). At 10 fps a running person moves more than half a box width
    per frame, IoU between frames drops under the threshold, and plain
    SORT starts a new track every frame. The second pass fixes that and
    costs almost nothing when people walk. Set distance_gate=0 for plain SORT.
    """

    def __init__(self, iou_threshold=0.3, max_age=5, min_hits=3, distance_gate: float = 0.6):
        super().__init__(iou_threshold, max_age, min_hits)
        self.distance_gate = distance_gate
        self._det_boxes = None

    def update(self, detections):
        self._det_boxes = np.array([d.box for d in detections], dtype=float).reshape(-1, 4)
        return super().update(detections)

    def _new_track(self, det: Detection) -> _Track:
        t = super()._new_track(det)
        t.kf = BoxKalman(t.box)
        return t

    def _predict(self, t: _Track) -> np.ndarray:
        return t.kf.predict()

    def _update_track(self, t: _Track, det: Detection) -> None:
        t.kf.update(np.asarray(det.box, dtype=float))
        t.box = t.kf.box

    def _associate(self, iou):
        if iou.size == 0:
            return []
        rows, cols = linear_sum_assignment(-iou)
        matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= self.iou_threshold]
        if self.distance_gate <= 0:
            return matches

        free_d = [d for d in range(iou.shape[0]) if d not in {m[0] for m in matches}]
        free_t = [t for t in range(iou.shape[1]) if t not in {m[1] for m in matches}]
        if not free_d or not free_t:
            return matches
        db = self._det_boxes[free_d]
        tb = np.array([self.tracks[t].box for t in free_t])
        dc = np.stack([(db[:, 0] + db[:, 2]) / 2, (db[:, 1] + db[:, 3]) / 2], 1)
        tc = np.stack([(tb[:, 0] + tb[:, 2]) / 2, (tb[:, 1] + tb[:, 3]) / 2], 1)
        h = np.maximum(db[:, 3] - db[:, 1], 1.0)[:, None]
        dist = np.linalg.norm(dc[:, None] - tc[None], axis=2) / h
        r2, c2 = linear_sum_assignment(dist)
        matches += [(free_d[r], free_t[c]) for r, c in zip(r2, c2) if dist[r, c] < self.distance_gate]
        return matches


class GreedyIouTracker(_BaseTracker):
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 1, min_hits: int = 1):
        super().__init__(iou_threshold, max_age, min_hits)

    def _associate(self, iou):
        matches = []
        if iou.size == 0:
            return matches
        iou = iou.copy()
        while True:
            d, k = np.unravel_index(np.argmax(iou), iou.shape)
            if iou[d, k] < self.iou_threshold:
                break
            matches.append((d, k))
            iou[d, :] = -1
            iou[:, k] = -1
        return matches


def track_points(
    track: _Track, frame_size: tuple[int, int] | None = None, margin: float = 8.0, max_jump: float = 0.5
) -> np.ndarray:
    """Foot points of a finished track, as a (T, 2) array, with two clean-ups.

    1. With frame_size=(w, h), samples where the box is near the image
       border are dropped. A person half out of frame gets a cut-off box
       and the foot point slides along the edge, which looks like sharp
       turns and jumps. The margin is 8 px rather than 1-2 because the
       motion detector's morphology pulls box edges in by a few pixels.
    2. If the foot point jumps more than max_jump box heights in one frame,
       the tracker almost certainly hopped to another person. Only the
       longest segment without such a jump is kept.

    On the rendered test videos these two artefacts were most of the
    normal tracks in the top 1% of anomaly scores.
    """
    h = np.array([r[1:3] + r[4:8] for r in track.history], dtype=float).reshape(-1, 6)
    if frame_size is not None and len(h):
        w, hgt = frame_size
        ok = (h[:, 2] > margin) & (h[:, 3] > margin) & (h[:, 4] < w - margin) & (h[:, 5] < hgt - margin)
        h = h[ok]
    if len(h) > 1:
        step = np.linalg.norm(np.diff(h[:, :2], axis=0), axis=1)
        box_h = np.maximum(h[1:, 5] - h[1:, 3], 1.0)
        cuts = np.where(step > max_jump * box_h)[0] + 1
        if len(cuts):
            parts = np.split(h, cuts)
            h = max(parts, key=len)
    return h[:, :2]
