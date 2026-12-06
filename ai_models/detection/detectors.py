"""Person detectors.

SimulatedDetector  - corrupts ground-truth boxes (noise, misses, occlusion,
                     false positives). Used by the experiments so tracker
                     errors can be controlled.
MotionDetector     - OpenCV MOG2 background subtraction + contours. No
                     weights to download, good enough for a fixed camera
                     with a mostly static background (and for the demo
                     video rendered by ai_models.sim.render).
YoloDetector       - Ultralytics YOLOv8, only if `ultralytics` is installed.
                     Use this on real footage.
"""

from __future__ import annotations

import numpy as np

from ai_models.tracking.iou import iou_matrix
from ai_models.types import Detection


class SimulatedDetector:
    def __init__(
        self,
        rng: np.random.Generator,
        noise_px: float = 2.0,
        miss_rate: float = 0.05,
        fp_per_frame: float = 0.1,
        occlusion_miss: float = 0.5,
        frame_size=(640, 480),
    ):
        self.rng = rng
        self.noise_px = noise_px
        self.miss_rate = miss_rate
        self.fp_per_frame = fp_per_frame
        self.occlusion_miss = occlusion_miss
        self.w, self.h = frame_size

    def __call__(self, gt: list[tuple[int, np.ndarray]]) -> list[Detection]:
        dets = []
        boxes = np.array([b for _, b in gt]).reshape(-1, 4)
        ious = iou_matrix(boxes, boxes)
        np.fill_diagonal(ious, 0)
        for i, (pid, box) in enumerate(gt):
            if self.rng.random() < self.miss_rate:
                continue
            # occluded: someone overlapping and closer to the camera (larger y2)
            occluders = np.where((ious[i] > 0.3) & (boxes[:, 3] > box[3]))[0]
            if len(occluders) and self.rng.random() < self.occlusion_miss:
                continue
            noisy = box + self.rng.normal(0, self.noise_px, 4)
            dets.append(Detection(noisy, float(self.rng.uniform(0.6, 0.99)), gt_id=pid))
        for _ in range(self.rng.poisson(self.fp_per_frame)):
            x, y = self.rng.uniform(20, self.w - 20), self.rng.uniform(60, self.h)
            h = self.rng.uniform(30, 80)
            dets.append(Detection(np.array([x - 0.2 * h, y - h, x + 0.2 * h, y]), float(self.rng.uniform(0.3, 0.6))))
        return dets


class MotionDetector:
    def __init__(self, min_area: int = 250, history: int = 2000, var_threshold: float = 25.0):
        import cv2

        self._cv2 = cv2
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=False)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area = min_area

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        cv2 = self._cv2
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if h < w * 0.8:  # people are taller than wide; drops most blobs from shadows/merges
                continue
            dets.append(Detection(np.array([x, y, x + w, y + h], dtype=float), 1.0))
        return dets


class YoloDetector:
    # COCO class 0 = person. Kept to people on purpose; the behaviour code
    # assumes pedestrians.
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35, device: str | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("YoloDetector needs `pip install ultralytics`") from e
        self.model = YOLO(weights)
        self.conf = conf
        self.device = device

    def __call__(self, frame: np.ndarray) -> list[Detection]:  # pragma: no cover - needs weights
        res = self.model.predict(frame, conf=self.conf, classes=[0], verbose=False, device=self.device)[0]
        out = []
        for box, score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            out.append(Detection(box.astype(float), float(score)))
        return out
