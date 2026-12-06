"""Render a simulated scene to a video file, for demos and for testing the
pixel-based path (MotionDetector -> tracker -> rules) end to end."""

from __future__ import annotations

import cv2
import numpy as np

from ai_models.sim.scene import CROSS_X, NORTH_Y, RESTRICTED_ZONE, SOUTH_Y, H, W


def background() -> np.ndarray:
    img = np.full((H, W, 3), (118, 122, 120), np.uint8)
    for y in (NORTH_Y, SOUTH_Y):
        cv2.rectangle(img, (0, int(y - 45)), (W, int(y + 15)), (150, 155, 152), -1)
    cv2.rectangle(img, (int(CROSS_X - 30), 0), (int(CROSS_X + 30), H), (150, 155, 152), -1)
    cv2.fillPoly(img, [RESTRICTED_ZONE.astype(np.int32)], (95, 95, 140))
    return img


def draw_frame(bg: np.ndarray, gt: list[tuple[int, np.ndarray]]) -> np.ndarray:
    img = bg.copy()
    # far people first so near ones are drawn on top
    for pid, box in sorted(gt, key=lambda g: g[1][3]):
        x1, y1, x2, y2 = box.astype(int)
        rng = np.random.default_rng(pid)
        shirt = tuple(int(c) for c in rng.integers(20, 235, 3))
        head_r = max(3, (x2 - x1) // 3)
        cv2.rectangle(img, (x1, y1 + 2 * head_r), (x2, y2), shirt, -1)
        cv2.circle(img, ((x1 + x2) // 2, y1 + head_r), head_r, (60, 80, 120), -1)
    return img


def write_video(path: str, frames_gt, fps: float = 10.0) -> None:
    bg = background()
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    try:
        for gt in frames_gt:
            vw.write(draw_frame(bg, gt))
    finally:
        vw.release()
