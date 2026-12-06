"""Constant-velocity Kalman filter over box state, same parametrisation as SORT.

State is [cx, cy, s, r, vx, vy, vs] where s = area and r = aspect ratio
(w / h). r is assumed constant, so it has no velocity term. Noise values
are the ones from the original SORT code (Bewley et al. 2016), which work
fine for pedestrians at 10-30 fps. I tried tuning them on the simulator
but the gains were within seed noise, so I left them alone.
"""

import numpy as np


def box_to_z(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w * h, w / max(h, 1e-6)])


def x_to_box(x: np.ndarray) -> np.ndarray:
    cx, cy, s, r = x[:4]
    s, r = max(s, 1e-6), max(r, 1e-3)
    w = np.sqrt(s * r)
    h = s / max(w, 1e-6)
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])


class BoxKalman:
    def __init__(self, box: np.ndarray):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)

        self.R = np.diag([1.0, 1.0, 10.0, 10.0])
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01

        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0  # velocities are unknown at the start

        self.x = np.zeros(7)
        self.x[:4] = box_to_z(box)

    def predict(self) -> np.ndarray:
        # area can go negative if it is shrinking fast, which breaks x_to_box
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return x_to_box(self.x)

    def update(self, box: np.ndarray) -> None:
        z = box_to_z(box)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def box(self) -> np.ndarray:
        return x_to_box(self.x)
