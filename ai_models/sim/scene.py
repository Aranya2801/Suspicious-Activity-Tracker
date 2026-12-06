"""Synthetic plaza scene with labelled normal and suspicious trajectories.

Why a simulator: public anomaly datasets (UCSD Ped, Avenue, ShanghaiTech)
label frames, not people, and their "anomalies" are mostly bikes and
skateboards in walkways. For this project I wanted per-trajectory labels
for specific behaviours (loitering, running, going the wrong way, ...) and
full control over tracker noise, so the trajectories are generated.

Layout (640 x 480 image, foot points in pixels, 10 fps):

    north walkway  y ~ 140   one-way, left -> right
    south walkway  y ~ 330   one-way, right -> left
    cross walkway  x ~ 300   both directions
    restricted     box bottom-right ("service door"), nobody should enter

The walkway flows are what make "wrong way" an anomaly at all. It is a
contextual anomaly: the same motion is fine one walkway over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

W, H = 640, 480
FPS = 10.0
NORTH_Y, SOUTH_Y, CROSS_X = 140.0, 330.0, 300.0
RESTRICTED_ZONE = np.array([[470, 380], [620, 380], [620, 470], [470, 470]], dtype=float)

ANOMALY_TYPES = ["loitering", "running", "wrong_way", "erratic", "circling", "intrusion"]


@dataclass
class Trajectory:
    points: np.ndarray  # (T, 2) foot points
    kind: str  # "normal" or one of ANOMALY_TYPES

    @property
    def is_anomaly(self) -> bool:
        return self.kind != "normal"


def _ou(n: int, rng, sigma: float, theta: float = 0.15) -> np.ndarray:
    # Ornstein-Uhlenbeck noise, gives smooth wobble instead of white jitter
    x = np.zeros((n, 2))
    for i in range(1, n):
        x[i] = x[i - 1] - theta * x[i - 1] + rng.normal(0, sigma, 2)
    return x


def _walk(waypoints, speed: float, rng, pauses=(), speed_jitter: float = 0.06, wobble: float = 0.6) -> np.ndarray:
    """Move along a polyline at roughly `speed` px/s.

    pauses: list of (fraction_of_path, seconds) where the person stands still.
    """
    wp = np.asarray(waypoints, dtype=float)
    seg = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    step = speed / FPS

    pauses = sorted(pauses)
    s, pts, p_i = 0.0, [], 0
    v_noise = 0.0
    while s < total:
        while p_i < len(pauses) and s >= pauses[p_i][0] * total:
            n_wait = int(pauses[p_i][1] * FPS)
            here = _interp(wp, cum, s)
            pts.extend([here] * n_wait)
            p_i += 1
        pts.append(_interp(wp, cum, s))
        v_noise = 0.9 * v_noise + rng.normal(0, speed_jitter)
        s += step * max(0.2, 1.0 + v_noise)
    pts = np.asarray(pts)
    return pts + _ou(len(pts), rng, wobble)


def _interp(wp, cum, s):
    i = min(np.searchsorted(cum, s, side="right") - 1, len(wp) - 2)
    t = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
    return wp[i] + t * (wp[i + 1] - wp[i])


def _normal_route(rng) -> list:
    """Pick a route that respects the walkway directions."""
    off = rng.normal(0, 10)
    r = rng.random()
    if r < 0.28:
        return [(-15, NORTH_Y + off), (W + 15, NORTH_Y + off + rng.normal(0, 6))]
    if r < 0.56:
        return [(W + 15, SOUTH_Y + off), (-15, SOUTH_Y + off + rng.normal(0, 6))]
    if r < 0.78:
        x = CROSS_X + off
        if rng.random() < 0.5:
            return [(x, -15), (x + rng.normal(0, 6), H + 15)]
        return [(x, H + 15), (x + rng.normal(0, 6), -15)]
    # L-shaped routes that switch walkway at the crossing
    if rng.random() < 0.5:
        return [(-15, NORTH_Y + off), (CROSS_X + off, NORTH_Y + off), (CROSS_X + off, H + 15)]
    return [(CROSS_X + off, H + 15), (CROSS_X + off, SOUTH_Y + off), (-15, SOUTH_Y + off)]


def _normal_speed(rng) -> float:
    if rng.random() < 0.1:  # slow walkers (elderly, window shopping, on the phone)
        return float(rng.uniform(20, 30))
    return float(np.clip(rng.normal(42, 6), 28, 60))


def normal_trajectory(rng) -> Trajectory:
    """Normal traffic, including some harmless-but-odd behaviour.

    The odd-but-normal cases (turning back, chatting, detours) are there on
    purpose. Without them every detector looks great, because anything
    that isn't a straight walk is an anomaly. Real footage is full of them.
    """
    route = _normal_route(rng)
    speed = _normal_speed(rng)
    r = rng.random()
    if r < 0.18:  # short stop, e.g. checking a phone
        return Trajectory(_walk(route, speed, rng, [(rng.uniform(0.2, 0.8), rng.uniform(2, 6))]), "normal")
    if r < 0.24:  # waiting for someone
        return Trajectory(_walk(route, speed, rng, [(rng.uniform(0.2, 0.8), rng.uniform(6, 12))]), "normal")
    if r < 0.27:  # stops to talk to someone, shuffles around a bit
        a, b = _split_route(route, rng.uniform(0.3, 0.7), rng)
        return Trajectory(_join(a, _wander(a[-1], rng.uniform(8, 14), 12, rng), b), "normal")
    if r < 0.30:  # forgot something: turns back for a few metres, then carries on
        a, b = _split_route(route, rng.uniform(0.3, 0.7), rng)
        back = a[::-1][: int(rng.uniform(2, 5) * FPS * speed / 42)]
        return Trajectory(_join(a, np.vstack([back, back[::-1]]), b), "normal")
    if r < 0.36:  # walks around an obstacle / another group
        wp = np.asarray(route, dtype=float)
        i = int(rng.integers(0, len(wp) - 1))
        d = wp[i + 1] - wp[i]
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6)
        mid = wp[i] + d * rng.uniform(0.3, 0.7) + n * rng.uniform(20, 40) * rng.choice([-1, 1])
        wp = np.vstack([wp[: i + 1], mid, wp[i + 1 :]])
        return Trajectory(_walk(wp, speed, rng), "normal")
    return Trajectory(_walk(route, speed, rng), "normal")


def _wander(center, seconds, radius, rng) -> np.ndarray:
    n = max(1, int(seconds * FPS))
    pts = np.zeros((n, 2))
    p = np.array(center, dtype=float)
    v = np.zeros(2)
    for i in range(n):
        # slow random walk pulled back toward the centre
        v = 0.85 * v + rng.normal(0, 0.9, 2) - 0.02 * (p - center)
        p = p + v * 0.5
        d = p - center
        if np.linalg.norm(d) > radius:
            p = center + d / np.linalg.norm(d) * radius
        pts[i] = p
    return pts


def _split_route(route, frac, rng):
    pts = _walk(route, _normal_speed(rng), rng)
    k = max(1, int(len(pts) * frac))
    return pts[:k], pts[k:]


def _join(a, mid, b):
    if len(b) == 0:
        return np.vstack([a, mid])
    return np.vstack([a, mid, b + (mid[-1] - b[0])])


def _lerp(easy, hard, s):
    return easy + (hard - easy) * s


def anomalous_trajectory(kind: str, rng, subtlety: float = 0.0) -> Trajectory:
    """subtlety in [0, 1]. 0 gives obvious, textbook cases. 1 pushes each
    behaviour as close to the normal range as it can go while still being
    something a guard would want to look at (e.g. 'running' at 1.5x a
    brisk walk, a 15 s loiter, a one-second step into the restricted area).
    """
    s = float(np.clip(subtlety, 0, 1))
    u = rng.uniform

    if kind == "loitering":
        a, b = _split_route(_normal_route(rng), u(0.3, 0.7), rng)
        secs = _lerp(u(25, 50), u(14, 20), s)
        mid = _wander(a[-1], secs, _lerp(u(15, 35), u(30, 45), s), rng)
        pts = _join(a, mid, b)

    elif kind == "running":
        pts = _walk(_normal_route(rng), _lerp(u(110, 170), u(62, 80), s), rng, speed_jitter=0.08)

    elif kind == "wrong_way":
        off = rng.normal(0, 10)
        y = NORTH_Y if rng.random() < 0.5 else SOUTH_Y
        x0, x1 = (W + 15, -15) if y == NORTH_Y else (-15, W + 15)
        # subtle version: only goes against the flow up to the crossing, then turns off
        if rng.random() < s:
            route = [(x0, y + off), (CROSS_X + off, y + off), (CROSS_X + off, rng.choice([-15, H + 15]))]
        else:
            route = [(x0, y + off), (x1, y + off)]
        pts = _walk(route, _normal_speed(rng), rng)

    elif kind == "erratic":
        route = np.asarray(_normal_route(rng), dtype=float)
        start, end = route[0], route[-1]
        n_zig = int(rng.integers(6, 11))
        d = end - start
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        wps = [start]
        for i in range(1, n_zig):
            amp = _lerp(u(25, 45), u(10, 18), s) * (1 if i % 2 else -1)
            wps.append(start + d * i / n_zig + normal * amp)
        wps.append(end)
        pts = _walk(wps, _normal_speed(rng) * _lerp(u(0.9, 1.4), 1.0, s), rng, speed_jitter=_lerp(0.15, 0.08, s))

    elif kind == "circling":
        a, b = _split_route(_normal_route(rng), u(0.3, 0.6), rng)
        r = _lerp(u(35, 70), u(60, 90), s)
        loops = _lerp(u(1.5, 3.0), u(0.9, 1.3), s)
        c = a[-1] + np.array([0, r])
        n = max(2, int(loops * 2 * np.pi * r / (_normal_speed(rng) / FPS)))
        ang = -np.pi / 2 + np.linspace(0, loops * 2 * np.pi, n) * rng.choice([-1, 1])
        circ = c + r * np.stack([np.cos(ang), np.sin(ang)], axis=1) + _ou(n, rng, 0.6)
        pts = _join(a, circ, b)

    elif kind == "intrusion":
        off = rng.normal(0, 8)
        depth = _lerp(u(25, 75), u(8, 18), s)  # how far past the zone edge
        door = np.array([u(495, 595), RESTRICTED_ZONE[0, 1] + depth])
        route_in = [(W + 15, SOUTH_Y + off), (door[0] + 20, SOUTH_Y + off), tuple(door)]
        a = _walk(route_in, _normal_speed(rng), rng)
        stay = _wander(door, _lerp(u(3, 8), u(0.6, 1.5), s), _lerp(8, 4, s), rng)
        b = _walk([tuple(stay[-1]), (door[0] - 60, SOUTH_Y + off), (-15, SOUTH_Y + off)], _normal_speed(rng), rng)
        pts = np.vstack([a, stay, b])
    else:
        raise ValueError(f"unknown anomaly type {kind!r}")

    return Trajectory(np.asarray(pts), kind)


def make_dataset(n_normal: int, n_per_anomaly: int, seed: int, kinds=None, subtlety=0.0) -> list[Trajectory]:
    """subtlety can be a number or a (low, high) range sampled per trajectory."""
    rng = np.random.default_rng(seed)
    kinds = ANOMALY_TYPES if kinds is None else kinds
    out = [normal_trajectory(rng) for _ in range(n_normal)]
    for k in kinds:
        for _ in range(n_per_anomaly):
            s = rng.uniform(*subtlety) if isinstance(subtlety, tuple) else subtlety
            out.append(anomalous_trajectory(k, rng, s))
    return out


# ---------------------------------------------------------------- boxes


def person_box(foot: np.ndarray) -> np.ndarray:
    """Box for a person standing at `foot`. Height grows with y as a cheap
    perspective effect (people lower in the image are closer)."""
    x, y = foot
    h = 38.0 + 0.07 * y
    w = 0.4 * h
    return np.array([x - w / 2, y - h, x + w / 2, y])


def compose_scene(trajs: list[Trajectory], n_frames: int, rng) -> tuple[list[list[tuple[int, np.ndarray]]], dict]:
    """Drop trajectories into one timeline at random start frames.

    Returns per-frame ground truth [(person_id, box), ...] and a dict
    person_id -> Trajectory. Only frames where the foot point is inside the
    image are kept.
    """
    frames = [[] for _ in range(n_frames)]
    people = {}
    for pid, tr in enumerate(trajs, start=1):
        start = int(rng.integers(0, max(1, n_frames - len(tr.points) // 2)))
        people[pid] = tr
        for i, p in enumerate(tr.points):
            f = start + i
            if f >= n_frames:
                break
            if 0 <= p[0] < W and 0 <= p[1] < H:
                frames[f].append((pid, person_box(p)))
    return frames, people
