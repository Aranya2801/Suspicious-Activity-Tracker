"""Render simulated footage for trying the system without a camera.

    python scripts/make_demo_video.py --normal data/normal.mp4 --test data/test.mp4

normal.mp4 has only normal traffic (use it to calibrate a camera),
test.mp4 has normal traffic plus one person for each anomaly type.
"""

import argparse
from pathlib import Path

import numpy as np

from ai_models.sim import ANOMALY_TYPES, anomalous_trajectory, compose_scene, make_dataset
from ai_models.sim.render import write_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", default="data/normal.mp4")
    ap.add_argument("--test", default="data/test.mp4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    for p in (args.normal, args.test):
        Path(p).parent.mkdir(parents=True, exist_ok=True)

    gt, _ = compose_scene(make_dataset(250, 0, seed=args.seed), 6000, rng)
    write_video(args.normal, gt)
    print(f"wrote {args.normal} ({len(gt)} frames)")

    trajs = make_dataset(20, 0, seed=args.seed + 1)
    trajs += [
        anomalous_trajectory(k, rng, subtlety=0.0) for k in ANOMALY_TYPES
    ]  # textbook cases; see experiments for subtle ones
    gt, people = compose_scene(trajs, 2400, rng)
    write_video(args.test, gt)
    print(f"wrote {args.test} ({len(gt)} frames, anomalies: {', '.join(ANOMALY_TYPES)})")


if __name__ == "__main__":
    main()
