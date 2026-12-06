"""Experiment 2: greedy IoU vs SORT vs SORT + distance pass, as detections get worse.

Same scenes, same detections for both trackers; only the tracker changes.
Detector quality goes from "good YOLO on a clear day" to "cheap camera at
night" by raising box noise, miss rate and false positives together.

    python -m experiments.tracking [--quick]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.detection import SimulatedDetector
from ai_models.eval import mot_metrics
from ai_models.sim import compose_scene, make_dataset
from ai_models.tracking import GreedyIouTracker, SortTracker

OUT = Path("results")

# (name, box noise px, miss rate, false positives per frame)
CONDITIONS = [
    ("clean", 1.0, 0.00, 0.05),
    ("mild", 2.0, 0.05, 0.10),
    ("moderate", 3.0, 0.10, 0.20),
    ("hard", 4.0, 0.20, 0.30),
    ("very hard", 5.0, 0.30, 0.50),
]


TRACKERS = [
    ("greedy IoU", GreedyIouTracker),
    ("SORT", lambda: SortTracker(distance_gate=0)),
    ("SORT + distance pass", SortTracker),
]


def run_tracker(tracker, det, gt_frames):
    pred = []
    for gt in gt_frames:
        out = tracker.update(det(gt))
        pred.append([(o.track_id, o.box) for o in out])
    return mot_metrics(gt_frames, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = 1 if args.quick else 3
    n_frames = 1500 if args.quick else 4000

    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        trajs = make_dataset(70 if not args.quick else 30, 2, seed=300 + seed, subtlety=0.5)
        gt, _ = compose_scene(trajs, n_frames, rng)
        density = np.mean([len(g) for g in gt])
        for name, noise, miss, fp in CONDITIONS:
            for tname, make in TRACKERS:
                # identical detection stream for every tracker
                det = SimulatedDetector(np.random.default_rng(10_000 + seed), noise, miss, fp)
                m = run_tracker(make(), det, gt)
                rows.append({"seed": seed, "condition": name, "tracker": tname, "people_per_frame": density, **m})
        print(f"seed {seed} done, {density:.1f} people/frame")

    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "tracking_raw.csv", index=False)

    g = df.groupby(["condition", "tracker"])[["mota", "idf1", "id_switches", "recall", "precision"]].mean()
    lines = [
        "# Experiment 2: tracking under detector noise",
        "",
        "| condition | tracker | MOTA | IDF1 | ID sw. | recall | precision |",
    ]
    lines.append("|---|---|---|---|---|---|---|")
    for name, *_ in CONDITIONS:
        for T, _ in TRACKERS:
            r = g.loc[(name, T)]
            lines.append(
                f"| {name} | {T} | {r.mota:.3f} | {r.idf1:.3f} | {r.id_switches:.0f} | {r.recall:.3f} | {r.precision:.3f} |"
            )
    (OUT / "tracking.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
