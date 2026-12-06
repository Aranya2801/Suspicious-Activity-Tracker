"""Experiment 3: how much do tracking errors cost the anomaly detector?

Experiment 1 scores clean, complete trajectories. A deployed system only
gets what the tracker produces: fragments, ID switches, jittery boxes. Here
the test people are put into one long scene, run through the simulated
detector and SORT, and scored track by track. A person counts as flagged
if any of their track fragments is flagged (that is what an operator sees),
so normal people who get split into many fragments also get more chances
to raise a false alarm.

Three ways of training the same hybrid model are compared:

  full     trained on complete clean trajectories (what experiment 1 does)
  crops    complete trajectories + random sub-trajectories
  tracked  trained on tracker output from a normal-only scene, i.e. trained
           on exactly the kind of data it is scored on

All use the OC-SVM + Gaussian ensemble; the last row repeats "tracked"
with the OC-SVM alone, to check the ensemble is worth having.

    python -m experiments.end_to_end [--quick]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.anomaly import OCSVM, Ensemble, HybridModel
from ai_models.behavior import Zone
from ai_models.detection import SimulatedDetector
from ai_models.eval import anomaly_metrics
from ai_models.sim import FPS, RESTRICTED_ZONE, compose_scene, make_dataset
from ai_models.tracking import SortTracker, track_points

OUT = Path("results")
ZONES = [Zone("service_door", RESTRICTED_ZONE)]
CONDITIONS = [("clean", 1.0, 0.00, 0.05), ("moderate", 3.0, 0.10, 0.20), ("very hard", 5.0, 0.30, 0.50)]
MIN_TRACK = int(2 * FPS)


def tracked_fragments(trajs, cond, seed, people_per_frame=5.0):
    """Run detector + SORT over a scene built from `trajs`.
    Returns list of (majority person id, foot-point array)."""
    _, noise, miss, fp = cond
    rng = np.random.default_rng(seed)
    n_frames = int(sum(len(t.points) for t in trajs) / people_per_frame)
    gt, people = compose_scene(trajs, n_frames, rng)
    det = SimulatedDetector(np.random.default_rng(seed + 1), noise, miss, fp)
    tr = SortTracker(max_age=int(FPS * 0.5))
    frags = []
    for g in gt:
        tr.update(det(g))
        frags += tr.pop_finished()
    frags += tr.flush()

    out = []
    for t in frags:
        pts = track_points(t, (640, 480))
        ids = [h[3] for h in t.history if h[3] is not None]
        if len(pts) < MIN_TRACK or not ids:
            continue  # too short, or made only of false positives
        pid = max(set(ids), key=ids.count)
        out.append((pid, pts))
    return out, people


def person_level(model, frags, people):
    best = defaultdict(lambda: -np.inf)
    scores = model.score([f for _, f in frags]) if frags else []
    for (pid, _), s in zip(frags, scores):
        best[pid] = max(best[pid], s)
    pids = [p for p in people if p in best]
    y = np.array([people[p].is_anomaly for p in pids])
    s = np.array([best[p] for p in pids])
    coverage = len(pids) / len(people)
    return y, s, coverage


def _pm(row, m):
    return f"{row[(m, 'mean')]:.3f} ± {np.nan_to_num(row[(m, 'std')]):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = 1 if args.quick else 3
    n_train, n_test, n_anom = (300, 150, 15) if args.quick else (900, 400, 40)

    rows = []
    for seed in range(seeds):
        train = make_dataset(n_train, 0, seed=4000 + seed)
        test = make_dataset(n_test, n_anom, seed=5000 + seed, subtlety=0.5)
        clean = [t.points for t in train]

        # upper bound: no tracker at all
        oracle = HybridModel(ZONES, FPS, detector=Ensemble(), seed=seed).fit(clean)
        y = np.array([t.is_anomaly for t in test])
        rows.append(
            {
                "seed": seed,
                "condition": "no tracker (oracle)",
                "training": "full",
                "coverage": 1.0,
                **anomaly_metrics(y, oracle.score([t.points for t in test])),
            }
        )

        for cond in CONDITIONS:
            frags, people = tracked_fragments(test, cond, seed=100 + seed)
            train_frags, _ = tracked_fragments(train, cond, seed=200 + seed)
            tracked = [f for _, f in train_frags]
            variants = {
                "full": HybridModel(ZONES, FPS, detector=Ensemble(), seed=seed).fit(clean),
                "crops": HybridModel(ZONES, FPS, detector=Ensemble(), seed=seed).fit(clean, crops_per_track=3),
                "tracked": HybridModel(ZONES, FPS, detector=Ensemble(), seed=seed).fit(tracked),
                "tracked, OC-SVM only": HybridModel(ZONES, FPS, detector=OCSVM(), seed=seed).fit(tracked),
            }
            n_frag = len(frags) / max(1, len({p for p, _ in frags}))
            for name, model in variants.items():
                y, s, cov = person_level(model, frags, people)
                rows.append(
                    {
                        "seed": seed,
                        "condition": cond[0],
                        "training": name,
                        "coverage": cov,
                        "frags_per_person": n_frag,
                        **anomaly_metrics(y, s),
                    }
                )
            print(f"seed {seed} {cond[0]}: {n_frag:.2f} fragments/person")

    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "end_to_end_raw.csv", index=False)
    g = df.groupby(["condition", "training"], sort=False)[["auroc", "tpr@1fpr", "tpr@5fpr", "coverage"]].agg(
        ["mean", "std"]
    )
    lines = [
        "# Experiment 3: anomaly detection on tracker output (person level, subtlety 0.5)",
        "",
        "| condition | training | AUROC | TPR@1%FPR | TPR@5%FPR | people tracked |",
        "|---|---|---|---|---|---|",
    ]
    for (c, t), r in g.iterrows():
        cells = " | ".join(_pm(r, m) for m in ("auroc", "tpr@1fpr", "tpr@5fpr"))
        lines.append(f"| {c} | {t} | {cells} | {r[('coverage', 'mean')]:.2f} |")
    (OUT / "end_to_end.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
