"""Experiment 1: which one-class model and which features, on clean trajectories.

Train on normal trajectories only, test on held-out normals plus six kinds
of suspicious behaviour at three subtlety levels. Five seeds each; every
seed regenerates the data, so the spread includes data variance and not
only model randomness.

    python -m experiments.benchmark            # full run, ~3 min on a laptop
    python -m experiments.benchmark --quick    # 1 seed, smaller sets
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_models.anomaly import (
    LOF,
    OCSVM,
    Ensemble,
    FeatureExtractor,
    HybridModel,
    IForest,
    Mahalanobis,
    RuleScorer,
    TrajectoryAE,
    shape_vector,
)
from ai_models.behavior import Zone
from ai_models.eval import anomaly_metrics
from ai_models.sim import ANOMALY_TYPES, FPS, RESTRICTED_ZONE, make_dataset

OUT = Path("results")
ZONES = [Zone("service_door", RESTRICTED_ZONE)]


def run_one(seed: int, subtlety: float, n_train: int, n_test: int, n_anom: int) -> list[dict]:
    train = [t.points for t in make_dataset(n_train, 0, seed=1000 + seed)]
    test = make_dataset(n_test, n_anom, seed=2000 + seed, subtlety=subtlety)
    tp = [t.points for t in test]
    y = np.array([t.is_anomaly for t in test])
    kinds = np.array([t.kind for t in test])

    scores: dict[str, np.ndarray] = {}
    scores["Rules"] = RuleScorer(ZONES, FPS).score(tp)

    for use_ctx, tag in [(False, "kin"), (True, "kin+ctx")]:
        fe = FeatureExtractor(FPS, use_context=use_ctx, seed=seed)
        Xtr, Xte = fe.fit_transform(train), fe.transform(tp)
        for M in (IForest(seed=seed), LOF(), OCSVM(), Mahalanobis()):
            scores[f"{M.name} [{tag}]"] = M.fit(Xtr).score(Xte)
        if use_ctx:
            scores["Ensemble OC-SVM+Gaussian [kin+ctx]"] = Ensemble().fit(Xtr).score(Xte)

    S_tr = np.array([shape_vector(t) for t in train])
    S_te = np.array([shape_vector(t) for t in tp])
    scores["Autoencoder [shape]"] = TrajectoryAE(seed=seed).fit(S_tr).score(S_te)

    hyb = HybridModel(ZONES, FPS, detector=OCSVM(), seed=seed).fit(train)
    scores["Hybrid: rules + OC-SVM [kin+ctx]"] = hyb.score(tp)
    hyb = HybridModel(ZONES, FPS, detector=Ensemble(), seed=seed).fit(train)
    scores["Hybrid: rules + Ensemble [kin+ctx]"] = hyb.score(tp)

    rows = []
    for name, s in scores.items():
        row = {"seed": seed, "subtlety": subtlety, "model": name, **anomaly_metrics(y, s)}
        for k in ANOMALY_TYPES:
            m = (kinds == "normal") | (kinds == k)
            row[f"auroc_{k}"] = anomaly_metrics(y[m], s[m])["auroc"]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    seeds = 1 if args.quick else args.seeds
    n_train, n_test, n_anom = (300, 150, 20) if args.quick else (1000, 500, 60)
    OUT.mkdir(exist_ok=True)

    rows = []
    t0 = time.time()
    for subtlety in (0.0, 0.5, 1.0):
        for seed in range(seeds):
            rows += run_one(seed, subtlety, n_train, n_test, n_anom)
            print(f"subtlety={subtlety} seed={seed} done ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark_raw.csv", index=False)
    summarise(df)


def summarise(df: pd.DataFrame) -> None:
    lines = ["# Experiment 1: anomaly models on clean trajectories", ""]
    order = df.groupby("model")["auroc"].mean().sort_values(ascending=False).index

    for metric in ("auroc", "tpr@1fpr"):
        g = df.groupby(["model", "subtlety"])[metric].agg(["mean", "std"]).reset_index()
        lines += [f"## {metric} (mean ± std over seeds)", "", "| model | subtlety 0 | 0.5 | 1.0 |", "|---|---|---|---|"]
        for m in order:
            cells = []
            for s in (0.0, 0.5, 1.0):
                r = g[(g.model == m) & (g.subtlety == s)]
                cells.append(f"{r['mean'].iloc[0]:.3f} ± {r['std'].fillna(0).iloc[0]:.3f}")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    hard = df[df.subtlety == 1.0]
    cols = [f"auroc_{k}" for k in ANOMALY_TYPES]
    per = hard.groupby("model")[cols].mean().loc[order]
    lines += ["## Per-behaviour AUROC at subtlety 1.0", "", "| model | " + " | ".join(ANOMALY_TYPES) + " |"]
    lines.append("|---" * (len(ANOMALY_TYPES) + 1) + "|")
    for m, r in per.iterrows():
        lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")

    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
