"""Make the figures in results/figures from the CSVs written by the experiments.

python -m experiments.plots
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ai_models.sim import ANOMALY_TYPES, RESTRICTED_ZONE, anomalous_trajectory, normal_trajectory  # noqa: E402
from ai_models.sim.render import background  # noqa: E402

RES = Path("results")
FIG = RES / "figures"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def scene_figure():
    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.imshow(background()[:, :, ::-1])
    for _ in range(25):
        p = normal_trajectory(rng).points
        ax.plot(p[:, 0], p[:, 1], color="0.25", lw=0.7, alpha=0.6)
    colors = plt.cm.tab10(np.arange(len(ANOMALY_TYPES)))
    for k, c in zip(ANOMALY_TYPES, colors):
        p = anomalous_trajectory(k, rng, 0.3).points
        ax.plot(p[:, 0], p[:, 1], color=c, lw=1.6, label=k.replace("_", " "))
    z = np.vstack([RESTRICTED_ZONE, RESTRICTED_ZONE[:1]])
    ax.plot(z[:, 0], z[:, 1], "r--", lw=1)
    ax.text(475, 395, "restricted", color="r", fontsize=8)
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.01), frameon=False)
    ax.set_title("Simulated scene: normal tracks (grey) and one of each anomaly")
    fig.tight_layout()
    fig.savefig(FIG / "scene.png")
    plt.close(fig)


def benchmark_figures():
    df = pd.read_csv(RES / "benchmark_raw.csv")
    pick = [
        "Rules",
        "Autoencoder [shape]",
        "IForest [kin]",
        "OC-SVM [kin]",
        "OC-SVM [kin+ctx]",
        "Gaussian [kin+ctx]",
        "Ensemble OC-SVM+Gaussian [kin+ctx]",
        "Hybrid: rules + OC-SVM [kin+ctx]",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True)
    for ax, metric, title in zip(axes, ["auroc", "tpr@1fpr"], ["AUROC", "Detection rate at 1% false alarms"]):
        for m in pick:
            g = df[df.model == m].groupby("subtlety")[metric].agg(["mean", "std"])
            ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, capsize=2, lw=1.2, label=m)
        ax.set_xlabel("anomaly subtlety")
        ax.set_title(title)
        ax.set_xticks([0, 0.5, 1.0])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG / "benchmark_subtlety.png")
    plt.close(fig)

    hard = df[df.subtlety == 1.0]
    rows = ["Rules", "Autoencoder [shape]", "OC-SVM [kin]", "OC-SVM [kin+ctx]", "Hybrid: rules + OC-SVM [kin+ctx]"]
    M = np.array([[hard[hard.model == r][f"auroc_{k}"].mean() for k in ANOMALY_TYPES] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 2.8))
    im = ax.imshow(M, cmap="viridis", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(ANOMALY_TYPES)), [k.replace("_", " ") for k in ANOMALY_TYPES])
    ax.set_yticks(range(len(rows)), rows)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if M[i, j] < 0.8 else "k")
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title("AUROC per behaviour, subtlety 1.0")
    fig.tight_layout()
    fig.savefig(FIG / "per_behaviour.png")
    plt.close(fig)


def tracking_figure():
    df = pd.read_csv(RES / "tracking_raw.csv")
    conds = list(dict.fromkeys(df.condition))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, metric in zip(axes, ["mota", "idf1"]):
        for i, t in enumerate(["greedy IoU", "SORT", "SORT + distance pass"]):
            g = df[df.tracker == t].groupby("condition")[metric].mean().reindex(conds)
            ax.bar(np.arange(len(conds)) + (i - 1) * 0.27, g.values, width=0.27, label=t)
        ax.set_xticks(range(len(conds)), conds, rotation=20)
        ax.set_title(metric.upper())
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "tracking.png")
    plt.close(fig)


def e2e_figure():
    df = pd.read_csv(RES / "end_to_end_raw.csv")
    df = df[df.condition != "no tracker (oracle)"]
    oracle = pd.read_csv(RES / "end_to_end_raw.csv").query("condition == 'no tracker (oracle)'")["tpr@5fpr"].mean()
    conds = list(dict.fromkeys(df.condition))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    runs = [
        ("full", "trained on full walks"),
        ("crops", "+ random crops"),
        ("tracked", "trained on tracker output"),
        ("tracked, OC-SVM only", "tracker output, OC-SVM only"),
    ]
    for i, (t, label) in enumerate(runs):
        g = df[df.training == t].groupby("condition")["tpr@5fpr"].agg(["mean", "std"]).reindex(conds)
        ax.bar(np.arange(len(conds)) + (i - 1.5) * 0.2, g["mean"], yerr=g["std"], width=0.2, capsize=2, label=label)
    ax.axhline(oracle, color="k", ls=":", lw=1, label="no tracking errors")
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("TPR at 5% FPR (per person)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "end_to_end.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    scene_figure()
    for name, fn in [
        ("benchmark_raw.csv", benchmark_figures),
        ("tracking_raw.csv", tracking_figure),
        ("end_to_end_raw.csv", e2e_figure),
    ]:
        if (RES / name).exists():
            fn()
        else:
            print(f"skipping, {name} not found")


if __name__ == "__main__":
    main()
