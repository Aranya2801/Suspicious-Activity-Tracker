from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from ai_models.tracking.iou import iou_matrix


def anomaly_metrics(y_true, scores, fpr_points=(0.01, 0.05)) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, float)
    out = {"auroc": roc_auc_score(y_true, scores), "auprc": average_precision_score(y_true, scores)}
    fpr, tpr, _ = roc_curve(y_true, scores)
    for f in fpr_points:
        # best TPR with FPR <= f (step function, no interpolation)
        out[f"tpr@{int(f * 100)}fpr"] = float(tpr[fpr <= f].max()) if (fpr <= f).any() else 0.0
    return out


def mot_metrics(gt_frames, pred_frames, iou_thr: float = 0.5) -> dict:
    """CLEAR-MOT (Bernardin & Stiefelhagen 2008) and IDF1 (Ristani et al. 2016).

    gt_frames / pred_frames: per frame, list of (id, box).
    Matching per frame keeps last frame's correspondences when they still
    overlap enough, and fills the rest with Hungarian on IoU, as in the
    CLEAR-MOT definition. Good enough to compare trackers against each
    other; for leaderboard numbers use py-motmetrics / TrackEval.
    """
    n_gt = fp = fn = idsw = matches_total = 0
    last_match: dict[int, int] = {}
    # co-occurrence counts for IDF1
    pair_count: dict[tuple[int, int], int] = defaultdict(int)
    gt_len: dict[int, int] = defaultdict(int)
    pr_len: dict[int, int] = defaultdict(int)

    for gt, pr in zip(gt_frames, pred_frames):
        g_ids = [g for g, _ in gt]
        p_ids = [p for p, _ in pr]
        n_gt += len(gt)
        for g in g_ids:
            gt_len[g] += 1
        for p in p_ids:
            pr_len[p] += 1
        if not gt or not pr:
            fn += len(gt)
            fp += len(pr)
            continue
        iou = iou_matrix(np.array([b for _, b in gt]), np.array([b for _, b in pr]))

        # IDF1 counts every overlapping pair, not only the CLEAR-MOT matches
        for i, g in enumerate(g_ids):
            for j, p in enumerate(p_ids):
                if iou[i, j] >= iou_thr:
                    pair_count[(g, p)] += 1

        cost = np.where(iou >= iou_thr, 1 - iou, 1e6)
        # keep previous correspondences
        for i, g in enumerate(g_ids):
            if g in last_match and last_match[g] in p_ids:
                j = p_ids.index(last_match[g])
                if iou[i, j] >= iou_thr:
                    cost[i, j] = -1.0
        rows, cols = linear_sum_assignment(cost)
        matched = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e5]
        for r, c in matched:
            g, p = g_ids[r], p_ids[c]
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p
        matches_total += len(matched)
        fn += len(gt) - len(matched)
        fp += len(pr) - len(matched)

    mota = 1.0 - (fn + fp + idsw) / max(n_gt, 1)

    # IDF1: one-to-one assignment of gt ids to predicted ids maximising overlap
    g_list, p_list = sorted(gt_len), sorted(pr_len)
    gi = {g: i for i, g in enumerate(g_list)}
    pj = {p: j for j, p in enumerate(p_list)}
    M = np.zeros((len(g_list), len(p_list)))
    for (g, p), c in pair_count.items():
        M[gi[g], pj[p]] = c
    idtp = 0.0
    if M.size:
        r, c = linear_sum_assignment(-M)
        idtp = float(M[r, c].sum())
    total_gt, total_pr = sum(gt_len.values()), sum(pr_len.values())
    idf1 = 2 * idtp / max(total_gt + total_pr, 1)

    return {
        "mota": mota,
        "idf1": idf1,
        "id_switches": idsw,
        "recall": matches_total / max(n_gt, 1),
        "precision": matches_total / max(matches_total + fp, 1),
        "fp": fp,
        "fn": fn,
    }
