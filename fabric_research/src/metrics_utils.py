"""Comprehensive evaluation metrics & publication-grade statistical tests."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) on multi-class probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correctness[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    minority_classes: Sequence[int] | None = None,
) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = sorted(np.unique(y_true).tolist())

    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_map = {int(c): float(v) for c, v in zip(labels, per_class)}

    out: Dict[str, object] = {
        "accuracy": float((y_true == y_pred).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1": per_class_map,
    }
    if minority_classes:
        vals = [per_class_map[int(c)] for c in minority_classes if int(c) in per_class_map]
        out["minority_f1"] = float(np.mean(vals)) if vals else float("nan")
    else:
        # Bottom-2 classes by support as fallback
        counts = {c: int((y_true == c).sum()) for c in labels}
        bottom = sorted(counts, key=lambda k: counts[k])[: min(2, len(counts))]
        out["minority_f1"] = float(np.mean([per_class_map[c] for c in bottom]))

    if y_prob is not None:
        yp = np.asarray(y_prob, dtype=np.float64)
        out["ece"] = compute_ece(y_true, yp)
        onehot = np.zeros_like(yp)
        for i, cls in enumerate(y_true):
            if 0 <= cls < yp.shape[1]:
                onehot[i, cls] = 1.0
        out["brier"] = float(np.mean(np.sum((yp - onehot) ** 2, axis=1)))
    return out


def compute_oscr_curve(
    y_known_true: np.ndarray,
    y_known_pred: np.ndarray,
    known_ood_scores: np.ndarray,
    unknown_ood_scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute exact Open-Set Classification Rate (OSCR) curve and area.

    Higher OOD score indicates more anomalous / unknown.
    """
    y_t = np.asarray(y_known_true, dtype=np.int64)
    y_p = np.asarray(y_known_pred, dtype=np.int64)
    sk = np.asarray(known_ood_scores, dtype=np.float64)
    su = np.asarray(unknown_ood_scores, dtype=np.float64)

    correct_known = (y_t == y_p)
    thresholds = np.unique(np.concatenate([sk, su]))
    thresholds = np.concatenate([[-np.inf], thresholds, [np.inf]])

    ccr = np.array([np.mean(correct_known & (sk <= thr)) for thr in thresholds], dtype=np.float64)
    fpr = np.array([np.mean(su <= thr) for thr in thresholds], dtype=np.float64)
    order = np.argsort(fpr)
    fpr_s, ccr_s = fpr[order], ccr[order]
    area = float(np.trapezoid(ccr_s, fpr_s)) if hasattr(np, "trapezoid") else float(np.trapz(ccr_s, fpr_s))
    return fpr_s, ccr_s, area


def compute_openset_metrics(
    y_known_true: np.ndarray,
    y_known_pred: np.ndarray,
    known_ood_scores: np.ndarray,
    unknown_ood_scores: np.ndarray,
) -> Dict[str, float]:
    """Compute AUROC, AUPR-Out, FPR@95%TPR, OSCR, and Harmonic H-score."""
    sk = np.asarray(known_ood_scores, dtype=np.float64)
    su = np.asarray(unknown_ood_scores, dtype=np.float64)
    y_bin = np.concatenate([np.zeros(len(sk), dtype=np.int64), np.ones(len(su), dtype=np.int64)])
    s_all = np.concatenate([sk, su])

    auroc = float(roc_auc_score(y_bin, s_all))
    aupr_out = float(average_precision_score(y_bin, s_all))

    # Threshold keeping 95% of known samples as known (i.e., 5% false reject)
    thr_95 = float(np.quantile(sk, 0.95))
    # FPR@95%TPR for OOD detection (95% of unknowns detected as unknown)
    thr_unk95 = float(np.quantile(su, 0.05))
    fpr_at_95 = float(np.mean(sk >= thr_unk95))

    _, _, oscr = compute_oscr_curve(y_known_true, y_known_pred, sk, su)

    # H-score at known-95% operating threshold
    y_t = np.asarray(y_known_true, dtype=np.int64)
    y_p = np.asarray(y_known_pred, dtype=np.int64)
    acc_k = float(np.mean((y_t == y_p) & (sk <= thr_95)))
    acc_u = float(np.mean(su > thr_95))
    h_score = float(2.0 * acc_k * acc_u / (acc_k + acc_u)) if (acc_k + acc_u) > 0 else 0.0

    return {
        "auroc": auroc,
        "aupr_out": aupr_out,
        "fpr_at_95tpr": fpr_at_95,
        "oscr": oscr,
        "h_score": h_score,
        "known_acc_at_thr95": acc_k,
        "unknown_recall_at_thr95": acc_u,
    }


def compute_continual_metrics(
    base_acc_before: float,
    base_acc_after: float,
    novel_acc_after: float,
) -> Dict[str, float]:
    """Metrics for base -> incremental novel session."""
    forgetting = max(0.0, float(base_acc_before - base_acc_after))
    hm = (
        float(2.0 * base_acc_after * novel_acc_after / (base_acc_after + novel_acc_after))
        if (base_acc_after + novel_acc_after) > 0
        else 0.0
    )
    avg_inc = 0.5 * (float(base_acc_before) + 0.5 * (float(base_acc_after) + float(novel_acc_after)))
    return {
        "base_acc_before": float(base_acc_before),
        "base_acc_after": float(base_acc_after),
        "novel_acc_after": float(novel_acc_after),
        "forgetting_rate": forgetting,
        "harmonic_mean": hm,
        "avg_incremental_acc": float(avg_inc),
    }


def compute_rmg_inspection_cost(
    y_is_defect: np.ndarray,
    y_flagged: np.ndarray,
    cost_fn: float = 5.0,
    cost_fp: float = 1.0,
) -> Dict[str, float]:
    """Expected garment-factory inspection cost per 100 inspected fabric patches."""
    yt = np.asarray(y_is_defect, dtype=np.int64)
    yf = np.asarray(y_flagged, dtype=np.int64)
    fn = int(((yt == 1) & (yf == 0)).sum())
    fp = int(((yt == 0) & (yf == 1)).sum())
    tp = int(((yt == 1) & (yf == 1)).sum())
    tn = int(((yt == 0) & (yf == 0)).sum())
    n = max(len(yt), 1)
    total_cost = fn * float(cost_fn) + fp * float(cost_fp)
    return {
        "cost_per_100": float(100.0 * total_cost / n),
        "miss_rate": float(fn / max(fn + tp, 1)),
        "false_alarm_rate": float(fp / max(fp + tn, 1)),
        "flag_rate": float(yf.mean()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_clustering_metrics(embeddings: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Latent representation geometry metrics (Silhouette, Davies-Bouldin, ARI)."""
    from sklearn.cluster import KMeans

    z = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_cls = len(np.unique(y))
    if n_cls < 2 or len(y) <= n_cls:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan"), "ari": float("nan")}
    km = KMeans(n_clusters=n_cls, n_init=10, random_state=42).fit_predict(z)
    return {
        "silhouette": float(silhouette_score(z, y, metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(z, y)),
        "ari": float(adjusted_rand_score(y, km)),
    }


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Paired percentile bootstrap CI and exact (k+1)/(B+1) two-sided p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    k_pos = int(np.sum(boot_means <= 0.0))
    k_neg = int(np.sum(boot_means >= 0.0))
    p_val = float(min(1.0, 2.0 * (min(k_pos, k_neg) + 1.0) / (float(n_boot) + 1.0)))
    return {"mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi, "p_value": p_val}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return [float(x) for x in adj]


def nadeau_bengio_ttest(
    diffs: Sequence[float],
    n_train: int,
    n_test: int,
) -> Dict[str, float]:
    """Nadeau & Bengio (2003) corrected resampled paired t-test."""
    d = np.asarray(diffs, dtype=np.float64)
    k = len(d)
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1)) if k > 1 else 0.0
    correction = (1.0 / k) + (float(n_test) / max(float(n_train), 1.0))
    se = float(np.sqrt(max(correction * var_d, 1e-18)))
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(k - 1, 1)))
    t_crit = float(stats.t.ppf(0.975, df=max(k - 1, 1)))
    return {
        "mean_diff": mean_d,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "df": max(k - 1, 1),
        "ci_low": mean_d - t_crit * se,
        "ci_high": mean_d + t_crit * se,
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired Cohen's d effect size."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    std = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    if std < 1e-12:
        return 0.0
    return float(np.mean(d) / std)


def compute_xai_bbox_metrics(
    heatmaps: np.ndarray,
    bboxes_list: Sequence[Sequence[Tuple[int, float, float, float, float]]],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Quantitative localization metrics against ground-truth YOLO bounding boxes.

    Matches Islam et al. (2026) XAI evaluation:
      - iou_heat: IoU between binarized heatmap (hm >= threshold) and GT bbox mask
      - point_acc: Pointing Accuracy (1 if argmax pixel lies inside GT bbox mask)
      - relevance_score: fraction of heatmap intensity falling inside GT bbox mask
    """
    hms = np.asarray(heatmaps, dtype=np.float64)
    if hms.ndim != 3:
        raise ValueError(f"Expected 3D heatmaps [N, H, W], got shape {hms.shape}")

    ious: List[float] = []
    points: List[float] = []
    relevances: List[float] = []

    _, h, w = hms.shape
    for i, boxes in enumerate(bboxes_list):
        if i >= len(hms) or not boxes:
            continue
        gt_mask = np.zeros((h, w), dtype=bool)
        for _cls, cx, cy, bw, bh in boxes:
            x0 = int(np.clip(np.floor((cx - 0.5 * bw) * w), 0, w - 1))
            x1 = int(np.clip(np.ceil((cx + 0.5 * bw) * w), x0 + 1, w))
            y0 = int(np.clip(np.floor((cy - 0.5 * bh) * h), 0, h - 1))
            y1 = int(np.clip(np.ceil((cy + 0.5 * bh) * h), y0 + 1, h))
            gt_mask[y0:y1, x0:x1] = True
        if not gt_mask.any():
            continue

        hm = np.clip(hms[i], 0.0, None)
        pred_mask = hm >= float(threshold)
        inter = float(np.logical_and(pred_mask, gt_mask).sum())
        union = float(np.logical_or(pred_mask, gt_mask).sum())
        ious.append(inter / union if union > 0 else 0.0)

        py, px = np.unravel_index(int(np.argmax(hm)), (h, w))
        points.append(1.0 if gt_mask[py, px] else 0.0)

        total_energy = float(hm.sum())
        relevances.append(float(hm[gt_mask].sum()) / total_energy if total_energy > 1e-12 else 0.0)

    if not ious:
        return {"iou_heat": float("nan"), "point_acc": float("nan"), "relevance_score": float("nan"), "n_eval": 0}
    return {
        "iou_heat": float(np.mean(ious)),
        "point_acc": float(np.mean(points)),
        "relevance_score": float(np.mean(relevances)),
        "n_eval": len(ious),
    }
