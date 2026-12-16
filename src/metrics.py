"""
Evaluation metrics, Bootstrap 95% CIs, session-level aggregation, and statistical
significance tests aligned with Alayed (2015) and Weatherton (2025).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute comprehensive binary anti-cheat metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    fpr = fp / max(fp + tn, 1)

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else float("nan")

    # Compute TPR at strict <=1% FPR and <=5% FPR operating points
    tpr_at_1pct = float("nan")
    tpr_at_5pct = float("nan")
    if has_both:
        fprs, tprs, _ = roc_curve(y_true, y_score)
        m1 = fprs <= 0.01
        m5 = fprs <= 0.05
        tpr_at_1pct = float(tprs[m1].max()) if m1.any() else 0.0
        tpr_at_5pct = float(tprs[m5].max()) if m5.any() else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_tpr": float(tpr),
        "specificity_tnr": float(tnr),
        "fpr": float(fpr),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_pred)) > 1 else 0.0,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tpr_at_fpr_1pct": tpr_at_1pct,
        "tpr_at_fpr_5pct": tpr_at_5pct,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(threshold),
    }


def find_threshold_for_max_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_fpr: float = 0.01,
) -> float:
    """
    Choose the lowest threshold on `y_score` achieving FPR <= `max_fpr` on normal samples
    (maximizing TPR under a strict False Positive budget).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    neg_scores = y_score[y_true == 0]
    if len(neg_scores) == 0:
        return 0.5
    if max_fpr <= 0.0:
        return float(np.max(neg_scores) + 1e-6)
    # Quantile (1 - max_fpr) of legitimate scores
    q = float(np.quantile(neg_scores, 1.0 - max_fpr))
    return q + 1e-7


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    metric_key: str = "f1",
    n_iter: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute (point_estimate, ci_low_95, ci_high_95) using non-parametric bootstrap
    (aligned with Alayed 2015's 95% Bootstrap Confidence Intervals).
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    n = len(y_true)
    point = compute_binary_metrics(y_true, y_score, threshold=threshold)[metric_key]

    vals = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if metric_key in ("roc_auc", "pr_auc") and len(np.unique(yt)) < 2:
            vals[i] = point
        else:
            vals[i] = compute_binary_metrics(yt, ys, threshold=threshold)[metric_key]

    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def aggregate_windows_to_sessions(
    df_meta: pd.DataFrame,
    scores: np.ndarray,
    window_threshold: float = 0.5,
    top_k_frac: float = 0.35,
) -> pd.DataFrame:
    """
    Aggregate window-level cheat probabilities to session-level scores
    (Weatherton 2025: fraction of flagged windows + mean/top-k probability).
    """
    tmp = df_meta[["session_id", "base_session_id", "player_guid", "role", "fold", "label_binary", "cheat_family", "severity"]].copy()
    tmp["win_score"] = np.asarray(scores, dtype=np.float64)
    tmp["win_flagged"] = (tmp["win_score"] >= window_threshold).astype(np.float64)

    rows = []
    for sid, grp in tmp.groupby("session_id", sort=False):
        sc = np.sort(grp["win_score"].to_numpy())
        k = max(1, int(np.ceil(len(sc) * top_k_frac)))
        rows.append(
            {
                "session_id": sid,
                "base_session_id": grp["base_session_id"].iloc[0],
                "player_guid": grp["player_guid"].iloc[0],
                "role": grp["role"].iloc[0],
                "fold": int(grp["fold"].iloc[0]),
                "label_binary": int(grp["label_binary"].iloc[0]),
                "cheat_family": grp["cheat_family"].iloc[0],
                "severity": grp["severity"].iloc[0],
                "n_windows": int(len(grp)),
                "score_mean": float(sc.mean()),
                "score_p75": float(np.percentile(sc, 75)),
                "score_topk_mean": float(sc[-k:].mean()),
                "score_max": float(sc[-1]),
                "flagged_frac": float(grp["win_flagged"].mean()),
            }
        )
    return pd.DataFrame(rows)


def paired_fold_ttest(scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
    """Two-sided paired t-test across CV folds (Weatherton 2025)."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "t_stat": 0.0, "p_value": 1.0}
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "mean_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }
