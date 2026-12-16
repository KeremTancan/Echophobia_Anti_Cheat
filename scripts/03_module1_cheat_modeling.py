"""
Phase 3 — Module 1: Supervised Cheat Modeling (Alayed 2015 + Weatherton 2025 + Austad 2023)

Executes 5 comprehensive, leakage-free (Player-Grouped 5-Fold CV) experiments:
  - Exp 1A: Sliding Window Size Comparison (10s vs 30s vs 60s) across 7 classifiers
            (LogisticRegression, SVM-Linear, SVM-RBF, RandomForest, XGBoost, LightGBM, CatBoost)
  - Exp 1B: Input-Only (49) vs. Input+GameState (79) Feature Ablation (Weatherton 2025)
  - Exp 1C: Correlation Filtering (|r|>0.90) + Top-K Feature Selection (Austad 2023)
  - Exp 1D: Multi-Class 6-Class Cheat Family Classification (Alayed Grouped Mode)
            + Per-Cheat Blatant vs. Stealth Breakdown
  - Exp 1E: Window -> Session-Level Aggregation, Strict <=1% FPR Optimization,
            95% Bootstrap CIs (Alayed 2015), and Paired Fold t-Tests (Weatherton 2025)

Outputs:
  - data/processed/oof_module1_30s.parquet (for Module 3 Decider)
  - reports/phase3_module1_results.json
  - reports/phase3_module1_report.md
  - reports/figures/phase3_module1/*.png (5 publication figures)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cheat_simulator import CHEAT_FAMILIES
from src.config import load_config
from src.feature_engineering import ALL_FEATURES, INPUT_ONLY_FEATURES
from src.metrics import (
    aggregate_windows_to_sessions,
    bootstrap_ci,
    compute_binary_metrics,
    find_threshold_for_max_fpr,
    paired_fold_ttest,
)


def sample_balanced_train(df_train: pd.DataFrame, seed: int, max_per_class: int | None = None) -> pd.DataFrame:
    """
    Create a 1:1 balanced (Normal vs Cheat) training slice stratified equally across
    all 5 cheat families x 2 severities, strictly within the training folds.
    """
    rng = np.random.default_rng(seed)
    norm_df = df_train[df_train["label_binary"] == 0]
    cheat_df = df_train[df_train["label_binary"] == 1]

    n_norm = len(norm_df)
    if max_per_class is not None and n_norm > max_per_class:
        norm_idx = rng.choice(norm_df.index.to_numpy(), size=max_per_class, replace=False)
        norm_df = df_train.loc[norm_idx]
        n_norm = len(norm_df)

    # Sample equal budget per (cheat_family, severity) stratum
    strata = list(cheat_df.groupby(["cheat_family", "severity"], sort=True))
    per_stratum = max(1, n_norm // max(len(strata), 1))
    cheat_parts = []
    for _, grp in strata:
        k = min(len(grp), per_stratum)
        idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
        cheat_parts.append(df_train.loc[idx])
    cheat_sampled = pd.concat(cheat_parts, axis=0)
    return pd.concat([norm_df, cheat_sampled], axis=0).sample(frac=1.0, random_state=seed)


def make_model(name: str, seed: int) -> Any:
    if name == "LogisticRegression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ])
    if name == "SVM-Linear":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=3000, random_state=seed), cv=3)),
        ])
    if name == "SVM-RBF":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=2.0, kernel="rbf", gamma="scale", probability=True, random_state=seed)),
        ])
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=250, max_depth=18, min_samples_leaf=2,
            n_jobs=-1, random_state=seed,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            n_jobs=-1, random_state=seed, verbosity=0,
        )
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85,
            n_jobs=-1, random_state=seed, verbose=-1,
        )
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=350, depth=6, learning_rate=0.07,
            random_seed=seed, verbose=0, thread_count=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def run_binary_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    model_name: str,
    n_splits: int,
    seed: int,
) -> Tuple[np.ndarray, List[float], np.ndarray | None]:
    """
    Run strict Player-Grouped 5-Fold CV and return:
      - oof_probs: out-of-fold cheat probability for every row in `df`
      - fold_aucs: per-fold ROC-AUC list (for paired t-tests)
      - feature_importances: mean feature importance across folds (if supported)
    """
    oof_probs = np.zeros(len(df), dtype=np.float64)
    fold_aucs: List[float] = []
    importances: List[np.ndarray] = []

    max_cap = 3000 if model_name == "SVM-RBF" else None

    for f in range(n_splits):
        val_mask = (df["fold"] == f).to_numpy()
        train_df = sample_balanced_train(df.loc[~val_mask], seed=seed + f, max_per_class=max_cap)

        X_tr = train_df[feature_cols].to_numpy(dtype=np.float32)
        y_tr = train_df["label_binary"].to_numpy(dtype=np.int32)
        X_va = df.loc[val_mask, feature_cols].to_numpy(dtype=np.float32)
        y_va = df.loc[val_mask, "label_binary"].to_numpy(dtype=np.int32)

        clf = make_model(model_name, seed=seed + f)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_va)[:, 1]
        oof_probs[val_mask] = probs

        m_fold = compute_binary_metrics(y_va, probs, threshold=0.5)
        fold_aucs.append(m_fold["roc_auc"])

        if hasattr(clf, "feature_importances_"):
            imp = np.asarray(clf.feature_importances_, dtype=np.float64)
            imp = imp / max(imp.sum(), 1e-12)
            importances.append(imp)

    mean_imp = np.mean(importances, axis=0) if importances else None
    return oof_probs, fold_aucs, mean_imp


def evaluate_oof_full(
    df: pd.DataFrame,
    oof_probs: np.ndarray,
    max_fpr: float = 0.01,
) -> Dict[str, Any]:
    """Evaluate OOF probabilities at both window level and session level (<=1% FPR)."""
    y_win = df["label_binary"].to_numpy(dtype=int)
    win_m_05 = compute_binary_metrics(y_win, oof_probs, threshold=0.5)

    # Calibrate strict <=max_fpr threshold via nested out-of-fold normal quantiles (zero leakage!)
    sess_df = aggregate_windows_to_sessions(df, oof_probs, window_threshold=0.5, top_k_frac=0.35)
    y_sess = sess_df["label_binary"].to_numpy(dtype=int)
    s_score = sess_df["score_topk_mean"].to_numpy(dtype=float)

    # Nested CV threshold calibration so test fold normal scores are NEVER used to pick threshold
    nested_preds = np.zeros(len(sess_df), dtype=int)
    fold_thresholds = []
    for f in sorted(sess_df["fold"].unique()):
        tr_m = (sess_df["fold"] != f).to_numpy()
        va_m = ~tr_m
        thr_f = find_threshold_for_max_fpr(y_sess[tr_m], s_score[tr_m], max_fpr=max_fpr)
        fold_thresholds.append(thr_f)
        nested_preds[va_m] = (s_score[va_m] >= thr_f).astype(int)

    # Global threshold for ROC/operating summary + strictly nested FPR/TPR
    global_thr = float(np.mean(fold_thresholds))
    sess_m_05 = compute_binary_metrics(y_sess, s_score, threshold=0.5)
    sess_m_strict = compute_binary_metrics(y_sess, s_score, threshold=global_thr)

    # Exact nested CV session confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_sess, nested_preds, labels=[0, 1]).ravel()
    sess_nested = {
        "accuracy": float((tp + tn) / max(tp + tn + fp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall_tpr": float(tp / max(tp + fn, 1)),
        "fpr": float(fp / max(fp + tn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "mean_calibrated_threshold": global_thr,
    }

    return {
        "window_at_0_5": win_m_05,
        "session_at_0_5": sess_m_05,
        "session_strict_fpr_nested": sess_nested,
        "session_strict_global_thr": sess_m_strict,
        "sess_df": sess_df,
    }


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    n_splits = int(cfg["modeling"]["cv_folds"])
    max_fpr = float(cfg["modeling"]["target_max_fpr"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"]) / "phase3_module1"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams["savefig.dpi"] = 300

    model_names = [
        "LogisticRegression",
        "SVM-Linear",
        "SVM-RBF",
        "RandomForest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    ]
    window_sizes = [10, 30, 60]

    # ------------------------------------------------------------------
    # Exp 1A: Sliding Window Size Comparison (10s vs 30s vs 60s) x 7 Models
    # ------------------------------------------------------------------
    print("=" * 72)
    print("[Exp 1A] Window-Size (10s / 30s / 60s) x 7 Classifiers Benchmark")
    print("=" * 72)

    exp1a_records = []
    oof_store_30s: Dict[str, np.ndarray] = {}
    fold_aucs_30s: Dict[str, List[float]] = {}
    importances_30s: Dict[str, np.ndarray] = {}
    df_30s: pd.DataFrame | None = None

    for w in window_sizes:
        df_w = pd.read_parquet(processed_dir / f"windows_{w}s.parquet")
        if w == 30:
            df_30s = df_w
        print(f"\n--- Window Size: {w}s ({len(df_w):,} windows) ---")
        for mname in model_names:
            oof_p, f_aucs, imp = run_binary_cv(df_w, ALL_FEATURES, mname, n_splits=n_splits, seed=seed)
            ev = evaluate_oof_full(df_w, oof_p, max_fpr=max_fpr)
            wm = ev["window_at_0_5"]
            sm = ev["session_at_0_5"]
            sn = ev["session_strict_fpr_nested"]

            rec = {
                "window_sec": w,
                "model": mname,
                "win_acc": wm["accuracy"],
                "win_f1": wm["f1"],
                "win_mcc": wm["mcc"],
                "win_roc_auc": wm["roc_auc"],
                "win_fpr": wm["fpr"],
                "win_tpr_at_1pct_fpr": wm["tpr_at_fpr_1pct"],
                "sess_acc_05": sm["accuracy"],
                "sess_f1_05": sm["f1"],
                "sess_roc_auc": sm["roc_auc"],
                "sess_fpr_05": sm["fpr"],
                "sess_tpr_05": sm["recall_tpr"],
                "sess_strict_tpr": sn["recall_tpr"],
                "sess_strict_fpr": sn["fpr"],
                "sess_strict_f1": sn["f1"],
                "sess_strict_fp_count": sn["fp"],
                "fold_aucs": f_aucs,
            }
            exp1a_records.append(rec)
            print(
                f"  {mname:18s} | Win AUC={wm['roc_auc']:.4f} F1={wm['f1']:.4f} FPR={wm['fpr']*100:4.2f}% | "
                f"Sess AUC={sm['roc_auc']:.4f} StrictTPR={sn['recall_tpr']*100:5.2f}% "
                f"StrictFPR={sn['fpr']*100:4.2f}% (FP={sn['fp']})"
            )

            if w == 30:
                oof_store_30s[mname] = oof_p
                fold_aucs_30s[mname] = f_aucs
                if imp is not None:
                    importances_30s[mname] = imp

    assert df_30s is not None
    exp1a_df = pd.DataFrame(exp1a_records)

    # Identify best model on 30s by Session ROC-AUC then Window ROC-AUC
    sub30 = exp1a_df[exp1a_df["window_sec"] == 30].sort_values(
        ["sess_roc_auc", "win_roc_auc"], ascending=False
    )
    best_model_name = str(sub30.iloc[0]["model"])
    print(f"\n>>> Best 30s Module 1 Classifier: {best_model_name}")

    # ------------------------------------------------------------------
    # Exp 1B: Weatherton (2025) Input-Only (49) vs. Input+GameState (79) Ablation
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("[Exp 1B] Input-Only (49) vs. Input+GameState (79) Ablation (30s)")
    print("=" * 72)

    ablation_models = ["RandomForest", "XGBoost", "LightGBM", "CatBoost"]
    ablation_records = []
    for mname in ablation_models:
        oof_in, f_aucs_in, _ = run_binary_cv(df_30s, INPUT_ONLY_FEATURES, mname, n_splits=n_splits, seed=seed)
        ev_in = evaluate_oof_full(df_30s, oof_in, max_fpr=max_fpr)
        ev_full = evaluate_oof_full(df_30s, oof_store_30s[mname], max_fpr=max_fpr)
        ttest = paired_fold_ttest(fold_aucs_30s[mname], f_aucs_in)

        rec = {
            "model": mname,
            "input_only_win_auc": ev_in["window_at_0_5"]["roc_auc"],
            "input_only_win_f1": ev_in["window_at_0_5"]["f1"],
            "input_only_sess_strict_tpr": ev_in["session_strict_fpr_nested"]["recall_tpr"],
            "full_win_auc": ev_full["window_at_0_5"]["roc_auc"],
            "full_win_f1": ev_full["window_at_0_5"]["f1"],
            "full_sess_strict_tpr": ev_full["session_strict_fpr_nested"]["recall_tpr"],
            "delta_win_auc": ev_full["window_at_0_5"]["roc_auc"] - ev_in["window_at_0_5"]["roc_auc"],
            "delta_sess_strict_tpr": (
                ev_full["session_strict_fpr_nested"]["recall_tpr"]
                - ev_in["session_strict_fpr_nested"]["recall_tpr"]
            ),
            "paired_ttest_auc": ttest,
        }
        ablation_records.append(rec)
        print(
            f"  {mname:14s} | Input-Only AUC={rec['input_only_win_auc']:.4f} (SessTPR={rec['input_only_sess_strict_tpr']*100:5.2f}%) "
            f"-> Full AUC={rec['full_win_auc']:.4f} (SessTPR={rec['full_sess_strict_tpr']*100:5.2f}%) "
            f"| ΔAUC=+{rec['delta_win_auc']:.4f} (p={ttest['p_value']:.4f})"
        )

    # ------------------------------------------------------------------
    # Exp 1C: Austad (2023) Correlation Filtering + Top-K Feature Selection
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("[Exp 1C] Feature Selection (Correlation Filter |r|>0.90 & Top-K Pruning)")
    print("=" * 72)

    # Compute correlation strictly on normal+cheat feature matrix
    corr_mat = df_30s[ALL_FEATURES].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    high_corr_drop = [col for col in upper.columns if any(upper[col] > 0.90)]
    corr_kept = [c for c in ALL_FEATURES if c not in high_corr_drop]

    # Rank features by mean normalized importance across RF/XGB/LGBM/CatBoost
    mean_imp_all = np.mean([importances_30s[m] for m in ablation_models if m in importances_30s], axis=0)
    feat_rank_df = pd.DataFrame({"feature": ALL_FEATURES, "importance": mean_imp_all}).sort_values(
        "importance", ascending=False
    ).reset_index(drop=True)

    fs_configs = [
        ("Full-79", ALL_FEATURES),
        (f"CorrFiltered-{len(corr_kept)}", corr_kept),
        ("Top-35", feat_rank_df["feature"].head(35).tolist()),
        ("Top-20", feat_rank_df["feature"].head(20).tolist()),
        ("Top-12", feat_rank_df["feature"].head(12).tolist()),
    ]
    fs_records = []
    for fs_name, cols in fs_configs:
        oof_fs, _, _ = run_binary_cv(df_30s, cols, best_model_name, n_splits=n_splits, seed=seed)
        ev_fs = evaluate_oof_full(df_30s, oof_fs, max_fpr=max_fpr)
        fs_records.append({
            "feature_set": fs_name,
            "n_features": len(cols),
            "win_roc_auc": ev_fs["window_at_0_5"]["roc_auc"],
            "win_f1": ev_fs["window_at_0_5"]["f1"],
            "sess_roc_auc": ev_fs["session_at_0_5"]["roc_auc"],
            "sess_strict_tpr": ev_fs["session_strict_fpr_nested"]["recall_tpr"],
            "sess_strict_fpr": ev_fs["session_strict_fpr_nested"]["fpr"],
        })
        print(
            f"  {fs_name:18s} ({len(cols):2d} feat) | Win AUC={ev_fs['window_at_0_5']['roc_auc']:.4f} "
            f"| Sess AUC={ev_fs['session_at_0_5']['roc_auc']:.4f} "
            f"| StrictTPR={ev_fs['session_strict_fpr_nested']['recall_tpr']*100:5.2f}% "
            f"FPR={ev_fs['session_strict_fpr_nested']['fpr']*100:4.2f}%"
        )

    # ------------------------------------------------------------------
    # Exp 1D: Multi-Class 6-Class Cheat Family Classification & Blatant vs Stealth
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("[Exp 1D] 6-Class Cheat Family Classification & Per-Cheat Blatant/Stealth Breakdown")
    print("=" * 72)

    class_names = ["normal"] + CHEAT_FAMILIES
    class_to_id = {c: i for i, c in enumerate(class_names)}
    y_mc = df_30s["cheat_family"].map(class_to_id).to_numpy(dtype=np.int32)
    oof_mc_probs = np.zeros((len(df_30s), len(class_names)), dtype=np.float64)

    for f in range(n_splits):
        val_mask = (df_30s["fold"] == f).to_numpy()
        tr_sub = df_30s.loc[~val_mask]
        # Balance across all 6 classes (cap each cheat family to normal count)
        n_norm = int((tr_sub["cheat_family"] == "normal").sum())
        parts = [tr_sub[tr_sub["cheat_family"] == "normal"]]
        rng = np.random.default_rng(seed + 100 + f)
        for fam in CHEAT_FAMILIES:
            fgrp = tr_sub[tr_sub["cheat_family"] == fam]
            idx = rng.choice(fgrp.index.to_numpy(), size=min(len(fgrp), n_norm), replace=False)
            parts.append(tr_sub.loc[idx])
        tr_bal = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed + f)

        X_tr = tr_bal[ALL_FEATURES].to_numpy(dtype=np.float32)
        y_tr_mc = tr_bal["cheat_family"].map(class_to_id).to_numpy(dtype=np.int32)
        X_va = df_30s.loc[val_mask, ALL_FEATURES].to_numpy(dtype=np.float32)

        mc_clf = LGBMClassifier(
            objective="multiclass", num_class=len(class_names),
            n_estimators=300, num_leaves=31, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85,
            n_jobs=-1, random_state=seed + f, verbose=-1,
        )
        mc_clf.fit(X_tr, y_tr_mc)
        oof_mc_probs[val_mask] = mc_clf.predict_proba(X_va)

    # Window-level & Session-level multi-class accuracy
    mc_win_pred = oof_mc_probs.argmax(axis=1)
    mc_win_report = classification_report(y_mc, mc_win_pred, target_names=class_names, output_dict=True, zero_division=0)

    # Session-level multi-class by averaging window class probabilities per session
    mc_sess_df = df_30s[["session_id", "cheat_family", "severity", "label_binary"]].copy()
    for i, cname in enumerate(class_names):
        mc_sess_df[f"p_{cname}"] = oof_mc_probs[:, i]
    mc_sess_agg = mc_sess_df.groupby("session_id", sort=False).agg(
        cheat_family=("cheat_family", "first"),
        severity=("severity", "first"),
        **{f"p_{c}": (f"p_{c}", "mean") for c in class_names},
    ).reset_index()
    y_mc_sess_true = mc_sess_agg["cheat_family"].map(class_to_id).to_numpy(dtype=int)
    p_mat_sess = mc_sess_agg[[f"p_{c}" for c in class_names]].to_numpy()
    y_mc_sess_pred = p_mat_sess.argmax(axis=1)
    mc_sess_report = classification_report(
        y_mc_sess_true, y_mc_sess_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    print(f"  6-Class Window Macro-F1 = {mc_win_report['macro avg']['f1-score']:.4f} | Acc = {mc_win_report['accuracy']:.4f}")
    print(f"  6-Class Session Macro-F1 = {mc_sess_report['macro avg']['f1-score']:.4f} | Acc = {mc_sess_report['accuracy']:.4f}")

    # Per-Cheat Blatant vs Stealth Breakdown using Best Binary Model (30s)
    best_oof = oof_store_30s[best_model_name]
    best_ev = evaluate_oof_full(df_30s, best_oof, max_fpr=max_fpr)
    best_sess_df = best_ev["sess_df"]
    strict_thr = best_ev["session_strict_fpr_nested"]["mean_calibrated_threshold"]

    per_cheat_rows = []
    norm_sess = best_sess_df[best_sess_df["cheat_family"] == "normal"]
    norm_fp_rate = float((norm_sess["score_topk_mean"] >= strict_thr).mean())
    for fam in CHEAT_FAMILIES:
        for sev in ["blatant", "stealth"]:
            sub_s = best_sess_df[(best_sess_df["cheat_family"] == fam) & (best_sess_df["severity"] == sev)]
            sub_w = df_30s[(df_30s["cheat_family"] == fam) & (df_30s["severity"] == sev)]
            sub_w_probs = best_oof[(df_30s["cheat_family"] == fam) & (df_30s["severity"] == sev)]
            # ROC-AUC vs normal sessions
            comb_s = pd.concat([norm_sess, sub_s], axis=0)
            m_sub = compute_binary_metrics(
                comb_s["label_binary"].to_numpy(), comb_s["score_topk_mean"].to_numpy(), threshold=strict_thr
            )
            per_cheat_rows.append({
                "cheat_family": fam,
                "severity": sev,
                "n_sessions": int(len(sub_s)),
                "win_tpr_05": float((sub_w_probs >= 0.5).mean()),
                "sess_tpr_05": float((sub_s["score_topk_mean"] >= 0.5).mean()),
                "sess_tpr_strict": float((sub_s["score_topk_mean"] >= strict_thr).mean()),
                "sess_roc_auc_vs_normal": m_sub["roc_auc"],
                "normal_fpr_at_strict_thr": norm_fp_rate,
            })
            print(
                f"  {fam:17s} [{sev:7s}] | WinTPR@0.5={per_cheat_rows[-1]['win_tpr_05']*100:5.1f}% "
                f"| SessTPR@StrictFPR={per_cheat_rows[-1]['sess_tpr_strict']*100:5.1f}% "
                f"| SessAUC={m_sub['roc_auc']:.4f}"
            )

    # ------------------------------------------------------------------
    # Exp 1E: Bootstrap 95% CIs (Alayed 2015) & Session Threshold Sweep (Weatherton 2025)
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("[Exp 1E] Bootstrap 95% CIs & Session-Level Threshold Sweep")
    print("=" * 72)

    y_sess_all = best_sess_df["label_binary"].to_numpy(dtype=int)
    s_scores_all = best_sess_df["score_topk_mean"].to_numpy(dtype=float)
    n_boot = int(cfg["modeling"]["bootstrap_iterations"])
    ci_acc = bootstrap_ci(y_sess_all, s_scores_all, strict_thr, metric_key="accuracy", n_iter=n_boot, seed=seed)
    ci_f1 = bootstrap_ci(y_sess_all, s_scores_all, strict_thr, metric_key="f1", n_iter=n_boot, seed=seed)
    ci_tpr = bootstrap_ci(y_sess_all, s_scores_all, strict_thr, metric_key="recall_tpr", n_iter=n_boot, seed=seed)
    ci_fpr = bootstrap_ci(y_sess_all, s_scores_all, strict_thr, metric_key="fpr", n_iter=n_boot, seed=seed)
    ci_auc = bootstrap_ci(y_sess_all, s_scores_all, strict_thr, metric_key="roc_auc", n_iter=n_boot, seed=seed)

    print(f"  Best Model ({best_model_name}, 30s, Session-Level @ Strict Threshold={strict_thr:.4f}):")
    print(f"    Accuracy : {ci_acc[0]*100:.2f}%  (95% CI: [{ci_acc[1]*100:.2f}%, {ci_acc[2]*100:.2f}%])")
    print(f"    F1-Score : {ci_f1[0]*100:.2f}%  (95% CI: [{ci_f1[1]*100:.2f}%, {ci_f1[2]*100:.2f}%])")
    print(f"    TPR      : {ci_tpr[0]*100:.2f}%  (95% CI: [{ci_tpr[1]*100:.2f}%, {ci_tpr[2]*100:.2f}%])")
    print(f"    FPR      : {ci_fpr[0]*100:.2f}%  (95% CI: [{ci_fpr[1]*100:.2f}%, {ci_fpr[2]*100:.2f}%])")
    print(f"    ROC-AUC  : {ci_auc[0]:.4f}  (95% CI: [{ci_auc[1]:.4f}, {ci_auc[2]:.4f}])")

    # Paired t-tests between top-3 models on 30s
    top3_models = sub30["model"].head(3).tolist()
    pairwise_ttests = {}
    for i in range(len(top3_models)):
        for j in range(i + 1, len(top3_models)):
            m1, m2 = top3_models[i], top3_models[j]
            pairwise_ttests[f"{m1}_vs_{m2}"] = paired_fold_ttest(fold_aucs_30s[m1], fold_aucs_30s[m2])

    # Save OOF predictions for Module 3 (Decider)
    oof_out = df_30s[
        ["session_id", "base_session_id", "player_guid", "role", "fold", "window_idx",
         "label_binary", "cheat_family", "severity"]
    ].copy()
    for mname in model_names:
        oof_out[f"cm_prob_{mname}"] = oof_store_30s[mname].astype(np.float32)
    oof_out["cm_prob_best"] = best_oof.astype(np.float32)
    for i, cname in enumerate(class_names):
        oof_out[f"mc_prob_{cname}"] = oof_mc_probs[:, i].astype(np.float32)
    oof_out.to_parquet(processed_dir / "oof_module1_30s.parquet", index=False)

    # ------------------------------------------------------------------
    # Generate 5 Publication-Quality Figures
    # ------------------------------------------------------------------
    print("\nGenerating 5 publication-quality Module 1 figures...")

    # Fig 1: Window Size Comparison (10s vs 30s vs 60s)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=exp1a_df, x="model", y="win_roc_auc", hue="window_sec", palette="viridis", edgecolor="black", ax=axes[0])
    axes[0].set_title("Pencere Boyutuna Göre Pencere Düzeyi ROC-AUC (10s / 30s / 60s)")
    axes[0].set_ylabel("Window ROC-AUC")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0.75, 1.01)
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(title="Pencere (sn)")

    sns.barplot(data=exp1a_df, x="model", y="sess_strict_tpr", hue="window_sec", palette="magma", edgecolor="black", ax=axes[1])
    axes[1].set_title("Sıkı ≤%1 FPR Bütçesinde Oturum Düzeyi Yakalama Oranı (TPR)")
    axes[1].set_ylabel("Session TPR (@ Strict ≤1% FPR)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0.40, 1.03)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="Pencere (sn)")
    plt.tight_layout()
    plt.savefig(fig_dir / "01_window_size_and_models_benchmark.png")
    plt.close()

    # Fig 2: ROC Curves (Log-Scale FPR Zoom to highlight <1% FPR regime!)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    for mname in model_names:
        ev_m = evaluate_oof_full(df_30s, oof_store_30s[mname], max_fpr=max_fpr)
        sd = ev_m["sess_df"]
        fprs, tprs, _ = roc_curve(sd["label_binary"], sd["score_topk_mean"])
        auc_v = ev_m["session_at_0_5"]["roc_auc"]
        axes[0].plot(fprs, tprs, lw=2, label=f"{mname} (AUC={auc_v:.4f})")
        axes[1].plot(fprs, tprs, lw=2, label=f"{mname}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Oturum Düzeyi ROC Eğrileri (30s Pencere, Tüm Modeller)")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR)")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_xlim(0.0, 0.05)
    axes[1].set_ylim(0.50, 1.01)
    axes[1].axvline(0.01, color="red", linestyle="--", label="Hedef FPR = %1")
    axes[1].set_title("Düşük FPR Bölgesi Yakınlaştırma (FPR ≤ %5)")
    axes[1].set_xlabel("False Positive Rate (FPR)")
    axes[1].set_ylabel("True Positive Rate (TPR)")
    axes[1].legend(fontsize=8.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(fig_dir / "02_session_roc_low_fpr_zoom.png")
    plt.close()

    # Fig 3: Input-Only vs Input+GameState Ablation (Weatherton 2025)
    abl_df = pd.DataFrame(ablation_records)
    abl_melt = pd.concat([
        abl_df[["model", "input_only_sess_strict_tpr"]].rename(columns={"input_only_sess_strict_tpr": "TPR"}).assign(Set="Input-Only (49)"),
        abl_df[["model", "full_sess_strict_tpr"]].rename(columns={"full_sess_strict_tpr": "TPR"}).assign(Set="Input + GameState (79)"),
    ])
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=abl_melt, x="model", y="TPR", hue="Set", palette=["#94a3b8", "#2563eb"], edgecolor="black", ax=ax)
    ax.set_title("Ablasyon: Sadece Girdi vs. Girdi + Oyun Durumu / Ekolokasyon (Oturum TPR @ <=%1 FPR)")
    ax.set_ylabel("Oturum TPR (Sıkı <=%1 FPR)")
    ax.set_xlabel("")
    ax.set_ylim(0.4, 1.12)
    ax.legend(loc="upper center", ncol=2, frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "03_ablation_input_vs_gamestate.png")
    plt.close()

    # Fig 4: Per-Cheat Blatant vs Stealth Detection & 6-Class Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    pc_df = pd.DataFrame(per_cheat_rows)
    sns.barplot(
        data=pc_df, x="cheat_family", y="sess_tpr_strict", hue="severity",
        palette={"blatant": "#dc2626", "stealth": "#f59e0b"}, edgecolor="black", ax=axes[0]
    )
    axes[0].set_title(f"Hile Türü ve Zorluk Düzeyine Göre Oturum Yakalama ({best_model_name})")
    axes[0].set_ylabel("Session TPR (@ Strict ≤1% FPR)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].tick_params(axis="x", rotation=18)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", padding=2, fontsize=8)

    cm_sess = confusion_matrix(y_mc_sess_true, y_mc_sess_pred, normalize="true")
    sns.heatmap(
        cm_sess * 100.0, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=axes[1]
    )
    axes[1].set_title("6-Sınıflı Hile Ailesi Sınıflandırma Karmaşıklık Matrisi (Oturum %, Normalize)")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")
    axes[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(fig_dir / "04_per_cheat_and_multiclass_cm.png")
    plt.close()

    # Fig 5: Top-20 Feature Importances & Session Flagged-Fraction Threshold Curve
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
    top20 = feat_rank_df.head(20)
    colors = ["#2563eb" if f in INPUT_ONLY_FEATURES else "#7c3aed" for f in top20["feature"]]
    axes[0].barh(top20["feature"][::-1], top20["importance"][::-1], color=colors[::-1], edgecolor="black")
    axes[0].set_title("En Önemli 20 Davranışsal Öznitelik (Mavi=Input, Mor=GameState)")
    axes[0].set_xlabel("Ortalama Normalize Önem (RF/XGB/LGBM/CatBoost)")

    # Session threshold sweep curve (Weatherton 2025 style)
    thrs = np.linspace(0.05, 0.98, 60)
    f1s, fprs_sw, tprs_sw = [], [], []
    for th in thrs:
        m = compute_binary_metrics(y_sess_all, s_scores_all, threshold=float(th))
        f1s.append(m["f1"])
        fprs_sw.append(m["fpr"])
        tprs_sw.append(m["recall_tpr"])
    axes[1].plot(thrs, tprs_sw, lw=2.2, color="#16a34a", label="Session TPR (Recall)")
    axes[1].plot(thrs, f1s, lw=2.2, color="#2563eb", label="Session F1-Score")
    axes[1].plot(thrs, fprs_sw, lw=2.2, color="#dc2626", label="Session FPR")
    axes[1].axvline(strict_thr, color="black", linestyle="--", label=f"Kalibre Eşik = {strict_thr:.3f}")
    axes[1].set_title(f"Oturum Karar Eşiği Optimizasyonu ({best_model_name}, 30s)")
    axes[1].set_xlabel("Oturum Hile Skoru Eşiği (Top-35% Pencere Ort.)")
    axes[1].set_ylabel("Metrik Değeri")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "05_feature_importance_and_threshold_curve.png")
    plt.close()

    # Save JSON Results & Turkish Markdown Summary
    results_payload = {
        "best_model_30s": best_model_name,
        "exp1a_window_benchmark": exp1a_records,
        "exp1b_ablation_input_vs_gamestate": ablation_records,
        "exp1c_feature_selection": fs_records,
        "exp1c_dropped_corr_gt_090": high_corr_drop,
        "exp1c_top25_features": feat_rank_df.head(25).to_dict(orient="records"),
        "exp1d_multiclass_window_report": mc_win_report,
        "exp1d_multiclass_session_report": mc_sess_report,
        "exp1d_per_cheat_breakdown": per_cheat_rows,
        "exp1e_bootstrap_95ci_session_strict": {
            "model": best_model_name,
            "threshold": strict_thr,
            "accuracy": ci_acc,
            "f1": ci_f1,
            "tpr": ci_tpr,
            "fpr": ci_fpr,
            "roc_auc": ci_auc,
        },
        "exp1e_pairwise_ttests_top3": pairwise_ttests,
    }
    with open(reports_dir / "phase3_module1_results.json", "w", encoding="utf-8") as fp:
        json.dump(results_payload, fp, indent=2, ensure_ascii=False)

    # Markdown report
    md = [
        "# Faz 3 — Modül 1: Denetimli Hile Modelleme (Cheat Modeling) Sonuç Raporu",
        "",
        "Tüm deneyler **oyuncu bazlı 5-Katlı StratifiedGroupKFold** (`playerGuid` sızıntısı = `0`) ile yürütülmüştür.",
        "",
        "## 1. Pencere Boyutu (10s / 30s / 60s) ve 7 Sınıflandırıcı Kıyaslaması",
        "| Pencere | Model | Win ROC-AUC | Win F1 | Sess ROC-AUC | Strict Sess TPR | Strict Sess FPR (FP) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in exp1a_records:
        md.append(
            f"| {r['window_sec']}s | {r['model']} | {r['win_roc_auc']:.4f} | {r['win_f1']:.4f} | "
            f"{r['sess_roc_auc']:.4f} | {r['sess_strict_tpr']*100:.2f}% | "
            f"{r['sess_strict_fpr']*100:.2f}% ({r['sess_strict_fp_count']}/154) |"
        )

    md += [
        "",
        "## 2. Weatherton (2025) Ablasyon: Input-Only (49) vs. Input+GameState (79)",
        "| Model | Input-Only Win AUC | Full Win AUC | ΔAUC (p-değeri) | Input-Only Sess TPR | Full Sess TPR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_records:
        md.append(
            f"| {r['model']} | {r['input_only_win_auc']:.4f} | {r['full_win_auc']:.4f} | "
            f"+{r['delta_win_auc']:.4f} (p={r['paired_ttest_auc']['p_value']:.4f}) | "
            f"{r['input_only_sess_strict_tpr']*100:.2f}% | {r['full_sess_strict_tpr']*100:.2f}% |"
        )

    md += [
        "",
        f"## 3. Hile Ailesi ve Zorluk (Blatant vs Stealth) Dağılımı ({best_model_name}, 30s)",
        "| Hile Ailesi | Zorluk | Win TPR @ 0.5 | Sess TPR @ Strict FPR | Sess ROC-AUC |",
        "|---|---|---:|---:|---:|",
    ]
    for r in per_cheat_rows:
        md.append(
            f"| {r['cheat_family']} | {r['severity']} | {r['win_tpr_05']*100:.1f}% | "
            f"{r['sess_tpr_strict']*100:.1f}% | {r['sess_roc_auc_vs_normal']:.4f} |"
        )

    md += [
        "",
        f"## 4. En İyi Model %95 Bootstrap Güven Aralıkları ({best_model_name}, 30s, Oturum Düzeyi)",
        f"- **ROC-AUC:** `{ci_auc[0]:.4f}` (95% GA: `[{ci_auc[1]:.4f}, {ci_auc[2]:.4f}]`)",
        f"- **F1-Skoru:** `%{ci_f1[0]*100:.2f}` (95% GA: `[%{ci_f1[1]*100:.2f}, %{ci_f1[2]*100:.2f}]`)",
        f"- **Yakalama Oranı (TPR):** `%{ci_tpr[0]*100:.2f}` (95% GA: `[%{ci_tpr[1]*100:.2f}, %{ci_tpr[2]*100:.2f}]`)",
        f"- **Yanlış Pozitif Oranı (FPR):** `%{ci_fpr[0]*100:.2f}` (95% GA: `[%{ci_fpr[1]*100:.2f}, %{ci_fpr[2]*100:.2f}]`)",
        f"- **6-Sınıflı Hile Ailesi Sınıflandırma (Oturum):** Accuracy = `%{mc_sess_report['accuracy']*100:.2f}`, Macro-F1 = `%{mc_sess_report['macro avg']['f1-score']*100:.2f}`",
    ]

    with open(reports_dir / "phase3_module1_report.md", "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    print("\n[DONE] Module 1 Cheat Modeling complete!")


if __name__ == "__main__":
    main()
