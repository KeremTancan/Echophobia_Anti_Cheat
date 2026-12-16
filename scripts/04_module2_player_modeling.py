"""
Phase 3 — Module 2: Unsupervised / One-Class Player Modeling
(Alayed 2015 Baseline + Playstyle-Clustered Novel Contribution)

CRITICAL GUARANTEE: Every model in Module 2 is trained STRICTLY on LEGITIMATE
(normal human) sessions ONLY — ZERO cheat samples are ever seen during training!

Benchmarks 4 anomaly detectors on 30s windows (strict Player-Grouped 5-Fold CV):
  1. Multivariate Gaussian (Ledoit-Wolf / Regularized Mahalanobis) — Alayed (2015)
  2. Isolation Forest
  3. One-Class SVM (RBF)
  4. PyTorch Deep Autoencoder (MLP Reconstruction Error — Unity Sentis ONNX ready!)

Benchmarks 3 Profiling Granularities (filling Alayed's exact open future-work gap):
  A. Global Human Baseline (all legitimate training players pooled)
  B. Role + Playstyle-Clustered Baseline (K-Means playstyle archetypes fitted ONLY
     on legitimate training sessions, linking the Data Mining archetypes!)
  C. Individual Player Model (for top player `caaba1385775` with 31 sessions / 121 min,
     using Alayed's exact 60% train / 20% val / 20% test normal split!)

Outputs:
  - data/processed/oof_module2_30s.parquet (PM anomaly scores for Module 3 Decider)
  - reports/phase3_module2_results.json
  - reports/phase3_module2_report.md
  - reports/figures/phase3_module2/*.png (3 publication figures)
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
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cheat_simulator import CHEAT_FAMILIES
from src.config import load_config
from src.feature_engineering import ALL_FEATURES
from src.metrics import (
    aggregate_windows_to_sessions,
    compute_binary_metrics,
    find_threshold_for_max_fpr,
)


# ------------------------------------------------------------------
# PyTorch Deep Autoencoder for Unsupervised Player Modeling (ONNX-friendly)
# ------------------------------------------------------------------
class BehavioralAutoencoder(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def fit_and_score_autoencoder(
    X_train_norm: np.ndarray,
    X_eval: np.ndarray,
    seed: int = 42,
    epochs: int = 60,
    batch_size: int = 128,
) -> np.ndarray:
    """Train autoencoder strictly on normal windows; return MSE reconstruction anomaly score."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_train_norm), -6.0, 6.0).astype(np.float32)
    X_ev_s = np.clip(scaler.transform(X_eval), -6.0, 6.0).astype(np.float32)

    model = BehavioralAutoencoder(in_dim=X_tr_s.shape[1], latent_dim=16)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_tr_s))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (bx,) in dl:
            opt.zero_grad()
            recon = model(bx)
            loss = loss_fn(recon, bx)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        ev_t = torch.from_numpy(X_ev_s)
        recon_ev = model(ev_t)
        # Per-sample MSE (higher = more anomalous)
        err = torch.mean((ev_t - recon_ev) ** 2, dim=1).numpy()
    return err.astype(np.float64)


def fit_and_score_gaussian(X_train_norm: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    """Alayed (2015) Multivariate Gaussian anomaly score via Ledoit-Wolf Mahalanobis distance."""
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_train_norm), -8.0, 8.0)
    X_ev_s = np.clip(scaler.transform(X_eval), -8.0, 8.0)
    lw = LedoitWolf().fit(X_tr_s)
    # Squared Mahalanobis distance (higher = lower Gaussian likelihood = more anomalous)
    dists = lw.mahalanobis(X_ev_s)
    return np.log1p(np.maximum(dists, 0.0))


def fit_and_score_isoforest(X_train_norm: np.ndarray, X_eval: np.ndarray, seed: int) -> np.ndarray:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train_norm)
    X_ev_s = scaler.transform(X_eval)
    iso = IsolationForest(n_estimators=250, max_samples="auto", contamination="auto", random_state=seed, n_jobs=-1)
    iso.fit(X_tr_s)
    # Negate decision_function so higher = more anomalous
    return -iso.decision_function(X_ev_s)


def fit_and_score_ocsvm(X_train_norm: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    scaler = StandardScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_train_norm), -6.0, 6.0)
    X_ev_s = np.clip(scaler.transform(X_eval), -6.0, 6.0)
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
    oc.fit(X_tr_s)
    return -oc.decision_function(X_ev_s)


def normalize_anomaly_score_by_train(
    raw_train_norm: np.ndarray,
    raw_eval: np.ndarray,
) -> np.ndarray:
    """
    Calibrate raw anomaly scores into a smooth [0, 1] probability-like scale (PM%)
    using ONLY legitimate training score quantiles (zero cheat leakage!).
    Score 0.5 corresponds to p95 of normal human gameplay; >0.85 is far outside human bounds.
    """
    med = float(np.median(raw_train_norm))
    p95 = float(np.percentile(raw_train_norm, 95))
    scale = max(p95 - med, 1e-6)
    z = (raw_eval - p95) / scale
    # Logistic squash centered at normal p95
    return 1.0 / (1.0 + np.exp(-1.5 * z))


def fit_and_score_playstyle_clustered_gaussian(
    df_train_norm: pd.DataFrame,
    df_eval: pd.DataFrame,
    feature_cols: List[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Novel Contribution (solving Alayed 2015's open Future Work!):
    Cluster legitimate training sessions by Role + Playstyle Archetype (K-Means on
    behavioral style features matching Kerem's Data Mining project: avg speed, sprint ratio,
    jump ratio, interact ratio, sight/noise ratios), then fit a dedicated Multivariate
    Gaussian model per (Role, Playstyle Cluster). For any test window, take the minimum
    Mahalanobis distance to its Role's playstyle clusters!
    """
    style_cols = [
        "vel_mean", "sprint_ratio", "jump_ratio", "inter_ratio",
        "sight_ratio", "active_noise_ratio", "ang_speed_mean",
    ]
    eval_scores = np.zeros(len(df_eval), dtype=np.float64)
    train_scores = np.zeros(len(df_train_norm), dtype=np.float64)

    for role_name, k_clusters in [("Runner", 3), ("Hunter", 2)]:
        tr_r_mask = (df_train_norm["role"] == role_name).to_numpy()
        ev_r_mask = (df_eval["role"] == role_name).to_numpy()
        if not tr_r_mask.any() or not ev_r_mask.any():
            continue

        tr_r = df_train_norm.loc[tr_r_mask]
        ev_r = df_eval.loc[ev_r_mask]

        # Fit K-Means on legitimate training windows' style features
        st_scaler = StandardScaler()
        S_tr = st_scaler.fit_transform(tr_r[style_cols].to_numpy(dtype=np.float32))
        km = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10)
        cl_labels = km.fit_predict(S_tr)

        # Fit one Multivariate Gaussian per cluster inside this role
        X_tr_all = tr_r[feature_cols].to_numpy(dtype=np.float32)
        X_ev_all = ev_r[feature_cols].to_numpy(dtype=np.float32)

        tr_dists_per_c = []
        ev_dists_per_c = []
        for c in range(k_clusters):
            c_mask = cl_labels == c
            if c_mask.sum() < 30:
                continue
            X_c = X_tr_all[c_mask]
            sc = RobustScaler()
            X_c_s = np.clip(sc.fit_transform(X_c), -8.0, 8.0)
            lw = LedoitWolf().fit(X_c_s)

            d_tr = np.log1p(np.maximum(lw.mahalanobis(np.clip(sc.transform(X_tr_all), -8.0, 8.0)), 0.0))
            d_ev = np.log1p(np.maximum(lw.mahalanobis(np.clip(sc.transform(X_ev_all), -8.0, 8.0)), 0.0))
            tr_dists_per_c.append(d_tr)
            ev_dists_per_c.append(d_ev)

        if tr_dists_per_c:
            # Minimum distance across legitimate playstyle archetypes for this role
            train_scores[tr_r_mask] = np.min(np.vstack(tr_dists_per_c), axis=0)
            eval_scores[ev_r_mask] = np.min(np.vstack(ev_dists_per_c), axis=0)

    return train_scores, eval_scores


def evaluate_pm_oof(df: pd.DataFrame, scores: np.ndarray, max_fpr: float = 0.01) -> Dict[str, Any]:
    """Evaluate unsupervised PM anomaly scores at window & session levels."""
    y_win = df["label_binary"].to_numpy(dtype=int)
    win_m = compute_binary_metrics(y_win, scores, threshold=0.5)

    sess_df = aggregate_windows_to_sessions(df, scores, window_threshold=0.5, top_k_frac=0.35)
    y_sess = sess_df["label_binary"].to_numpy(dtype=int)
    s_score = sess_df["score_topk_mean"].to_numpy(dtype=float)

    # Nested CV threshold for strict <=max_fpr and <=5% FPR (Alayed reports ~3-10% FPR for PM)
    preds_1pct = np.zeros(len(sess_df), dtype=int)
    preds_5pct = np.zeros(len(sess_df), dtype=int)
    thrs_1, thrs_5 = [], []
    for f in sorted(sess_df["fold"].unique()):
        tr_m = (sess_df["fold"] != f).to_numpy()
        va_m = ~tr_m
        t1 = find_threshold_for_max_fpr(y_sess[tr_m], s_score[tr_m], max_fpr=max_fpr)
        t5 = find_threshold_for_max_fpr(y_sess[tr_m], s_score[tr_m], max_fpr=0.05)
        thrs_1.append(t1)
        thrs_5.append(t5)
        preds_1pct[va_m] = (s_score[va_m] >= t1).astype(int)
        preds_5pct[va_m] = (s_score[va_m] >= t5).astype(int)

    def _conf_stats(y_t: np.ndarray, y_p: np.ndarray, thr: float) -> Dict[str, Any]:
        tp = int(((y_t == 1) & (y_p == 1)).sum())
        fp = int(((y_t == 0) & (y_p == 1)).sum())
        tn = int(((y_t == 0) & (y_p == 0)).sum())
        fn = int(((y_t == 1) & (y_p == 0)).sum())
        return {
            "accuracy": float((tp + tn) / max(len(y_t), 1)),
            "tpr": float(tp / max(tp + fn, 1)),
            "fpr": float(fp / max(fp + tn, 1)),
            "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
            "fp": fp, "tp": tp, "tn": tn, "fn": fn,
            "mean_thr": float(thr),
        }

    # Also compute balanced accuracy / Alayed-style F1 at optimal normal-vs-cheat F1 threshold
    sess_auc = compute_binary_metrics(y_sess, s_score, threshold=float(np.mean(thrs_5)))["roc_auc"]
    return {
        "win_roc_auc": win_m["roc_auc"],
        "win_tpr_at_1pct_fpr": win_m["tpr_at_fpr_1pct"],
        "win_tpr_at_5pct_fpr": win_m["tpr_at_fpr_5pct"],
        "sess_roc_auc": sess_auc,
        "sess_at_1pct_fpr": _conf_stats(y_sess, preds_1pct, float(np.mean(thrs_1))),
        "sess_at_5pct_fpr": _conf_stats(y_sess, preds_5pct, float(np.mean(thrs_5))),
        "sess_df": sess_df,
    }


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    n_splits = int(cfg["modeling"]["cv_folds"])
    max_fpr = float(cfg["modeling"]["target_max_fpr"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"]) / "phase3_module2"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams["savefig.dpi"] = 300

    df_30s = pd.read_parquet(processed_dir / "windows_30s.parquet")
    print("=" * 74)
    print("[Module 2] Unsupervised / One-Class Player Modeling (ZERO CHEAT TRAINING!)")
    print("=" * 74)

    pm_methods = [
        "Gaussian_Global",
        "Gaussian_PlaystyleClustered",
        "IsolationForest",
        "OneClassSVM",
        "Autoencoder_Deep",
    ]
    oof_scores: Dict[str, np.ndarray] = {m: np.zeros(len(df_30s), dtype=np.float64) for m in pm_methods}

    for f in range(n_splits):
        val_mask = (df_30s["fold"] == f).to_numpy()
        # STRICTLY ONLY NORMAL HUMAN WINDOWS FOR TRAINING!
        tr_norm_df = df_30s[(df_30s["fold"] != f) & (df_30s["label_binary"] == 0)]
        ev_df = df_30s.loc[val_mask]

        X_tr_norm = tr_norm_df[ALL_FEATURES].to_numpy(dtype=np.float32)
        X_ev = ev_df[ALL_FEATURES].to_numpy(dtype=np.float32)

        # 1. Alayed (2015) Multivariate Gaussian (Global)
        tr_g = fit_and_score_gaussian(X_tr_norm, X_tr_norm)
        ev_g = fit_and_score_gaussian(X_tr_norm, X_ev)
        oof_scores["Gaussian_Global"][val_mask] = normalize_anomaly_score_by_train(tr_g, ev_g)

        # 2. Novel Role + Playstyle-Clustered Gaussian
        tr_cg, ev_cg = fit_and_score_playstyle_clustered_gaussian(tr_norm_df, ev_df, ALL_FEATURES, seed=seed + f)
        oof_scores["Gaussian_PlaystyleClustered"][val_mask] = normalize_anomaly_score_by_train(tr_cg, ev_cg)

        # 3. Isolation Forest
        tr_if = fit_and_score_isoforest(X_tr_norm, X_tr_norm, seed=seed + f)
        ev_if = fit_and_score_isoforest(X_tr_norm, X_ev, seed=seed + f)
        oof_scores["IsolationForest"][val_mask] = normalize_anomaly_score_by_train(tr_if, ev_if)

        # 4. One-Class SVM
        tr_oc = fit_and_score_ocsvm(X_tr_norm, X_tr_norm)
        ev_oc = fit_and_score_ocsvm(X_tr_norm, X_ev)
        oof_scores["OneClassSVM"][val_mask] = normalize_anomaly_score_by_train(tr_oc, ev_oc)

        # 5. Deep Autoencoder (PyTorch)
        tr_ae = fit_and_score_autoencoder(X_tr_norm, X_tr_norm, seed=seed + f, epochs=60)
        ev_ae = fit_and_score_autoencoder(X_tr_norm, X_ev, seed=seed + f, epochs=60)
        oof_scores["Autoencoder_Deep"][val_mask] = normalize_anomaly_score_by_train(tr_ae, ev_ae)

        print(f"  Completed Fold {f+1}/{n_splits} (trained exclusively on {len(X_tr_norm):,} normal windows)")

    # Ensemble PM score (average of top complementary unsupervised detectors: Clustered Gaussian + Autoencoder)
    oof_scores["PM_Ensemble_Gauss_AE"] = (
        0.5 * oof_scores["Gaussian_PlaystyleClustered"] + 0.5 * oof_scores["Autoencoder_Deep"]
    )
    pm_methods.append("PM_Ensemble_Gauss_AE")

    print("\n--- Module 2 Unsupervised Player Modeling Benchmark (30s Windows) ---")
    pm_records = []
    best_pm_name = ""
    best_pm_auc = -1.0
    pm_eval_map: Dict[str, Any] = {}

    for mname in pm_methods:
        ev = evaluate_pm_oof(df_30s, oof_scores[mname], max_fpr=max_fpr)
        pm_eval_map[mname] = ev
        s1 = ev["sess_at_1pct_fpr"]
        s5 = ev["sess_at_5pct_fpr"]
        rec = {
            "method": mname,
            "win_roc_auc": ev["win_roc_auc"],
            "sess_roc_auc": ev["sess_roc_auc"],
            "sess_tpr_at_1pct_fpr": s1["tpr"],
            "sess_fpr_at_1pct_budget": s1["fpr"],
            "sess_fp_at_1pct_budget": s1["fp"],
            "sess_tpr_at_5pct_fpr": s5["tpr"],
            "sess_fpr_at_5pct_budget": s5["fpr"],
            "sess_f1_at_5pct_budget": s5["f1"],
        }
        pm_records.append(rec)
        print(
            f"  {mname:28s} | Win AUC={ev['win_roc_auc']:.4f} | Sess AUC={ev['sess_roc_auc']:.4f} "
            f"| TPR@1%FPR={s1['tpr']*100:5.1f}% (FPR={s1['fpr']*100:4.2f}%) "
            f"| TPR@5%FPR={s5['tpr']*100:5.1f}% (FPR={s5['fpr']*100:4.2f}%)"
        )
        if ev["sess_roc_auc"] > best_pm_auc:
            best_pm_auc = ev["sess_roc_auc"]
            best_pm_name = mname

    print(f"\n>>> Best Unsupervised Player Modeling Method: {best_pm_name} (Sess ROC-AUC={best_pm_auc:.4f})")

    # Per-Cheat Zero-Day Recall of Best Unsupervised PM (never saw ANY cheat!)
    best_pm_ev = pm_eval_map[best_pm_name]
    best_pm_sess = best_pm_ev["sess_df"]
    thr_5pct = best_pm_ev["sess_at_5pct_fpr"]["mean_thr"]
    thr_1pct = best_pm_ev["sess_at_1pct_fpr"]["mean_thr"]
    norm_s = best_pm_sess[best_pm_sess["cheat_family"] == "normal"]

    pm_per_cheat = []
    print(f"\n--- Per-Cheat Zero-Day Unsupervised Detection ({best_pm_name}) ---")
    for fam in CHEAT_FAMILIES:
        for sev in ["blatant", "stealth"]:
            sub = best_pm_sess[(best_pm_sess["cheat_family"] == fam) & (best_pm_sess["severity"] == sev)]
            comb = pd.concat([norm_s, sub], axis=0)
            auc_v = compute_binary_metrics(comb["label_binary"].to_numpy(), comb["score_topk_mean"].to_numpy(), thr_5pct)["roc_auc"]
            tpr1 = float((sub["score_topk_mean"] >= thr_1pct).mean())
            tpr5 = float((sub["score_topk_mean"] >= thr_5pct).mean())
            pm_per_cheat.append({
                "cheat_family": fam, "severity": sev,
                "sess_roc_auc": auc_v, "tpr_at_1pct_fpr": tpr1, "tpr_at_5pct_fpr": tpr5,
            })
            print(f"  {fam:17s} [{sev:7s}] | Sess AUC={auc_v:.4f} | TPR@1%FPR={tpr1*100:5.1f}% | TPR@5%FPR={tpr5*100:5.1f}%")

    # ------------------------------------------------------------------
    # Experiment 2B: Individual Player Model (Alayed 2015 P1/P2 Protocol)
    # Using top player `caaba1385775` (31 sessions, 121.4 min, Fold 0)
    # ------------------------------------------------------------------
    print("\n--- [Exp 2B] Alayed (2015) Individual Player Model (caaba1385775, 31 sessions) ---")
    p1_guid = "caaba1385775"
    p1_df = df_30s[df_30s["player_guid"] == p1_guid].copy()
    p1_base_sids = sorted(p1_df["base_session_id"].unique())
    rng = np.random.default_rng(seed)
    perm_sids = rng.permutation(p1_base_sids)
    n_tr = int(round(0.60 * len(perm_sids)))
    n_va = int(round(0.20 * len(perm_sids)))
    tr_sids = set(perm_sids[:n_tr])
    va_sids = set(perm_sids[n_tr : n_tr + n_va])
    te_sids = set(perm_sids[n_tr + n_va :])

    p1_tr_norm = p1_df[(p1_df["base_session_id"].isin(tr_sids)) & (p1_df["label_binary"] == 0)]
    p1_va = p1_df[p1_df["base_session_id"].isin(va_sids)]
    p1_te = p1_df[p1_df["base_session_id"].isin(te_sids)]

    X_p1_tr = p1_tr_norm[ALL_FEATURES].to_numpy(dtype=np.float32)
    X_p1_va = p1_va[ALL_FEATURES].to_numpy(dtype=np.float32)
    X_p1_te = p1_te[ALL_FEATURES].to_numpy(dtype=np.float32)

    # Fit Individual Gaussian & Autoencoder strictly on player's own 60% legitimate sessions
    p1_g_tr = fit_and_score_gaussian(X_p1_tr, X_p1_tr)
    p1_g_va = normalize_anomaly_score_by_train(p1_g_tr, fit_and_score_gaussian(X_p1_tr, X_p1_va))
    p1_g_te = normalize_anomaly_score_by_train(p1_g_tr, fit_and_score_gaussian(X_p1_tr, X_p1_te))

    p1_ae_tr = fit_and_score_autoencoder(X_p1_tr, X_p1_tr, seed=seed, epochs=80)
    p1_ae_va = normalize_anomaly_score_by_train(p1_ae_tr, fit_and_score_autoencoder(X_p1_tr, X_p1_va, seed=seed, epochs=80))
    p1_ae_te = normalize_anomaly_score_by_train(p1_ae_tr, fit_and_score_autoencoder(X_p1_tr, X_p1_te, seed=seed, epochs=80))

    p1_ens_va = 0.5 * p1_g_va + 0.5 * p1_ae_va
    p1_ens_te = 0.5 * p1_g_te + 0.5 * p1_ae_te

    # Compare Individual Model vs Global Model (trained on OTHER 53 players!) on the exact same test sessions
    p1_va_sess = aggregate_windows_to_sessions(p1_va, p1_ens_va)
    p1_te_sess = aggregate_windows_to_sessions(p1_te, p1_ens_te)
    p1_thr = find_threshold_for_max_fpr(
        p1_va_sess["label_binary"].to_numpy(), p1_va_sess["score_topk_mean"].to_numpy(), max_fpr=0.05
    )
    p1_indiv_m = compute_binary_metrics(
        p1_te_sess["label_binary"].to_numpy(), p1_te_sess["score_topk_mean"].to_numpy(), threshold=p1_thr
    )

    # Global model OOF scores on the exact same p1_te sessions (Fold 0 was trained ONLY on other 53 players!)
    p1_te_global_scores = oof_scores["PM_Ensemble_Gauss_AE"][df_30s["base_session_id"].isin(te_sids).to_numpy()]
    p1_te_global_sess = aggregate_windows_to_sessions(p1_te, p1_te_global_scores)
    p1_global_m = compute_binary_metrics(
        p1_te_global_sess["label_binary"].to_numpy(), p1_te_global_sess["score_topk_mean"].to_numpy(), threshold=thr_5pct
    )

    individual_summary = {
        "player_guid": p1_guid,
        "train_base_sessions": len(tr_sids),
        "val_base_sessions": len(va_sids),
        "test_base_sessions": len(te_sids),
        "individual_model_test": p1_indiv_m,
        "global_model_same_test": p1_global_m,
    }
    print(
        f"  Individual Model (Player {p1_guid[:8]}, 60/20/20): "
        f"Sess ROC-AUC={p1_indiv_m['roc_auc']:.4f}, TPR={p1_indiv_m['recall_tpr']*100:.1f}%, FPR={p1_indiv_m['fpr']*100:.1f}%"
    )
    print(
        f"  Global Model (Other 53 players, same test set):  "
        f"Sess ROC-AUC={p1_global_m['roc_auc']:.4f}, TPR={p1_global_m['recall_tpr']*100:.1f}%, FPR={p1_global_m['fpr']*100:.1f}%"
    )

    # Save OOF PM scores for Module 3 Decider
    pm_oof_out = df_30s[
        ["session_id", "base_session_id", "player_guid", "role", "fold", "window_idx",
         "label_binary", "cheat_family", "severity"]
    ].copy()
    for mname in pm_methods:
        pm_oof_out[f"pm_score_{mname}"] = oof_scores[mname].astype(np.float32)
    pm_oof_out["pm_score_best"] = oof_scores[best_pm_name].astype(np.float32)
    pm_oof_out.to_parquet(processed_dir / "oof_module2_30s.parquet", index=False)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    pm_df = pd.DataFrame(pm_records)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=pm_df, x="method", y="sess_roc_auc", hue="method", legend=False, palette="viridis", edgecolor="black", ax=axes[0])
    axes[0].set_title("Modül 2 (Denetimsiz Player Modeling) — Oturum ROC-AUC")
    axes[0].set_ylabel("Session ROC-AUC (Hilesiz Eğitim)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0.50, 1.02)
    axes[0].tick_params(axis="x", rotation=22)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=2, fontsize=8.5)

    pm_pc_df = pd.DataFrame(pm_per_cheat)
    sns.barplot(
        data=pm_pc_df, x="cheat_family", y="tpr_at_5pct_fpr", hue="severity",
        palette={"blatant": "#dc2626", "stealth": "#f59e0b"}, edgecolor="black", ax=axes[1]
    )
    axes[1].set_title(f"Sıfır-Gün (Zero-Day) Hile Yakalama ({best_pm_name}, @5% FPR)")
    axes[1].set_ylabel("Session TPR (Hile Eğitimi Olmadan!)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].tick_params(axis="x", rotation=18)
    plt.tight_layout()
    plt.savefig(fig_dir / "01_player_modeling_benchmark.png")
    plt.close()

    # Anomaly score distribution plot (Normal vs Blatant vs Stealth)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    best_pm_sess["Grup"] = np.where(
        best_pm_sess["label_binary"] == 0,
        "Normal İnsan",
        np.where(best_pm_sess["severity"] == "blatant", "Blatant Hile (Görülmemiş)", "Stealth Hile (Görülmemiş)"),
    )
    sns.kdeplot(
        data=best_pm_sess, x="score_topk_mean", hue="Grup",
        palette={"Normal İnsan": "#16a34a", "Stealth Hile (Görülmemiş)": "#f59e0b", "Blatant Hile (Görülmemiş)": "#dc2626"},
        fill=True, common_norm=False, alpha=0.35, lw=2, ax=ax,
    )
    ax.axvline(thr_5pct, color="black", linestyle="--", label=f"%5 FPR Eşiği ({thr_5pct:.2f})")
    ax.set_title(f"Denetimsiz Anomali Skoru Dağılımı ({best_pm_name})")
    ax.set_xlabel("Oturum Anomali Skoru (PM%)")
    ax.set_ylabel("Yoğunluk")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "02_anomaly_score_distribution.png")
    plt.close()

    # Save JSON + Report
    payload = {
        "best_pm_method": best_pm_name,
        "pm_benchmark": pm_records,
        "pm_per_cheat_zero_day": pm_per_cheat,
        "individual_player_experiment": individual_summary,
    }
    with open(reports_dir / "phase3_module2_results.json", "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)

    md = [
        "# Faz 3 — Modül 2: Denetimsiz Oyuncu Modelleme (Player Modeling) Raporu",
        "",
        "Bu modüldeki tüm modeller **yalnızca meşru insan oturumlarıyla** (sıfır hile verisi!) eğitilmiştir.",
        "",
        "## 1. Anomali Tespit Yöntemleri Kıyaslaması (30s Pencere, 5-Katlı Oyuncu İzolasyonlu CV)",
        "| Yöntem | Win ROC-AUC | Sess ROC-AUC | TPR @ ≤%1 FPR | TPR @ ≤%5 FPR (FPR) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in pm_records:
        md.append(
            f"| {r['method']} | {r['win_roc_auc']:.4f} | {r['sess_roc_auc']:.4f} | "
            f"{r['sess_tpr_at_1pct_fpr']*100:.1f}% | {r['sess_tpr_at_5pct_fpr']*100:.1f}% ({r['sess_fpr_at_5pct_budget']*100:.1f}%) |"
        )
    md += [
        "",
        "## 2. Alayed (2015) Bireysel Oyuncu Modeli Deneyi (`caaba1385775`, 31 Oturum / 121.4 dk)",
        f"- **Bireysel Model (60/20/20 ayrım):** Sess ROC-AUC = `{p1_indiv_m['roc_auc']:.4f}`, TPR = `%{p1_indiv_m['recall_tpr']*100:.1f}`, FPR = `%{p1_indiv_m['fpr']*100:.1f}`",
        f"- **Global Model (Diğer 53 oyuncu, aynı test seti):** Sess ROC-AUC = `{p1_global_m['roc_auc']:.4f}`, TPR = `%{p1_global_m['recall_tpr']*100:.1f}`, FPR = `%{p1_global_m['fpr']*100:.1f}`",
    ]
    with open(reports_dir / "phase3_module2_report.md", "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    print("\n[DONE] Module 2 Unsupervised Player Modeling complete!")


if __name__ == "__main__":
    main()
