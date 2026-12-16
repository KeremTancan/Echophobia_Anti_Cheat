"""
Phase 2 — Cheat Simulation, Leakage-Free Group Splits & Multi-Window Dataset Builder.

Builds 10s, 30s, and 60s behavioral feature datasets from all 154 real human sessions
plus physics-faithful cheated copies (5 cheat families x 2 severities = 10 cheat
profiles), with STRICT player-grouped StratifiedGroupKFold (5 folds, zero player
overlap across train/test!) and balanced sampling metadata.

Outputs:
  - data/processed/session_splits.parquet          (154 base sessions + player-grouped fold IDs)
  - data/processed/windows_10s.parquet
  - data/processed/windows_30s.parquet
  - data/processed/windows_60s.parquet
  - reports/phase2_dataset_summary.json
  - reports/figures/phase2_datasets/01_feature_separability_pca.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cheat_simulator import CHEAT_FAMILIES, SEVERITIES, simulate_cheat_session
from src.config import load_config
from src.data_loader import load_all_telemetry
from src.feature_engineering import (
    ALL_FEATURES,
    GAMESTATE_FEATURES,
    INPUT_ONLY_FEATURES,
    extract_session_windows,
)


def assign_player_grouped_folds(sessions_df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """
    Assign leak-free 5-fold CV IDs grouped strictly by `player_guid` and stratified
    by `role_id` (Weatherton 2025 anti-leakage protocol).
    """
    df = sessions_df.copy().reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["role_id"], groups=df["player_guid"])):
        df.loc[val_idx, "fold"] = fold_idx

    assert (df["fold"] >= 0).all(), "Unassigned fold detected"
    # Verify ZERO player overlap between folds
    for f in range(n_splits):
        p_f = set(df.loc[df["fold"] == f, "player_guid"])
        p_other = set(df.loc[df["fold"] != f, "player_guid"])
        assert len(p_f.intersection(p_other)) == 0, f"Player leakage in fold {f}!"
    return df


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"]) / "phase2_datasets"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    window_sizes = list(cfg["modeling"]["window_sizes_sec"])
    stride_ratio = float(cfg["modeling"]["window_stride_ratio"])
    sampling_hz = float(cfg["telemetry"]["sampling_hz"])
    n_splits = int(cfg["modeling"]["cv_folds"])

    print("[1/4] Loading cached 154 real telemetry sessions...")
    sessions_df, ticks_df = load_all_telemetry(cfg=cfg, use_cache=True, force_rebuild=False)
    sessions_df = assign_player_grouped_folds(sessions_df, n_splits=n_splits)
    fold_map = dict(zip(sessions_df["session_id"], sessions_df["fold"]))
    sessions_df.to_parquet(processed_dir / "session_splits.parquet", index=False)

    print("    Player-grouped 5-Fold CV distribution (ZERO player leakage):")
    for f in range(n_splits):
        sub = sessions_df[sessions_df["fold"] == f]
        print(
            f"      Fold {f}: {len(sub):2d} sessions | "
            f"{sub['player_guid'].nunique():2d} unique players | "
            f"Runner={int((sub['role_id']==0).sum()):2d}, Hunter={int((sub['role_id']==1).sum()):2d}"
        )

    # Group ticks by session once
    grouped_ticks = {
        str(sid): grp.sort_values("tick_idx").reset_index(drop=True)
        for sid, grp in ticks_df.groupby("session_id", observed=True)
    }

    print(f"[2/4] Simulating 5 cheat families x 2 severities & extracting {window_sizes}s windows...")
    # Strategy: For every base session (154), keep its clean copy (label=0), AND generate
    # 1 blatant + 1 stealth cheated session for each of the 5 families (10 cheated copies/session).
    # Because fold is tied strictly to base_session_id -> player_guid, a session AND all its
    # cheated variants ALWAYS reside in the EXACT same fold (zero data leakage!).
    # Downstream training scripts can also sample 1:1 balanced normal:cheat per fold cleanly.
    window_buckets: Dict[int, List[pd.DataFrame]] = {w: [] for w in window_sizes}

    session_ids = list(sessions_df["session_id"])
    for s_idx, sid in enumerate(session_ids):
        clean_df = grouped_ticks[sid].copy()
        clean_df["base_session_id"] = sid
        clean_df["label_binary"] = np.int8(0)
        clean_df["cheat_family"] = "normal"
        clean_df["severity"] = "none"

        fold_id = int(fold_map[sid])

        # Extract clean windows
        for w in window_sizes:
            wdf = extract_session_windows(clean_df, window_sec=w, stride_ratio=stride_ratio, sampling_hz=sampling_hz)
            if len(wdf) > 0:
                wdf["fold"] = np.int8(fold_id)
                window_buckets[w].append(wdf)

        # Generate cheated copies (5 families x 2 severities)
        for f_idx, family in enumerate(CHEAT_FAMILIES):
            for sv_idx, sev in enumerate(SEVERITIES):
                sim_seed = seed * 100000 + s_idx * 100 + f_idx * 10 + sv_idx
                cheat_df = simulate_cheat_session(
                    session_ticks=clean_df,
                    cheat_family=family,
                    severity=sev,
                    cfg=cfg,
                    seed=sim_seed,
                )
                for w in window_sizes:
                    wdf = extract_session_windows(cheat_df, window_sec=w, stride_ratio=stride_ratio, sampling_hz=sampling_hz)
                    if len(wdf) > 0:
                        wdf["fold"] = np.int8(fold_id)
                        window_buckets[w].append(wdf)

        if (s_idx + 1) % 30 == 0 or (s_idx + 1) == len(session_ids):
            print(f"    Processed {s_idx + 1}/{len(session_ids)} base sessions...")

    print("[3/4] Saving window Parquet datasets and computing dataset statistics...")
    summary: Dict[str, Any] = {
        "n_base_sessions": len(sessions_df),
        "n_unique_players": int(sessions_df["player_guid"].nunique()),
        "cv_folds": n_splits,
        "feature_counts": {
            "total": len(ALL_FEATURES),
            "input_only": len(INPUT_ONLY_FEATURES),
            "gamestate": len(GAMESTATE_FEATURES),
        },
        "input_only_features": INPUT_ONLY_FEATURES,
        "gamestate_features": GAMESTATE_FEATURES,
        "windows": {},
    }

    df_30s_for_plot = None
    for w in window_sizes:
        full_w = pd.concat(window_buckets[w], ignore_index=True)
        out_path = processed_dir / f"windows_{w}s.parquet"
        full_w.to_parquet(out_path, index=False)

        n_norm = int((full_w["label_binary"] == 0).sum())
        n_cheat = int((full_w["label_binary"] == 1).sum())
        fam_counts = full_w["cheat_family"].value_counts().to_dict()
        sev_counts = full_w["severity"].value_counts().to_dict()

        summary["windows"][f"{w}s"] = {
            "parquet_path": str(out_path),
            "total_windows": int(len(full_w)),
            "normal_windows": n_norm,
            "cheat_windows": n_cheat,
            "unique_sessions": int(full_w["session_id"].nunique()),
            "unique_base_sessions": int(full_w["base_session_id"].nunique()),
            "cheat_family_counts": fam_counts,
            "severity_counts": sev_counts,
        }
        print(
            f"    windows_{w}s.parquet: {len(full_w):,} windows "
            f"(Normal={n_norm:,}, Cheat={n_cheat:,}, BaseSessions={full_w['base_session_id'].nunique()})"
        )
        if w == 30:
            df_30s_for_plot = full_w

    with open(reports_dir / "phase2_dataset_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # [4/4] Quick Visual Sanity Check: PCA Separability (Normal vs 5 Cheat Families)
    # ------------------------------------------------------------------
    print("[4/4] Generating Phase 2 feature separability visualization (30s windows)...")
    if df_30s_for_plot is not None:
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        for ax, sev_filter, title in [
            (axes[0], "blatant", "PCA Öznitelik Ayrışması — Blatant (Açık) Hileler vs Normal (30s)"),
            (axes[1], "stealth", "PCA Öznitelik Ayrışması — Stealth (Gizli) Hileler vs Normal (30s)"),
        ]:
            sub = df_30s_for_plot[
                (df_30s_for_plot["cheat_family"] == "normal")
                | (df_30s_for_plot["severity"] == sev_filter)
            ].copy()
            # Stratified sample for clean plotting (max 400 per class)
            sampled = (
                sub.groupby("cheat_family", group_keys=False)
                .apply(lambda g: g.sample(min(400, len(g)), random_state=seed), include_groups=False)
            )
            # Re-attach cheat_family via index
            sampled["cheat_family"] = sub.loc[sampled.index, "cheat_family"].values

            X = StandardScaler().fit_transform(sampled[ALL_FEATURES].to_numpy(dtype=np.float32))
            X_2d = PCA(n_components=2, random_state=seed).fit_transform(X)
            plot_df = pd.DataFrame(
                {"PC1": X_2d[:, 0], "PC2": X_2d[:, 1], "Sınıf": sampled["cheat_family"].values}
            )
            palette = {
                "normal": "#1e293b",
                "speedhack": "#ef4444",
                "aimbot": "#f97316",
                "wallhack": "#8b5cf6",
                "resource_exploit": "#10b981",
                "macro_bot": "#0284c7",
            }
            sns.scatterplot(
                data=plot_df, x="PC1", y="PC2", hue="Sınıf",
                palette=palette, alpha=0.55, s=22, edgecolor="none", ax=ax
            )
            ax.set_title(title)
            ax.set_xlim(np.percentile(X_2d[:, 0], 1), np.percentile(X_2d[:, 0], 99))
            ax.set_ylim(np.percentile(X_2d[:, 1], 1), np.percentile(X_2d[:, 1], 99))

        plt.tight_layout()
        plt.savefig(fig_dir / "01_feature_separability_pca.png", dpi=300)
        plt.close()

    print("\n[DONE] Phase 2 datasets built cleanly with zero player leakage!")


if __name__ == "__main__":
    main()
