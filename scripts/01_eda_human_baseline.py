"""
Phase 1 — Anti-Cheat Human Baseline EDA (Echophobia 154 Real Sessions)

Audits all 154 legitimate telemetry sessions (381,275 ticks, 54 players) from an
anti-cheat physics, biomechanics, echolocation, resource-invariant, and input-timing
perspective. Outputs structured JSON statistics, a Turkish thesis-ready Markdown
report, and 6 publication-quality figures.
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

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.data_loader import load_all_telemetry


def quantiles_dict(series: pd.Series) -> Dict[str, float]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return {}
    return {
        "count": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p50": float(s.quantile(0.50)),
        "p90": float(s.quantile(0.90)),
        "p95": float(s.quantile(0.95)),
        "p99": float(s.quantile(0.99)),
        "p999": float(s.quantile(0.999)),
        "max": float(s.max()),
    }


def compute_bool_run_lengths(ticks_df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Compute consecutive True hold-duration (in ticks @ 10Hz) across all sessions."""
    runs: List[int] = []
    toggle_rates: List[float] = []

    for _, grp in ticks_df.groupby("session_id", observed=True):
        arr = grp[col].to_numpy(dtype=bool)
        if len(arr) < 10:
            continue
        toggles = int(np.sum(arr[1:] != arr[:-1]))
        dur_min = max(len(arr) / 600.0, 1e-3)
        toggle_rates.append(toggles / dur_min)

        # Run-length encoding of True segments
        padded = np.concatenate(([False], arr, [False]))
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        lengths = ends - starts
        if len(lengths) > 0:
            runs.extend(lengths.tolist())

    runs_s = pd.Series(runs, dtype=np.float64)
    toggles_s = pd.Series(toggle_rates, dtype=np.float64)
    return {
        "n_true_runs": int(len(runs)),
        "hold_ticks": quantiles_dict(runs_s),
        "toggles_per_min": quantiles_dict(toggles_s),
    }


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def main() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"]) / "phase1_eda"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    setup_plot_style()

    print("[1/6] Loading and enriching all 154 raw telemetry sessions...")
    sessions_df, ticks_df = load_all_telemetry(cfg=cfg, use_cache=True, force_rebuild=False)

    n_sessions = len(sessions_df)
    n_ticks = len(ticks_df)
    total_hours = float(sessions_df["total_duration"].sum() / 3600.0)
    n_players = int(sessions_df["player_guid"].nunique())
    role_counts = sessions_df["role"].value_counts().to_dict()

    print(f"    Loaded {n_sessions} sessions | {n_ticks:,} ticks | {total_hours:.2f} hours | {n_players} unique players")
    print(f"    Roles: {role_counts}")

    summary: Dict[str, Any] = {
        "overview": {
            "n_sessions": n_sessions,
            "n_ticks": n_ticks,
            "total_duration_sec": float(sessions_df["total_duration"].sum()),
            "total_hours": total_hours,
            "n_unique_players": n_players,
            "role_counts": role_counts,
            "versions": sessions_df["game_version"].value_counts().to_dict(),
            "match_results": sessions_df["match_result"].value_counts().to_dict(),
            "session_duration_sec": quantiles_dict(sessions_df["total_duration"]),
            "session_ticks": quantiles_dict(sessions_df["n_ticks"]),
        }
    }

    # ------------------------------------------------------------------
    # 2. Data Quality, Timing Gaps & High-Velocity / Teleport Outlier Audit
    # ------------------------------------------------------------------
    print("[2/6] Auditing dt gaps and velocity/teleport outliers...")
    non_first = ticks_df[ticks_df["tick_idx"] > 0]
    dt_gaps = non_first[non_first["dt"] > 0.5]
    dt_short = non_first[non_first["dt"] < 0.02]

    high_vel = ticks_df[ticks_df["vel"] > 12.0]
    extreme_pos_jump = ticks_df[(ticks_df["valid_dt"]) & (ticks_df["dpos_xz"] > 2.5)]

    outlier_audit = {
        "valid_dt_pct": float(non_first["valid_dt"].mean() * 100.0),
        "dt_gt_0_5s_count": int(len(dt_gaps)),
        "dt_lt_0_02s_count": int(len(dt_short)),
        "dt_max_sec": float(non_first["dt"].max()),
        "vel_gt_12_total_ticks": int(len(high_vel)),
        "vel_gt_12_by_role": high_vel["role"].map({0: "Runner", 1: "Hunter"}).value_counts().to_dict(),
        "vel_gt_12_pouncing_pct": float(high_vel["isPouncing"].mean() * 100.0) if len(high_vel) else 0.0,
        "vel_gt_12_airborne_pct": float((~high_vel["ground"]).mean() * 100.0) if len(high_vel) else 0.0,
        "vel_gt_12_hpState_counts": high_vel["hpState"].value_counts().to_dict(),
        "dpos_xz_gt_2_5m_valid_dt_count": int(len(extreme_pos_jump)),
        "dpos_xz_gt_2_5m_by_role": extreme_pos_jump["role"].map({0: "Runner", 1: "Hunter"}).value_counts().to_dict(),
        "dpos_xz_gt_2_5m_pouncing_pct": float(extreme_pos_jump["isPouncing"].mean() * 100.0) if len(extreme_pos_jump) else 0.0,
        "top_10_vel_ticks": [
            {
                "session_id": str(r["session_id"]),
                "tick_idx": int(r["tick_idx"]),
                "t": float(r["t"]),
                "role": "Hunter" if int(r["role"]) == 1 else "Runner",
                "vel": float(r["vel"]),
                "pos_speed_xz": float(r["pos_speed_xz"]),
                "velY": float(r["velY"]),
                "ground": bool(r["ground"]),
                "isPouncing": bool(r["isPouncing"]),
                "hpState": int(r["hpState"]),
                "stun": bool(r["stun"]),
            }
            for _, r in ticks_df.nlargest(10, "vel").iterrows()
        ],
    }
    summary["outlier_audit"] = outlier_audit

    # ------------------------------------------------------------------
    # 3. Locomotion Physics Bounds by Role & State
    # ------------------------------------------------------------------
    print("[3/6] Computing human locomotion & camera biomechanics bounds...")
    valid_ticks = ticks_df[ticks_df["valid_dt"]].copy()

    runner_healthy = valid_ticks[(valid_ticks["role"] == 0) & (valid_ticks["hpState"] == 0)]
    runner_downed = valid_ticks[(valid_ticks["role"] == 0) & (valid_ticks["hpState"] == 1)]
    runner_echo = valid_ticks[(valid_ticks["role"] == 0) & (valid_ticks["hpState"] == 2)]
    hunter_normal = valid_ticks[(valid_ticks["role"] == 1) & (~valid_ticks["isPouncing"]) & (~valid_ticks["stun"])]
    hunter_pounce = valid_ticks[(valid_ticks["role"] == 1) & (valid_ticks["isPouncing"])]
    hunter_stun = valid_ticks[(valid_ticks["role"] == 1) & (valid_ticks["stun"])]

    locomotion_bounds = {
        "runner_healthy_vel": quantiles_dict(runner_healthy["vel"]),
        "runner_healthy_sprint_vel": quantiles_dict(runner_healthy[runner_healthy["sprint"]]["vel"]),
        "runner_healthy_walk_vel": quantiles_dict(runner_healthy[~runner_healthy["sprint"]]["vel"]),
        "runner_healthy_pos_speed_xz": quantiles_dict(runner_healthy["pos_speed_xz"]),
        "runner_healthy_vel_discrepancy": quantiles_dict(runner_healthy["vel_discrepancy"]),
        "runner_downed_vel": quantiles_dict(runner_downed["vel"]),
        "runner_echo_vel": quantiles_dict(runner_echo["vel"]),
        "hunter_normal_vel": quantiles_dict(hunter_normal["vel"]),
        "hunter_normal_pos_speed_xz": quantiles_dict(hunter_normal["pos_speed_xz"]),
        "hunter_normal_vel_discrepancy": quantiles_dict(hunter_normal["vel_discrepancy"]),
        "hunter_pounce_vel": quantiles_dict(hunter_pounce["vel"]),
        "hunter_stun_vel": quantiles_dict(hunter_stun["vel"]),
        "velY_all": quantiles_dict(valid_ticks["velY"]),
        "groundDist_airborne": quantiles_dict(valid_ticks[~valid_ticks["ground"]]["groundDist"]),
    }
    summary["locomotion_bounds"] = locomotion_bounds

    # Camera / Aim biomechanics
    camera_bounds = {
        "all_ang_speed_deg_s": quantiles_dict(valid_ticks["ang_speed"]),
        "runner_ang_speed_deg_s": quantiles_dict(runner_healthy["ang_speed"]),
        "hunter_ang_speed_deg_s": quantiles_dict(hunter_normal["ang_speed"]),
        "all_yaw_rate_deg_s": quantiles_dict(valid_ticks["yaw_rate"]),
        "all_pitch_rate_deg_s": quantiles_dict(valid_ticks["pitch_rate"]),
        "all_ang_accel_deg_s2": quantiles_dict(valid_ticks["ang_accel"]),
        "all_ang_jerk_deg_s3": quantiles_dict(valid_ticks["ang_jerk"]),
        "crosshair_on_enemy_pct_runner": float(runner_healthy["crosshair_on_enemy"].mean() * 100.0),
        "crosshair_on_enemy_pct_hunter": float(hunter_normal["crosshair_on_enemy"].mean() * 100.0),
        "tgtType_distribution": ticks_df["tgtType"].value_counts().to_dict(),
    }
    summary["camera_bounds"] = camera_bounds

    # ------------------------------------------------------------------
    # 4. Echolocation & Sensory-Blind Baseline (Wallhack / ESP Signature)
    # ------------------------------------------------------------------
    print("[4/6] Analyzing echolocation, sight, and sensory-blind enemy tracking...")
    with_enemy = valid_ticks[valid_ticks["has_enemy"] & (valid_ticks["hpState"] == 0)].copy()
    regime = np.where(
        with_enemy["hasSight"],
        "Visual Sight",
        np.where(
            with_enemy["has_active_noise"],
            np.where(with_enemy["noiseIsFake"], "Fake Noise Only", "Real Noise Only"),
            "Sensory Blind",
        ),
    )
    with_enemy["sensory_regime"] = regime

    sensory_stats: Dict[str, Any] = {}
    for role_id, role_name in [(0, "Runner"), (1, "Hunter")]:
        sub_r = with_enemy[with_enemy["role"] == role_id]
        role_dict: Dict[str, Any] = {}
        for reg_name in ["Visual Sight", "Real Noise Only", "Fake Noise Only", "Sensory Blind"]:
            sub = sub_r[sub_r["sensory_regime"] == reg_name]
            if len(sub) == 0:
                continue
            role_dict[reg_name] = {
                "ticks": int(len(sub)),
                "pct_of_enemy_ticks": float(len(sub) / max(len(sub_r), 1) * 100.0),
                "abs_enemy_ang_mean": float(sub["abs_enemy_ang"].mean()),
                "abs_enemy_ang_p50": float(sub["abs_enemy_ang"].median()),
                "aim_within_15deg_pct": float((sub["abs_enemy_ang"] <= 15.0).mean() * 100.0),
                "aim_within_30deg_pct": float((sub["abs_enemy_ang"] <= 30.0).mean() * 100.0),
                "enemy_closing_speed_mean": float(sub["enemy_closing_speed"].mean()),
                "enemy_dist_mean": float(sub["enemy_dist"].mean()),
            }
        sensory_stats[role_name] = role_dict
    summary["sensory_wallhack_baseline"] = sensory_stats

    # ------------------------------------------------------------------
    # 5. Resource / Cooldown Invariants & Input Timing Runs (#Field)
    # ------------------------------------------------------------------
    print("[5/6] Auditing resource invariants and input run-lengths (#Field)...")
    sprint_moving_runner = runner_healthy[(runner_healthy["sprint"]) & (runner_healthy["vel"] > 3.5)]
    not_sprint_runner = runner_healthy[(~runner_healthy["sprint"]) & (runner_healthy["stam"] < 99.5)]
    active_cd = valid_ticks[valid_ticks["abilCd"] > 0.2]

    resource_invariants = {
        "runner_sprint_moving_stam_rate": quantiles_dict(sprint_moving_runner["stam_rate"]),
        "runner_nonsprint_regen_stam_rate": quantiles_dict(not_sprint_runner["stam_rate"]),
        "runner_sprint_zero_drain_pct": float((sprint_moving_runner["d_stam"] >= 0).mean() * 100.0) if len(sprint_moving_runner) else 0.0,
        "hunter_stam_summary": quantiles_dict(hunter_normal["stam"]),
        "abilCd_rate_when_active": quantiles_dict(active_cd["d_abil_cd"] / active_cd["dt"].clip(lower=0.02)),
        "abilCd_max_runner": float(runner_healthy["abilCd"].max()),
        "abilCd_max_hunter": float(hunter_normal["abilCd"].max()),
    }
    summary["resource_invariants"] = resource_invariants

    input_runs = {}
    for col in ["sprint", "act", "jump", "inter", "abil", "throwK"]:
        input_runs[col] = compute_bool_run_lengths(ticks_df, col)
    summary["input_timing_runs"] = input_runs

    # Player distribution for Individual / Cluster Player Modeling (Alayed 2015)
    player_stats = (
        sessions_df.groupby("player_guid")
        .agg(
            n_sessions=("session_id", "count"),
            total_min=("total_duration", lambda s: float(s.sum() / 60.0)),
            runner_sessions=("role_id", lambda s: int((s == 0).sum())),
            hunter_sessions=("role_id", lambda s: int((s == 1).sum())),
        )
        .sort_values("total_min", ascending=False)
        .reset_index()
    )
    summary["player_distribution"] = {
        "players_with_ge_5_sessions": int((player_stats["n_sessions"] >= 5).sum()),
        "players_with_ge_3_sessions": int((player_stats["n_sessions"] >= 3).sum()),
        "players_with_1_session": int((player_stats["n_sessions"] == 1).sum()),
        "top_10_players": player_stats.head(10).to_dict(orient="records"),
    }

    # Save JSON summary
    json_path = reports_dir / "phase1_eda_summary.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 6. Generate 6 Publication-Quality Figures
    # ------------------------------------------------------------------
    print("[6/6] Generating 6 publication-quality Phase 1 EDA figures...")

    # Figure 1: Dataset Overview & Player Modeling Readiness
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.histplot(
        data=sessions_df, x="total_duration", hue="role", bins=22,
        palette={"Runner": "#2563eb", "Hunter": "#dc2626"}, alpha=0.75, ax=axes[0]
    )
    axes[0].set_title("Oturum Süresi Dağılımı (154 Seans)")
    axes[0].set_xlabel("Oturum Süresi (saniye)")
    axes[0].set_ylabel("Seans Sayısı")

    role_ticks = ticks_df["role"].map({0: "Runner", 1: "Hunter"}).value_counts()
    axes[1].bar(role_ticks.index, role_ticks.values / 1000.0, color=["#2563eb", "#dc2626"], edgecolor="black")
    axes[1].set_title("Rol Bazlı Toplam Telemetri Hacmi")
    axes[1].set_ylabel("Toplam Tick (Bin)")
    axes[1].set_ylim(0, role_ticks.max() / 1000.0 * 1.22)
    for i, v in enumerate(role_ticks.values):
        axes[1].text(i, v / 1000.0 + 5, f"{v:,}\n({v/36000:.2f} sa)", ha="center", fontsize=9, fontweight="bold")

    top10 = player_stats.head(10).copy()
    top10["short_id"] = top10["player_guid"].str[:8]
    sns.barplot(data=top10, y="short_id", x="total_min", color="#0f766e", edgecolor="black", ax=axes[2])
    axes[2].set_title("En Aktif 10 Oyuncu (Player Modeling)")
    axes[2].set_xlabel("Toplam Oynanış Süresi (dakika)")
    axes[2].set_ylabel("Oyuncu GUID (İlk 8 Karakter)")
    for i, (_, r) in enumerate(top10.iterrows()):
        axes[2].text(r["total_min"] + 1.5, i, f"{int(r['n_sessions'])} seans", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "01_dataset_overview.png")
    plt.close()

    # Figure 2: Locomotion Physics Bounds & Outlier Breakdown
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    loco_plot = pd.concat([
        pd.DataFrame({"Durum": "Runner (Normal)", "vel": runner_healthy["vel"]}),
        pd.DataFrame({"Durum": "Runner (Downed)", "vel": runner_downed["vel"]}),
        pd.DataFrame({"Durum": "Runner (Echo)", "vel": runner_echo["vel"]}),
        pd.DataFrame({"Durum": "Hunter (Normal)", "vel": hunter_normal["vel"]}),
        pd.DataFrame({"Durum": "Hunter (Pounce)", "vel": hunter_pounce["vel"]}),
        pd.DataFrame({"Durum": "Hunter (Stun)", "vel": hunter_stun["vel"]}),
    ], ignore_index=True)
    sns.boxplot(data=loco_plot, y="Durum", x="vel", hue="Durum", legend=False, showfliers=False, palette="Set2", ax=axes[0])
    axes[0].set_title("Rol ve Duruma Göre Yatay Hız (vel)")
    axes[0].set_xlabel("Hız (m/s) [Uç değerler gizli]")
    axes[0].set_ylabel("")

    # Compare reported vel vs position-derived speed
    sample_v = valid_ticks.sample(min(40000, len(valid_ticks)), random_state=42)
    sns.histplot(sample_v["vel_discrepancy"].clip(upper=5.0), bins=50, color="#7c3aed", ax=axes[1])
    p99_disc = float(valid_ticks["vel_discrepancy"].quantile(0.99))
    axes[1].axvline(p99_disc, color="red", linestyle="--", label=f"p99 = {p99_disc:.2f} m/s")
    axes[1].set_title("Hız Tutarsızlığı: |Δpos/Δt - vel|")
    axes[1].set_xlabel("Tutarsızlık (m/s, 5.0'da kırpılmış)")
    axes[1].set_ylabel("Frekans")
    axes[1].legend()

    air_g = valid_ticks[~valid_ticks["ground"]]["groundDist"].clip(upper=10.0)
    sns.histplot(air_g, bins=40, color="#ea580c", ax=axes[2])
    axes[2].set_title("Havada Zemin Mesafesi (Flyhack Referansı)")
    axes[2].set_xlabel("groundDist (m)")
    axes[2].set_ylabel("Frekans")

    plt.tight_layout()
    plt.savefig(fig_dir / "02_locomotion_physics_bounds.png")
    plt.close()

    # Figure 3: Camera / Aim Biomechanics
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cam_sample = valid_ticks[valid_ticks["ang_speed"] > 0.5].sample(min(60000, int((valid_ticks["ang_speed"] > 0.5).sum())), random_state=42)
    sns.histplot(
        data=cam_sample.assign(Rol=cam_sample["role"].map({0: "Runner", 1: "Hunter"})),
        x=cam_sample["ang_speed"].clip(upper=600), hue="Rol", bins=50,
        palette={"Runner": "#2563eb", "Hunter": "#dc2626"}, stat="density", common_norm=False, alpha=0.55, ax=axes[0]
    )
    p99_ang = float(valid_ticks["ang_speed"].quantile(0.99))
    axes[0].axvline(p99_ang, color="black", linestyle="--", label=f"p99 = {p99_ang:.0f}°/s")
    axes[0].set_title("Kamera Açısal Hız Dağılımı (Aimbot Referansı)")
    axes[0].set_xlabel("Açısal Hız (°/s)")
    axes[0].legend()

    sns.histplot(valid_ticks["yaw_rate"].clip(upper=600), bins=50, color="#0284c7", label="Yaw", alpha=0.6, ax=axes[1])
    sns.histplot(valid_ticks["pitch_rate"].clip(upper=600), bins=50, color="#db2777", label="Pitch", alpha=0.6, ax=axes[1])
    axes[1].set_title("Yaw vs. Pitch Açısal Hız Karşılaştırması")
    axes[1].set_xlabel("Açısal Hız (°/s)")
    axes[1].set_ylabel("Frekans")
    axes[1].legend()

    sns.histplot(np.log10(valid_ticks["ang_accel"].clip(lower=1.0)), bins=50, color="#059669", ax=axes[2])
    axes[2].set_title("Açısal İvme Dağılımı (log10 °/s²)")
    axes[2].set_xlabel("log10(Açısal İvme)")
    axes[2].set_ylabel("Frekans")

    plt.tight_layout()
    plt.savefig(fig_dir / "03_camera_aim_biomechanics.png")
    plt.close()

    # Figure 4: Echolocation & Wallhack/ESP Sensory Baseline
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    reg_order = ["Visual Sight", "Real Noise Only", "Fake Noise Only", "Sensory Blind"]
    we_plot = with_enemy.assign(Rol=with_enemy["role"].map({0: "Runner", 1: "Hunter"}))

    sns.boxplot(
        data=we_plot, x="sensory_regime", y="abs_enemy_ang", hue="Rol",
        order=reg_order, showfliers=False, palette={"Runner": "#2563eb", "Hunter": "#dc2626"}, ax=axes[0]
    )
    axes[0].set_title("Duyusal Duruma Göre Düşmana Bakış Açısı (|enemyAng|)")
    axes[0].set_xlabel("Duyusal Bilgi Rejimi")
    axes[0].set_ylabel("Düşmana Açısal Sapma (derece, 0°=tam hedef)")
    axes[0].tick_params(axis="x", rotation=15)

    # Bar plot of % time aiming within 15 deg of enemy across regimes
    aim15_rows = []
    for role_name in ["Runner", "Hunter"]:
        for reg_name in reg_order:
            d = sensory_stats.get(role_name, {}).get(reg_name)
            if d:
                aim15_rows.append({"Rol": role_name, "Rejim": reg_name, "Oran (%)": d["aim_within_15deg_pct"]})
    aim15_df = pd.DataFrame(aim15_rows)
    sns.barplot(
        data=aim15_df, x="Rejim", y="Oran (%)", hue="Rol",
        palette={"Runner": "#2563eb", "Hunter": "#dc2626"}, edgecolor="black", ax=axes[1]
    )
    axes[1].set_title("Düşmana ±15° İçinde Kilitlenme Oranı (Wallhack/ESP Sinyali)")
    axes[1].set_xlabel("Duyusal Bilgi Rejimi")
    axes[1].set_ylabel("±15° İçinde Bakış Oranı (%)")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(fig_dir / "04_echolocation_wallhack_baseline.png")
    plt.close()

    # Figure 5: Resource & Cooldown Invariants
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.histplot(sprint_moving_runner["stam_rate"].clip(-40, 20), bins=50, color="#dc2626", label="Koşarken (Sprint)", alpha=0.65, ax=axes[0])
    sns.histplot(not_sprint_runner["stam_rate"].clip(-40, 20), bins=50, color="#16a34a", label="Dinlenirken", alpha=0.65, ax=axes[0])
    axes[0].set_title("Runner Stamina Değişim Hızı (Δstam/Δt)")
    axes[0].set_xlabel("Stamina / saniye")
    axes[0].legend()

    cd_rate = (active_cd["d_abil_cd"] / active_cd["dt"].clip(lower=0.02)).clip(-5, 5)
    sns.histplot(cd_rate, bins=50, color="#4f46e5", ax=axes[1])
    axes[1].axvline(-1.0, color="red", linestyle="--", label="Beklenen (-1.0 s/s)")
    axes[1].set_title("Yetenek Cooldown Azalma Hızı (ΔabilCd/Δt)")
    axes[1].set_xlabel("Cooldown Değişim Oranı (s/s)")
    axes[1].legend()

    sns.histplot(hunter_stun["vel"].clip(upper=10), bins=35, color="#ca8a04", ax=axes[2])
    axes[2].set_title("Hunter Stun Durumunda Hız (Anti-Stun Referansı)")
    axes[2].set_xlabel("Yatay Hız (m/s)")

    plt.tight_layout()
    plt.savefig(fig_dir / "05_resource_state_invariants.png")
    plt.close()

    # Figure 6: Input Hold-Duration Distributions (#Field - Weatherton 2025)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    hold_summary = []
    toggle_summary = []
    for col in ["sprint", "act", "jump", "inter", "abil", "throwK"]:
        ht = input_runs[col]["hold_ticks"]
        tr = input_runs[col]["toggles_per_min"]
        if ht:
            hold_summary.append({"Tuş": col, "Medyan (sn)": ht["p50"] * 0.1, "p90 (sn)": ht["p90"] * 0.1, "p99 (sn)": ht["p99"] * 0.1})
        if tr:
            toggle_summary.append({"Tuş": col, "Medyan (/dk)": tr["p50"], "p95 (/dk)": tr["p95"]})

    hold_df = pd.DataFrame(hold_summary).melt(id_vars="Tuş", var_name="İstatistik", value_name="Süre (sn)")
    sns.barplot(data=hold_df, x="Tuş", y="Süre (sn)", hue="İstatistik", edgecolor="black", ax=axes[0])
    axes[0].set_title("Ardışık Tuş Basılı Tutma Süreleri (#Field Referansı)")
    axes[0].set_ylabel("Basılı Tutma Süresi (saniye)")

    tog_df = pd.DataFrame(toggle_summary).melt(id_vars="Tuş", var_name="İstatistik", value_name="Frekans")
    sns.barplot(data=tog_df, x="Tuş", y="Frekans", hue="İstatistik", edgecolor="black", ax=axes[1])
    axes[1].set_title("Tuş Değişim Sıklığı (Makro / Bot Referansı)")
    axes[1].set_ylabel("Dakikadaki Durum Değişimi (toggle/dk)")

    plt.tight_layout()
    plt.savefig(fig_dir / "06_input_timing_runs.png")
    plt.close()

    # ------------------------------------------------------------------
    # Write Turkish Thesis-Ready Phase 1 Markdown Report
    # ------------------------------------------------------------------
    rh = locomotion_bounds["runner_healthy_vel"]
    hn = locomotion_bounds["hunter_normal_vel"]
    hp = locomotion_bounds["hunter_pounce_vel"]
    hs = locomotion_bounds["hunter_stun_vel"]
    cam = camera_bounds["all_ang_speed_deg_s"]

    md_lines = [
        "# Faz 1 — Anti-Cheat Human Baseline (Doğal İnsan Profili) EDA Raporu",
        "",
        "## 1. Veri Seti Genel Özeti",
        f"- **Toplam Oturum:** `{n_sessions}` (`Runner: {role_counts.get('Runner', 0)}`, `Hunter: {role_counts.get('Hunter', 0)}`)",
        f"- **Toplam Telemetri Hacmi:** `{n_ticks:,}` tick (10 Hz ≈ `{total_hours:.2f}` saat canlı oynanış)",
        f"- **Benzersiz Oyuncu (`playerGuid`):** `{n_players}` (`≥5` oturumlu `{summary['player_distribution']['players_with_ge_5_sessions']}`, `≥3` oturumlu `{summary['player_distribution']['players_with_ge_3_sessions']}` oyuncu)",
        f"- **Oturum Süresi:** Medyan `{summary['overview']['session_duration_sec']['p50']:.1f} sn`, Min `{summary['overview']['session_duration_sec']['min']:.1f} sn`, Maks `{summary['overview']['session_duration_sec']['max']:.1f} sn`",
        f"- **Zamanlama Kalitesi (`0.02s ≤ dt ≤ 0.50s`):** `%{outlier_audit['valid_dt_pct']:.2f}` geçerli ardışık adım (`dt > 0.5s` boşluk sayısı: `{outlier_audit['dt_gt_0_5s_count']}`)",
        "",
        "## 2. Fiziksel Hareket Sınırları ve Uç Değer Denetimi",
        "| Rol / Durum | Ortalama (m/s) | p95 (m/s) | p99 (m/s) | p99.9 (m/s) | Maks (m/s) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Runner (Sağlıklı) | {rh.get('mean',0):.2f} | {rh.get('p95',0):.2f} | {rh.get('p99',0):.2f} | {rh.get('p999',0):.2f} | {rh.get('max',0):.2f} |",
        f"| Hunter (Normal) | {hn.get('mean',0):.2f} | {hn.get('p95',0):.2f} | {hn.get('p99',0):.2f} | {hn.get('p999',0):.2f} | {hn.get('max',0):.2f} |",
        f"| Hunter (Pounce) | {hp.get('mean',0):.2f} | {hp.get('p95',0):.2f} | {hp.get('p99',0):.2f} | {hp.get('p999',0):.2f} | {hp.get('max',0):.2f} |",
        f"| Hunter (Stun) | {hs.get('mean',0):.2f} | {hs.get('p95',0):.2f} | {hs.get('p99',0):.2f} | {hs.get('p999',0):.2f} | {hs.get('max',0):.2f} |",
        "",
        f"- **Yüksek Hız (`vel > 12 m/s`) Denetimi:** Toplam `{outlier_audit['vel_gt_12_total_ticks']}` tick; rol dağılımı `{outlier_audit['vel_gt_12_by_role']}`, pounce oranı `%{outlier_audit['vel_gt_12_pouncing_pct']:.1f}`, havada olma oranı `%{outlier_audit['vel_gt_12_airborne_pct']:.1f}`.",
        f"- **Hız Tutarsızlığı (`|Δpos/Δt - vel|`):** Runner p99 = `{locomotion_bounds['runner_healthy_vel_discrepancy'].get('p99',0):.2f} m/s`, Hunter p99 = `{locomotion_bounds['hunter_normal_vel_discrepancy'].get('p99',0):.2f} m/s`.",
        "",
        "## 3. Kamera ve Nişan Biyomekaniği (Aimbot Referansı)",
        f"- **Açısal Hız (`ang_speed`):** Medyan `{cam.get('p50',0):.1f}°/s`, p95 `{cam.get('p95',0):.1f}°/s`, p99 `{cam.get('p99',0):.1f}°/s`, p99.9 `{cam.get('p999',0):.1f}°/s`, Maks `{cam.get('max',0):.1f}°/s`.",
        f"- **Crosshair Düşman Üzerinde Oranı:** Runner `%{camera_bounds['crosshair_on_enemy_pct_runner']:.2f}`, Hunter `%{camera_bounds['crosshair_on_enemy_pct_hunter']:.2f}`.",
        "",
        "## 4. Ekolokasyon ve Duyusal Körlük Profili (Wallhack / ESP Referansı)",
        "| Rol | Duyusal Rejim | Tick Payı (%) | Medyan `|enemyAng|` (°) | ±15° Kilit (%) | Ort. Yaklaşma Hızı (m/s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for role_name in ["Runner", "Hunter"]:
        for reg_name in ["Visual Sight", "Real Noise Only", "Fake Noise Only", "Sensory Blind"]:
            d = sensory_stats.get(role_name, {}).get(reg_name)
            if d:
                md_lines.append(
                    f"| {role_name} | {reg_name} | {d['pct_of_enemy_ticks']:.1f}% | {d['abs_enemy_ang_p50']:.1f}° | {d['aim_within_15deg_pct']:.1f}% | {d['enemy_closing_speed_mean']:+.2f} |"
                )

    md_lines += [
        "",
        "## 5. Kaynak / Durum Değişmezleri (Resource Invariants)",
        f"- **Runner Koşarken Stamina Hızı (`Δstam/Δt`):** Medyan `{resource_invariants['runner_sprint_moving_stam_rate'].get('p50',0):.2f}/s`, p95 `{resource_invariants['runner_sprint_moving_stam_rate'].get('p95',0):.2f}/s`.",
        f"- **Runner Dinlenirken Stamina Yenilenmesi:** Medyan `{resource_invariants['runner_nonsprint_regen_stam_rate'].get('p50',0):.2f}/s`.",
        f"- **Cooldown Azalma Hızı (`ΔabilCd/Δt`):** Medyan `{resource_invariants['abilCd_rate_when_active'].get('p50',0):.2f} s/s` (teorik: `-1.00 s/s`).",
        "",
        "## 6. Üretilen Grafikler",
        "- `reports/figures/phase1_eda/01_dataset_overview.png`",
        "- `reports/figures/phase1_eda/02_locomotion_physics_bounds.png`",
        "- `reports/figures/phase1_eda/03_camera_aim_biomechanics.png`",
        "- `reports/figures/phase1_eda/04_echolocation_wallhack_baseline.png`",
        "- `reports/figures/phase1_eda/05_resource_state_invariants.png`",
        "- `reports/figures/phase1_eda/06_input_timing_runs.png`",
    ]

    md_path = reports_dir / "phase1_eda_report.md"
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md_lines) + "\n")

    print(f"\n[DONE] Phase 1 EDA complete!")
    print(f"  - Summary JSON: {json_path}")
    print(f"  - Markdown Report: {md_path}")
    print(f"  - Figures: {fig_dir}")


if __name__ == "__main__":
    main()
