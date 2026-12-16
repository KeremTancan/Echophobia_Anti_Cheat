"""
Sliding-window behavioral feature extraction for Echophobia Hybrid Anti-Cheat.

Supports Alayed (2015) sliding time windows (10s, 30s, 60s) and Weatherton (2025)
derived temporal features (delta kinematics + consecutive-identical-tick run counts
`#Field`), explicitly partitioned into:
  - INPUT_ONLY_FEATURES : player inputs, locomotion kinematics, camera biomechanics
  - GAMESTATE_FEATURES  : echolocation/sight/blind tracking, resource invariants,
                          LIDAR proximity, and role/state context

All features are pure NumPy float32 computations with zero NaNs so the exact same
feature contract can be mirrored in C# for Unity Sentis ONNX inference.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Exact ordered feature schema (frozen contract for Python training & Unity Sentis)
INPUT_ONLY_FEATURES: List[str] = [
    # Locomotion kinematics (14)
    "vel_mean", "vel_std", "vel_p95", "vel_max",
    "vel_gt_6_5_ratio", "vel_gt_8_0_ratio", "vel_gt_11_0_ratio",
    "pos_speed_mean", "pos_speed_p95", "pos_speed_max",
    "vel_disc_mean", "vel_disc_p95", "vel_disc_max",
    "dpos_jump_gt_1_5_ratio",
    # Vertical & Airborne physics (6)
    "vel_y_abs_mean", "vel_y_max", "airborne_ratio",
    "ground_dist_mean", "ground_dist_p95", "airborne_hover_ratio",
    # Camera / Aim biomechanics (14)
    "ang_speed_mean", "ang_speed_std", "ang_speed_p95", "ang_speed_max",
    "ang_speed_gt_500_ratio",
    "yaw_rate_mean", "yaw_rate_p95", "yaw_rate_std",
    "pitch_rate_mean", "pitch_rate_p95", "pitch_zero_ratio",
    "ang_accel_mean", "ang_accel_p95",
    "ang_jerk_mean",
    # Input timing & #Field run-length statistics (Weatherton 2025) (15)
    "sprint_ratio", "sprint_toggle_rate", "sprint_run_mean", "sprint_run_cv",
    "jump_ratio", "jump_toggle_rate", "jump_run_mean", "jump_run_cv", "jump_1tick_ratio",
    "act_ratio", "act_toggle_rate", "act_run_mean", "act_1tick_ratio",
    "inter_ratio", "abil_toggle_rate",
]

GAMESTATE_FEATURES: List[str] = [
    # Role & State context (4)
    "role_is_hunter", "healthy_ratio", "pounce_ratio", "stun_ratio",
    # Crosshair & Aim-Assist signatures (6)
    "crosshair_enemy_ratio", "enemy_ang_mean", "enemy_ang_p10",
    "enemy_aim_10deg_ratio", "enemy_aim_20deg_ratio", "enemy_ang_std",
    # Echolocation & Sensory-Blind Wallhack/ESP signatures (10)
    "sight_ratio", "active_noise_ratio", "blind_enemy_ratio",
    "blind_enemy_ang_mean", "blind_aim_15deg_ratio", "blind_aim_30deg_ratio",
    "blind_vs_sight_aim15_ratio",
    "blind_closing_speed_mean", "blind_d_abs_ang_mean",
    "fake_noise_enemy_aim15_ratio",
    # Resource / Stamina / Cooldown invariants (7)
    "stam_mean", "stam_min", "sprint_moving_ratio",
    "sprint_stam_rate_mean", "sprint_stam_rate_p90", "sprint_zero_drain_ratio",
    "abil_cd_fast_decay_ratio",
    # LIDAR obstacle proximity vs velocity (3)
    "ray_min_mean", "ray_front_mean", "high_vel_near_wall_ratio",
]

ALL_FEATURES: List[str] = INPUT_ONLY_FEATURES + GAMESTATE_FEATURES


def _bool_run_stats(arr: np.ndarray, dur_min: float) -> Tuple[float, float, float, float, float]:
    """
    Compute (active_ratio, toggles_per_min, mean_run_len, cv_run_len, one_tick_ratio)
    for a boolean input array (Weatherton 2025 #Field features).
    """
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    active_ratio = float(arr.mean())
    toggles = float(np.sum(arr[1:] != arr[:-1])) / max(dur_min, 1e-4)

    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = arr
    padded[-1] = False
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:]))
    if len(starts) == 0:
        return active_ratio, toggles, 0.0, 0.0, 0.0

    lengths = (ends - starts).astype(np.float64)
    mean_len = float(lengths.mean())
    cv_len = float(lengths.std() / mean_len) if (len(lengths) >= 2 and mean_len > 0) else 0.0
    one_tick_ratio = float((lengths == 1).mean())
    return active_ratio, toggles, mean_len, cv_len, one_tick_ratio


def extract_window_feature_vector(
    arrays: Dict[str, np.ndarray],
    start: int,
    end: int,
) -> np.ndarray:
    """Extract the frozen ALL_FEATURES float32 vector from slice [start:end]."""
    n = end - start
    dur_min = max(n / 600.0, 1e-3)

    valid = arrays["valid_dt"][start:end]
    vel = arrays["vel"][start:end]
    pos_spd = arrays["pos_speed_xz"][start:end]
    vel_disc = arrays["vel_discrepancy"][start:end]
    dpos_xz = arrays["dpos_xz"][start:end]
    vel_y = arrays["velY"][start:end]
    ground = arrays["ground"][start:end]
    g_dist = arrays["groundDist"][start:end]

    ang_spd = arrays["ang_speed"][start:end]
    yaw_r = arrays["yaw_rate"][start:end]
    pitch_r = arrays["pitch_rate"][start:end]
    ang_acc = arrays["ang_accel"][start:end]
    ang_jrk = arrays["ang_jerk"][start:end]

    sprint = arrays["sprint"][start:end]
    jump = arrays["jump"][start:end]
    act = arrays["act"][start:end]
    inter = arrays["inter"][start:end]
    abil = arrays["abil"][start:end]

    # Mask valid_dt derivatives where applicable
    if valid.any():
        pos_v = pos_spd[valid]
        disc_v = vel_disc[valid]
        dpos_v = dpos_xz[valid]
        ang_v = ang_spd[valid]
        yaw_v = yaw_r[valid]
        pitch_v = pitch_r[valid]
        acc_v = ang_acc[valid]
        jrk_v = ang_jrk[valid]
    else:
        pos_v = pos_spd
        disc_v = vel_disc
        dpos_v = dpos_xz
        ang_v = ang_spd
        yaw_v = yaw_r
        pitch_v = pitch_r
        acc_v = ang_acc
        jrk_v = ang_jrk

    # Locomotion (14)
    vel_mean = float(vel.mean())
    vel_std = float(vel.std())
    vel_p95 = float(np.percentile(vel, 95))
    vel_max = float(vel.max())
    vel_gt_6_5 = float((vel > 6.5).mean())
    vel_gt_8_0 = float((vel > 8.0).mean())
    vel_gt_11_0 = float((vel > 11.0).mean())

    pos_mean = float(pos_v.mean())
    pos_p95 = float(np.percentile(pos_v, 95))
    pos_max = float(pos_v.max())
    disc_mean = float(disc_v.mean())
    disc_p95 = float(np.percentile(disc_v, 95))
    disc_max = float(disc_v.max())
    dpos_jump = float((dpos_v > 1.5).mean())

    # Vertical / Airborne (6)
    vy_abs_mean = float(np.abs(vel_y).mean())
    vy_max = float(np.abs(vel_y).max())
    airborne = ~ground
    airborne_ratio = float(airborne.mean())
    g_dist_mean = float(g_dist.mean())
    g_dist_p95 = float(np.percentile(g_dist, 95))
    # Hover signature: airborne, >1.8m off ground, nearly zero vertical velocity
    hover_ratio = float((airborne & (g_dist > 1.8) & (np.abs(vel_y) < 0.35)).mean())

    # Camera / Aim (14)
    ang_mean = float(ang_v.mean())
    ang_std = float(ang_v.std())
    ang_p95 = float(np.percentile(ang_v, 95))
    ang_max = float(ang_v.max())
    ang_gt_500 = float((ang_v > 500.0).mean())

    yaw_mean = float(yaw_v.mean())
    yaw_p95 = float(np.percentile(yaw_v, 95))
    yaw_std = float(yaw_v.std())
    pitch_mean = float(pitch_v.mean())
    pitch_p95 = float(np.percentile(pitch_v, 95))
    pitch_zero = float((pitch_v < 0.5).mean())

    acc_mean = float(acc_v.mean())
    acc_p95 = float(np.percentile(acc_v, 95))
    jrk_mean = float(jrk_v.mean())

    # Input timing / #Field (15)
    sp_r, sp_t, sp_m, sp_cv, _ = _bool_run_stats(sprint, dur_min)
    jp_r, jp_t, jp_m, jp_cv, jp_1 = _bool_run_stats(jump, dur_min)
    ac_r, ac_t, ac_m, _, ac_1 = _bool_run_stats(act, dur_min)
    in_r = float(inter.mean())
    _, ab_t, _, _, _ = _bool_run_stats(abil, dur_min)

    # ---------------- GAMESTATE FEATURES ----------------
    role_is_hunter = float(arrays["role"][start] == 1)
    hp = arrays["hpState"][start:end]
    healthy = hp == 0
    healthy_ratio = float(healthy.mean())
    pounce_ratio = float(arrays["isPouncing"][start:end].mean())
    stun_ratio = float(arrays["stun"][start:end].mean())

    # Crosshair & Aim-Assist (6)
    ch_enemy = float(arrays["crosshair_on_enemy"][start:end].mean())
    has_enemy = arrays["has_enemy"][start:end] & healthy
    abs_e_ang = arrays["abs_enemy_ang"][start:end]
    if has_enemy.any():
        ea = abs_e_ang[has_enemy]
        ea = ea[~np.isnan(ea)]
    else:
        ea = np.empty(0, dtype=np.float32)

    if len(ea) > 0:
        ea_mean = float(ea.mean())
        ea_p10 = float(np.percentile(ea, 10))
        ea_10 = float((ea <= 10.0).mean())
        ea_20 = float((ea <= 20.0).mean())
        ea_std = float(ea.std())
    else:
        ea_mean, ea_p10, ea_10, ea_20, ea_std = 90.0, 90.0, 0.0, 0.0, 0.0

    # Echolocation & Sensory-Blind Wallhack/ESP (10)
    has_sight = arrays["hasSight"][start:end]
    has_noise = arrays["has_active_noise"][start:end]
    noise_fake = arrays["noiseIsFake"][start:end]
    blind = arrays["blind_to_enemy"][start:end] & healthy
    closing = arrays["enemy_closing_speed"][start:end]
    d_abs_ang = arrays["d_abs_enemy_ang"][start:end]

    sight_ratio = float(has_sight.mean())
    noise_ratio = float(has_noise.mean())
    blind_ratio = float(blind.mean())

    if blind.any():
        b_ang = abs_e_ang[blind]
        b_ang = b_ang[~np.isnan(b_ang)]
        b_ang_mean = float(b_ang.mean()) if len(b_ang) else 90.0
        b_aim15 = float((b_ang <= 15.0).mean()) if len(b_ang) else 0.0
        b_aim30 = float((b_ang <= 30.0).mean()) if len(b_ang) else 0.0
        b_close_mean = float(closing[blind].mean())
        b_dang_mean = float(d_abs_ang[blind].mean())
    else:
        b_ang_mean, b_aim15, b_aim30, b_close_mean, b_dang_mean = 90.0, 0.0, 0.0, 0.0, 0.0

    sight_enemy = has_enemy & has_sight
    if sight_enemy.any():
        s_ang = abs_e_ang[sight_enemy]
        s_ang = s_ang[~np.isnan(s_ang)]
        s_aim15 = float((s_ang <= 15.0).mean()) if len(s_ang) else 0.0
    else:
        s_aim15 = 0.0

    # High ratio means player locks onto enemy nearly as accurately while BLIND as when SEEING!
    blind_vs_sight_ratio = float(b_aim15 / (s_aim15 + 0.05))

    fake_mask = has_enemy & (~has_sight) & has_noise & noise_fake
    if fake_mask.any():
        f_ang = abs_e_ang[fake_mask]
        f_ang = f_ang[~np.isnan(f_ang)]
        fake_aim15 = float((f_ang <= 15.0).mean()) if len(f_ang) else 0.0
    else:
        fake_aim15 = 0.0

    # Resource / Stamina / Cooldown invariants (7)
    stam = arrays["stam"][start:end]
    stam_rate = arrays["stam_rate"][start:end]
    d_stam = arrays["d_stam"][start:end]
    abil_cd = arrays["abilCd"][start:end]
    d_abil_cd = arrays["d_abil_cd"][start:end]
    dt_arr = arrays["dt"][start:end]

    stam_mean = float(stam.mean())
    stam_min = float(stam.min())
    sp_mov = sprint & (vel > 3.5) & healthy & valid
    sp_mov_ratio = float(sp_mov.mean())
    if sp_mov.any():
        sr = stam_rate[sp_mov]
        sp_sr_mean = float(sr.mean())
        sp_sr_p90 = float(np.percentile(sr, 90))
        sp_zero_drain = float((d_stam[sp_mov] >= -0.05).mean())
    else:
        sp_sr_mean, sp_sr_p90, sp_zero_drain = -15.0, -15.0, 0.0

    # Active cooldown decaying faster than -1.25 s/s (normal is -1.00 s/s)
    cd_active = (abil_cd > 0.2) & valid & (d_abil_cd < 0.0)
    if cd_active.any():
        cd_rate = d_abil_cd[cd_active] / np.clip(dt_arr[cd_active], 0.02, 0.50)
        cd_fast_ratio = float((cd_rate < -1.25).mean())
    else:
        cd_fast_ratio = 0.0

    # LIDAR obstacle proximity vs velocity (3)
    ray_min = arrays["ray_min"][start:end]
    ray_front = arrays["ray_2"][start:end]
    ray_min_mean = float(ray_min.mean())
    ray_front_mean = float(ray_front.mean())
    high_vel_wall = float(((vel > 6.5) & (ray_min < 1.0)).mean())

    vec = np.array(
        [
            # Input-Only (49)
            vel_mean, vel_std, vel_p95, vel_max,
            vel_gt_6_5, vel_gt_8_0, vel_gt_11_0,
            pos_mean, pos_p95, pos_max,
            disc_mean, disc_p95, disc_max,
            dpos_jump,
            vy_abs_mean, vy_max, airborne_ratio,
            g_dist_mean, g_dist_p95, hover_ratio,
            ang_mean, ang_std, ang_p95, ang_max,
            ang_gt_500,
            yaw_mean, yaw_p95, yaw_std,
            pitch_mean, pitch_p95, pitch_zero,
            acc_mean, acc_p95,
            jrk_mean,
            sp_r, sp_t, sp_m, sp_cv,
            jp_r, jp_t, jp_m, jp_cv, jp_1,
            ac_r, ac_t, ac_m, ac_1,
            in_r, ab_t,
            # GameState (30)
            role_is_hunter, healthy_ratio, pounce_ratio, stun_ratio,
            ch_enemy, ea_mean, ea_p10,
            ea_10, ea_20, ea_std,
            sight_ratio, noise_ratio, blind_ratio,
            b_ang_mean, b_aim15, b_aim30,
            blind_vs_sight_ratio,
            b_close_mean, b_dang_mean,
            fake_aim15,
            stam_mean, stam_min, sp_mov_ratio,
            sp_sr_mean, sp_sr_p90, sp_zero_drain,
            cd_fast_ratio,
            ray_min_mean, ray_front_mean, high_vel_wall,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_session_windows(
    session_df: pd.DataFrame,
    window_sec: int,
    stride_ratio: float = 0.5,
    sampling_hz: float = 10.0,
) -> pd.DataFrame:
    """Slice a single session into sliding windows and return a feature DataFrame."""
    win_ticks = int(round(window_sec * sampling_hz))
    stride_ticks = max(1, int(round(win_ticks * stride_ratio)))
    n = len(session_df)
    if n < win_ticks:
        return pd.DataFrame()

    # Pre-extract raw numpy arrays once per session for speed
    rays_stack = np.column_stack([session_df[f"ray_{i}"].to_numpy(dtype=np.float32) for i in range(5)])
    arrays = {
        "valid_dt": session_df["valid_dt"].to_numpy(dtype=bool),
        "vel": session_df["vel"].to_numpy(dtype=np.float32),
        "pos_speed_xz": session_df["pos_speed_xz"].to_numpy(dtype=np.float32),
        "vel_discrepancy": session_df["vel_discrepancy"].to_numpy(dtype=np.float32),
        "dpos_xz": session_df["dpos_xz"].to_numpy(dtype=np.float32),
        "velY": session_df["velY"].to_numpy(dtype=np.float32),
        "ground": session_df["ground"].to_numpy(dtype=bool),
        "groundDist": session_df["groundDist"].to_numpy(dtype=np.float32),
        "ang_speed": session_df["ang_speed"].to_numpy(dtype=np.float32),
        "yaw_rate": session_df["yaw_rate"].to_numpy(dtype=np.float32),
        "pitch_rate": session_df["pitch_rate"].to_numpy(dtype=np.float32),
        "ang_accel": session_df["ang_accel"].to_numpy(dtype=np.float32),
        "ang_jerk": session_df["ang_jerk"].to_numpy(dtype=np.float32),
        "sprint": session_df["sprint"].to_numpy(dtype=bool),
        "jump": session_df["jump"].to_numpy(dtype=bool),
        "act": session_df["act"].to_numpy(dtype=bool),
        "inter": session_df["inter"].to_numpy(dtype=bool),
        "abil": session_df["abil"].to_numpy(dtype=bool),
        "role": session_df["role"].to_numpy(dtype=np.int16),
        "hpState": session_df["hpState"].to_numpy(dtype=np.int16),
        "isPouncing": session_df["isPouncing"].to_numpy(dtype=bool),
        "stun": session_df["stun"].to_numpy(dtype=bool),
        "crosshair_on_enemy": session_df["crosshair_on_enemy"].to_numpy(dtype=bool),
        "has_enemy": session_df["has_enemy"].to_numpy(dtype=bool),
        "abs_enemy_ang": session_df["abs_enemy_ang"].to_numpy(dtype=np.float32),
        "hasSight": session_df["hasSight"].to_numpy(dtype=bool),
        "has_active_noise": session_df["has_active_noise"].to_numpy(dtype=bool),
        "noiseIsFake": session_df["noiseIsFake"].to_numpy(dtype=bool),
        "blind_to_enemy": session_df["blind_to_enemy"].to_numpy(dtype=bool),
        "enemy_closing_speed": session_df["enemy_closing_speed"].to_numpy(dtype=np.float32),
        "d_abs_enemy_ang": session_df["d_abs_enemy_ang"].to_numpy(dtype=np.float32),
        "stam": session_df["stam"].to_numpy(dtype=np.float32),
        "stam_rate": session_df["stam_rate"].to_numpy(dtype=np.float32),
        "d_stam": session_df["d_stam"].to_numpy(dtype=np.float32),
        "abilCd": session_df["abilCd"].to_numpy(dtype=np.float32),
        "d_abil_cd": session_df["d_abil_cd"].to_numpy(dtype=np.float32),
        "dt": session_df["dt"].to_numpy(dtype=np.float32),
        "ray_min": rays_stack.min(axis=1),
        "ray_2": rays_stack[:, 2],
    }

    starts = list(range(0, n - win_ticks + 1, stride_ticks))
    vecs = np.vstack([extract_window_feature_vector(arrays, s, s + win_ticks) for s in starts])

    out = pd.DataFrame(vecs, columns=ALL_FEATURES)
    out["window_idx"] = np.arange(len(starts), dtype=np.int32)
    out["start_tick"] = np.array(starts, dtype=np.int32)
    out["end_tick"] = out["start_tick"] + win_ticks
    out["session_id"] = str(session_df["session_id"].iloc[0])
    out["base_session_id"] = str(
        session_df["base_session_id"].iloc[0]
        if "base_session_id" in session_df.columns
        else session_df["session_id"].iloc[0]
    )
    out["player_guid"] = str(session_df["player_guid"].iloc[0])
    out["role"] = "Hunter" if int(arrays["role"][0]) == 1 else "Runner"
    out["label_binary"] = np.int8(
        session_df["label_binary"].iloc[0] if "label_binary" in session_df.columns else 0
    )
    out["cheat_family"] = str(
        session_df["cheat_family"].iloc[0] if "cheat_family" in session_df.columns else "normal"
    )
    out["severity"] = str(
        session_df["severity"].iloc[0] if "severity" in session_df.columns else "none"
    )
    return out
