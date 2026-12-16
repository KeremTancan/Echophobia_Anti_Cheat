"""
Telemetry data loader and kinematic/biomechanical preprocessing for Echophobia Anti-Cheat.

Loads all 154 raw JSON telemetry sessions from CodeName_Echo_Telemetry, flattens
the 67 tick fields (including 5 LIDAR rays), computes anti-cheat kinematic/camera/
echolocation/resource derivatives per session, and caches Parquet tables for fast reuse.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import load_config


def shortest_angle_diff_deg(curr: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Shortest signed angular delta (curr - prev) in degrees, in [-180, 180]."""
    return ((curr - prev + 180.0) % 360.0) - 180.0


def _compute_session_derivatives(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Compute per-session physical, camera, echolocation, and resource derivatives."""
    t_cfg = cfg["telemetry"]
    dt_min = float(t_cfg["valid_dt_min"])
    dt_max = float(t_cfg["valid_dt_max"])
    nominal_dt = float(t_cfg["nominal_dt"])
    noise_thresh = float(t_cfg["noise_active_threshold_sec"])
    dist_sentinel = float(t_cfg["dist_sentinel"])

    n = len(df)
    t = df["t"].to_numpy(dtype=np.float64)
    dt_raw = np.empty(n, dtype=np.float64)
    dt_raw[0] = nominal_dt
    dt_raw[1:] = np.diff(t)

    valid_dt = (dt_raw >= dt_min) & (dt_raw <= dt_max)
    valid_dt[0] = False
    dt_safe = np.where(valid_dt, dt_raw, nominal_dt)

    # Position kinematics
    px = df["px"].to_numpy(dtype=np.float64)
    py = df["py"].to_numpy(dtype=np.float64)
    pz = df["pz"].to_numpy(dtype=np.float64)

    dpx = np.zeros(n, dtype=np.float64)
    dpy = np.zeros(n, dtype=np.float64)
    dpz = np.zeros(n, dtype=np.float64)
    dpx[1:] = np.diff(px)
    dpy[1:] = np.diff(py)
    dpz[1:] = np.diff(pz)

    dpos_xz = np.sqrt(dpx**2 + dpz**2)
    dpos_3d = np.sqrt(dpx**2 + dpy**2 + dpz**2)

    pos_speed_xz = np.where(valid_dt, dpos_xz / dt_safe, 0.0)
    pos_speed_y = np.where(valid_dt, dpy / dt_safe, 0.0)
    vel = df["vel"].to_numpy(dtype=np.float64)
    vel_discrepancy = np.where(valid_dt, np.abs(pos_speed_xz - vel), 0.0)

    # Acceleration (horizontal)
    d_vel = np.zeros(n, dtype=np.float64)
    d_vel[1:] = np.diff(vel)
    horiz_accel = np.where(valid_dt, d_vel / dt_safe, 0.0)

    # Camera / Aim biomechanics (handle 0/360 wrap-around!)
    rx = df["rx"].to_numpy(dtype=np.float64)
    ry = df["ry"].to_numpy(dtype=np.float64)
    d_pitch = np.zeros(n, dtype=np.float64)
    d_yaw = np.zeros(n, dtype=np.float64)
    d_pitch[1:] = shortest_angle_diff_deg(rx[1:], rx[:-1])
    d_yaw[1:] = shortest_angle_diff_deg(ry[1:], ry[:-1])

    pitch_rate = np.where(valid_dt, np.abs(d_pitch) / dt_safe, 0.0)
    yaw_rate = np.where(valid_dt, np.abs(d_yaw) / dt_safe, 0.0)
    ang_delta = np.sqrt(d_pitch**2 + d_yaw**2)
    ang_speed = np.where(valid_dt, ang_delta / dt_safe, 0.0)

    ang_accel = np.zeros(n, dtype=np.float64)
    ang_accel[1:] = np.where(valid_dt[1:], np.abs(np.diff(ang_speed)) / dt_safe[1:], 0.0)
    ang_jerk = np.zeros(n, dtype=np.float64)
    ang_jerk[1:] = np.where(valid_dt[1:], np.abs(np.diff(ang_accel)) / dt_safe[1:], 0.0)

    # Unified enemy geometry (Runner sees Hunter as threat; Hunter sees Runner as prey)
    role_arr = df["role"].to_numpy(dtype=np.int8)
    is_hunter = role_arr == 1
    enemy_dist = np.where(is_hunter, df["preyDist"].to_numpy(dtype=np.float64), df["threatDist"].to_numpy(dtype=np.float64))
    enemy_ang = np.where(is_hunter, df["preyAng"].to_numpy(dtype=np.float64), df["threatAng"].to_numpy(dtype=np.float64))
    has_enemy = enemy_dist < dist_sentinel
    abs_enemy_ang = np.where(has_enemy, np.abs(enemy_ang), np.nan)

    d_enemy_dist = np.zeros(n, dtype=np.float64)
    enemy_closing_speed = np.zeros(n, dtype=np.float64)
    valid_enemy_pair = np.zeros(n, dtype=bool)
    valid_enemy_pair[1:] = valid_dt[1:] & has_enemy[1:] & has_enemy[:-1]
    d_enemy_dist[1:] = np.where(valid_enemy_pair[1:], enemy_dist[1:] - enemy_dist[:-1], 0.0)
    # Positive closing speed means player is closing distance to enemy
    enemy_closing_speed[1:] = np.where(valid_enemy_pair[1:], -d_enemy_dist[1:] / dt_safe[1:], 0.0)

    d_abs_enemy_ang = np.zeros(n, dtype=np.float64)
    d_abs_enemy_ang[1:] = np.where(
        valid_enemy_pair[1:],
        np.abs(enemy_ang[1:]) - np.abs(enemy_ang[:-1]),
        0.0,
    )

    # Echolocation & sight awareness (Wallhack / ESP signals)
    has_sight = df["hasSight"].to_numpy(dtype=bool)
    has_active_noise = df["noiseAge"].to_numpy(dtype=np.float64) < noise_thresh
    blind_to_enemy = has_enemy & (~has_sight) & (~has_active_noise)
    crosshair_on_enemy = np.where(
        is_hunter,
        (df["tgtType"].to_numpy(dtype=np.int8) == 7) | (df["tgtType"].to_numpy(dtype=np.int8) == 5),
        df["tgtType"].to_numpy(dtype=np.int8) == 6,
    )

    # Resource / cooldown deltas
    stam = df["stam"].to_numpy(dtype=np.float64)
    d_stam = np.zeros(n, dtype=np.float64)
    d_stam[1:] = np.where(valid_dt[1:], stam[1:] - stam[:-1], 0.0)
    stam_rate = np.where(valid_dt, d_stam / dt_safe, 0.0)

    abil_cd = df["abilCd"].to_numpy(dtype=np.float64)
    d_abil_cd = np.zeros(n, dtype=np.float64)
    d_abil_cd[1:] = np.where(valid_dt[1:], abil_cd[1:] - abil_cd[:-1], 0.0)

    # Attach derived columns efficiently
    derived = pd.DataFrame(
        {
            "dt": dt_raw.astype(np.float32),
            "valid_dt": valid_dt,
            "dpos_xz": dpos_xz.astype(np.float32),
            "dpos_3d": dpos_3d.astype(np.float32),
            "pos_speed_xz": pos_speed_xz.astype(np.float32),
            "pos_speed_y": pos_speed_y.astype(np.float32),
            "vel_discrepancy": vel_discrepancy.astype(np.float32),
            "horiz_accel": horiz_accel.astype(np.float32),
            "d_pitch": d_pitch.astype(np.float32),
            "d_yaw": d_yaw.astype(np.float32),
            "pitch_rate": pitch_rate.astype(np.float32),
            "yaw_rate": yaw_rate.astype(np.float32),
            "ang_speed": ang_speed.astype(np.float32),
            "ang_accel": ang_accel.astype(np.float32),
            "ang_jerk": ang_jerk.astype(np.float32),
            "enemy_dist": enemy_dist.astype(np.float32),
            "enemy_ang": enemy_ang.astype(np.float32),
            "abs_enemy_ang": abs_enemy_ang.astype(np.float32),
            "has_enemy": has_enemy,
            "enemy_closing_speed": enemy_closing_speed.astype(np.float32),
            "d_abs_enemy_ang": d_abs_enemy_ang.astype(np.float32),
            "has_active_noise": has_active_noise,
            "blind_to_enemy": blind_to_enemy,
            "crosshair_on_enemy": crosshair_on_enemy,
            "d_stam": d_stam.astype(np.float32),
            "stam_rate": stam_rate.astype(np.float32),
            "d_abil_cd": d_abil_cd.astype(np.float32),
        },
        index=df.index,
    )
    return pd.concat([df, derived], axis=1)


def load_all_telemetry(
    cfg: Dict[str, Any] | None = None,
    use_cache: bool = True,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load all raw telemetry JSON files into (sessions_df, ticks_df).

    Uses Parquet caching under data/cache/ for rapid subsequent runs.
    """
    if cfg is None:
        cfg = load_config()

    cache_dir = Path(cfg["paths"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    sessions_cache = cache_dir / "sessions_meta.parquet"
    ticks_cache = cache_dir / "ticks_enriched.parquet"

    if use_cache and not force_rebuild and sessions_cache.exists() and ticks_cache.exists():
        return pd.read_parquet(sessions_cache), pd.read_parquet(ticks_cache)

    raw_dir = Path(cfg["paths"]["raw_telemetry_dir"])
    files = sorted(glob.glob(str(raw_dir / "**" / "*.json"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No JSON telemetry files found in {raw_dir}")

    session_rows = []
    tick_frames = []

    for fpath in files:
        with open(fpath, "r", encoding="utf-8-sig") as fp:
            data = json.load(fp)

        ticks = data.get("ticks", [])
        if not ticks:
            continue

        session_id = str(data.get("sessionId") or Path(fpath).stem)
        player_guid = str(data.get("playerGuid") or "unknown")
        role_str = str(data.get("role") or "")
        role_id = 1 if ("Hunter" in role_str or "Hunter" in os.path.basename(fpath)) else 0
        role_clean = "Hunter" if role_id == 1 else "Runner"

        # Flatten ticks + expand 5 LIDAR rays
        tdf = pd.DataFrame(ticks)
        if "rays" in tdf.columns:
            rays_mat = np.array(
                [r if isinstance(r, list) and len(r) == 5 else [10.0] * 5 for r in tdf["rays"]],
                dtype=np.float32,
            )
            for i in range(5):
                tdf[f"ray_{i}"] = rays_mat[:, i]
            tdf = tdf.drop(columns=["rays"])

        # Normalize scalar dtypes
        bool_cols = [
            "sprint", "act", "inter", "abil", "throwK", "jump", "ground",
            "stun", "hasItem", "canVault", "abilReady", "isPouncing",
            "noiseIsFake", "hasSight", "hasRescueCluster", "altarBusy",
            "gateOpen", "tgtDrop",
        ]
        for bc in bool_cols:
            if bc in tdf.columns:
                tdf[bc] = tdf[bc].astype(bool)

        int_cols = [
            "hpState", "role", "downedCount", "altarBatts", "aliveRunners",
            "totalDowned", "totalEscaped", "tgtType", "heldType",
            "preyState", "mateState",
        ]
        for ic in int_cols:
            if ic in tdf.columns:
                tdf[ic] = tdf[ic].astype(np.int16)

        float_cols = [c for c in tdf.columns if c not in bool_cols and c not in int_cols]
        for fc in float_cols:
            tdf[fc] = pd.to_numeric(tdf[fc], errors="coerce").astype(np.float32)

        tdf["session_id"] = session_id
        tdf["player_guid"] = player_guid
        tdf["tick_idx"] = np.arange(len(tdf), dtype=np.int32)

        tdf = _compute_session_derivatives(tdf, cfg)
        tick_frames.append(tdf)

        events = data.get("events", [])
        n_ticks = len(tdf)
        dt_valid_ratio = float(tdf["valid_dt"].iloc[1:].mean()) if n_ticks > 1 else 0.0
        max_dt_gap = float(tdf["dt"].iloc[1:].max()) if n_ticks > 1 else 0.0

        session_rows.append(
            {
                "session_id": session_id,
                "file_name": Path(fpath).name,
                "file_path": str(fpath),
                "player_guid": player_guid,
                "role": role_clean,
                "role_id": role_id,
                "game_version": str(data.get("gameVersion", "")),
                "map_name": str(data.get("mapName", "")),
                "match_result": str(data.get("matchResult", "")),
                "recorded_utc": str(data.get("recordedAtUtc", "")),
                "total_duration": float(data.get("totalDuration", 0.0)),
                "t_span": float(tdf["t"].iloc[-1] - tdf["t"].iloc[0]) if n_ticks > 1 else 0.0,
                "n_ticks": n_ticks,
                "n_events": len(events),
                "valid_dt_ratio": dt_valid_ratio,
                "max_dt_gap": max_dt_gap,
                "vel_mean": float(tdf["vel"].mean()),
                "vel_p99": float(tdf["vel"].quantile(0.99)),
                "vel_max": float(tdf["vel"].max()),
                "pos_speed_max": float(tdf["pos_speed_xz"].max()),
                "ang_speed_p99": float(tdf["ang_speed"].quantile(0.99)),
                "ang_speed_max": float(tdf["ang_speed"].max()),
                "has_sight_ratio": float(tdf["hasSight"].mean()),
                "active_noise_ratio": float(tdf["has_active_noise"].mean()),
                "blind_enemy_ratio": float(tdf["blind_to_enemy"].mean()),
                "pounce_ratio": float(tdf["isPouncing"].mean()),
                "stun_ratio": float(tdf["stun"].mean()),
            }
        )

    sessions_df = pd.DataFrame(session_rows)
    ticks_df = pd.concat(tick_frames, ignore_index=True)

    # Make string IDs categorical to keep parquet compact & fast
    for col in ("session_id", "player_guid"):
        ticks_df[col] = ticks_df[col].astype("category")

    if use_cache:
        sessions_df.to_parquet(sessions_cache, index=False)
        ticks_df.to_parquet(ticks_cache, index=False)

    return sessions_df, ticks_df
