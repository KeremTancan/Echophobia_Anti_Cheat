"""
Physics-faithful behavioral cheat simulator for Echophobia telemetry.

Generates 5 literature-grounded cheat families, each at two difficulty levels
('blatant' and 'stealth'), directly from legitimate human sessions without
mutating the original data. After perturbation, all kinematic/camera/resource
derivatives are recomputed identically to raw sessions so there are zero
pipeline artifacts.

Cheat Families:
  1. speedhack        — Locomotion speed multiplier + occasional blink/teleport (blatant)
                        or subtle intermittent chase speed boost (stealth)
  2. aimbot           — Hard snap/lock (blatant, Alayed Lock/Auto-Switch) or
                        bounded smooth-aim tracking (stealth, Alayed Slow-Aim)
  3. wallhack         — Echolocation-blind ESP: tracking & closing on enemies while
                        hasSight=False & noiseAge>=4s, plus decoy immunity (noiseIsFake)
  4. resource_exploit — Infinite/reduced stamina drain while sprinting, accelerated
                        ability cooldown decay, and/or airborne levitation (flyhack)
  5. macro_bot        — Robotic periodic jump/action cadence (#Field low variance)
                        and mechanical camera sweeps (Weatherton 2025 / Bruno 2024)
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_loader import _compute_session_derivatives, shortest_angle_diff_deg

CHEAT_FAMILIES: List[str] = [
    "speedhack",
    "aimbot",
    "wallhack",
    "resource_exploit",
    "macro_bot",
]

SEVERITIES: List[str] = ["blatant", "stealth"]

# Base raw tick columns kept before recomputing derivatives
DERIVED_COLS = {
    "dt", "valid_dt", "dpos_xz", "dpos_3d", "pos_speed_xz", "pos_speed_y",
    "vel_discrepancy", "horiz_accel", "d_pitch", "d_yaw", "pitch_rate",
    "yaw_rate", "ang_speed", "ang_accel", "ang_jerk", "enemy_dist",
    "enemy_ang", "abs_enemy_ang", "has_enemy", "enemy_closing_speed",
    "d_abs_enemy_ang", "has_active_noise", "blind_to_enemy",
    "crosshair_on_enemy", "d_stam", "stam_rate", "d_abil_cd",
}


def _select_active_mask(
    n: int,
    rng: np.random.Generator,
    active_fraction: float,
    min_seg_len: int = 80,
    max_seg_len: int = 250,
) -> np.ndarray:
    """Create realistic contiguous cheat-on segments (cheaters toggle cheats on/off)."""
    if active_fraction >= 0.99:
        return np.ones(n, dtype=bool)
    mask = np.zeros(n, dtype=bool)
    target_ticks = int(n * active_fraction)
    attempts = 0
    while mask.sum() < target_ticks and attempts < 40:
        seg_len = int(rng.integers(min_seg_len, min(max_seg_len, max(min_seg_len + 1, n))))
        start = int(rng.integers(0, max(1, n - seg_len + 1)))
        mask[start : start + seg_len] = True
        attempts += 1
    return mask


def _inject_speedhack(df: pd.DataFrame, severity: str, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    dt = np.diff(out["t"].to_numpy(dtype=np.float64), prepend=out["t"].iloc[0] - 0.1)
    dt = np.clip(dt, 0.02, 0.50)

    px = out["px"].to_numpy(dtype=np.float64).copy()
    pz = out["pz"].to_numpy(dtype=np.float64).copy()
    vel = out["vel"].to_numpy(dtype=np.float64).copy()
    dpx = np.diff(px, prepend=px[0])
    dpz = np.diff(pz, prepend=pz[0])

    if severity == "blatant":
        mult = float(rng.uniform(1.45, 1.85))
        active = _select_active_mask(n, rng, active_fraction=0.75, min_seg_len=120, max_seg_len=350)
        # Apply speed boost when moving and healthy
        moving = active & (vel > 1.5) & (out["hpState"].to_numpy() == 0)
        dpx_new = np.where(moving, dpx * mult, dpx)
        dpz_new = np.where(moving, dpz * mult, dpz)
        vel_new = np.where(moving, vel * mult, vel)

        # Occasional micro-teleports (2 to 5 per session)
        n_tp = int(rng.integers(2, 6))
        valid_idx = np.where(moving)[0]
        if len(valid_idx) > 20:
            tp_indices = rng.choice(valid_idx, size=min(n_tp, len(valid_idx)), replace=False)
            for idx in tp_indices:
                angle = float(rng.uniform(0, 2 * np.pi))
                jump_dist = float(rng.uniform(3.5, 8.0))
                dpx_new[idx] += np.cos(angle) * jump_dist
                dpz_new[idx] += np.sin(angle) * jump_dist
    else:
        # Stealth speedhack: subtle 18%-30% boost, mostly while sprinting/chasing
        mult = float(rng.uniform(1.18, 1.30))
        active = _select_active_mask(n, rng, active_fraction=0.55, min_seg_len=80, max_seg_len=220)
        moving = active & (vel > 2.5) & (out["hpState"].to_numpy() == 0)
        # Sometimes memory-only speedhack keeps reported vel slightly damped or fully scaled
        dpx_new = np.where(moving, dpx * mult, dpx)
        dpz_new = np.where(moving, dpz * mult, dpz)
        vel_scale = mult if rng.random() > 0.35 else (1.0 + (mult - 1.0) * 0.4)
        vel_new = np.where(moving, vel * vel_scale, vel)

    out["px"] = (px[0] + np.cumsum(dpx_new)).astype(np.float32)
    out["pz"] = (pz[0] + np.cumsum(dpz_new)).astype(np.float32)
    out["vel"] = vel_new.astype(np.float32)
    return out


def _inject_aimbot(df: pd.DataFrame, severity: str, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    is_hunter = int(out["role"].iloc[0]) == 1
    ang_col = "preyAng" if is_hunter else "threatAng"
    dist_col = "preyDist" if is_hunter else "threatDist"
    enemy_tgt_code = 7 if is_hunter else 6

    ry = out["ry"].to_numpy(dtype=np.float64).copy()
    rx = out["rx"].to_numpy(dtype=np.float64).copy()
    e_ang = out[ang_col].to_numpy(dtype=np.float64).copy()
    e_dist = out[dist_col].to_numpy(dtype=np.float64)
    has_sight = out["hasSight"].to_numpy(dtype=bool)
    tgt_type = out["tgtType"].to_numpy(dtype=np.int16).copy()

    # Enemy present and engageable
    engage_dist = 35.0 if severity == "blatant" else 22.0
    eligible = (e_dist < engage_dist) & (out["hpState"].to_numpy() == 0)
    if severity == "stealth":
        eligible = eligible & has_sight
    else:
        # Blatant aimbot snaps whenever enemy is visible or close
        eligible = eligible & (has_sight | (e_dist < 18.0))

    # Fallback if session had very few sight ticks: use closest enemy windows
    if eligible.sum() < max(40, int(0.08 * n)):
        eligible = (e_dist < 60.0) & (out["hpState"].to_numpy() == 0)

    active = _select_active_mask(
        n, rng,
        active_fraction=0.80 if severity == "blatant" else 0.65,
        min_seg_len=80, max_seg_len=240,
    )
    aim_mask = eligible & active

    if severity == "blatant":
        # Hard snap / lock: instantly pulls yaw onto enemy within +-1.8 deg
        for i in range(1, n):
            if not aim_mask[i]:
                continue
            target_err = float(rng.normal(0.0, 1.2))
            correction = e_ang[i] - target_err
            ry[i] = (ry[i] + correction) % 360.0
            e_ang[i] = target_err
            # Mechanical pitch leveling toward torso
            rx[i] = float((rx[i - 1] * 0.85 + rng.normal(0.0, 0.4)) % 360.0)
            if has_sight[i] and e_dist[i] < 15.0:
                tgt_type[i] = enemy_tgt_code
    else:
        # Stealth Smooth/Slow-Aim: bounded angular correction (max 24 deg/tick = 240 deg/s)
        # with realistic micro-jitter but abnormally steady target tracking
        max_step = float(rng.uniform(16.0, 26.0))
        prev_err = e_ang[0]
        for i in range(1, n):
            if not aim_mask[i]:
                prev_err = e_ang[i]
                continue
            # Smoothly drive angle error toward +-3.5 deg
            desired_err = float(rng.normal(0.0, 2.8))
            err_diff = e_ang[i] - desired_err
            step = np.clip(err_diff * 0.65, -max_step, max_step)
            ry[i] = (ry[i - 1] + step + rng.normal(0.0, 0.6)) % 360.0
            e_ang[i] = np.clip(e_ang[i] - step, -180.0, 180.0)
            # Stabilize pitch artificially during aim-assist
            dp = shortest_angle_diff_deg(np.array([rx[i]]), np.array([rx[i - 1]]))[0]
            rx[i] = (rx[i - 1] + dp * 0.25) % 360.0
            if has_sight[i] and e_dist[i] < 14.0 and abs(e_ang[i]) < 5.0 and rng.random() < 0.70:
                tgt_type[i] = enemy_tgt_code
            prev_err = e_ang[i]

    out["ry"] = ry.astype(np.float32)
    out["rx"] = rx.astype(np.float32)
    out[ang_col] = e_ang.astype(np.float32)
    out["tgtType"] = tgt_type
    return out


def _inject_wallhack(df: pd.DataFrame, severity: str, rng: np.random.Generator) -> pd.DataFrame:
    """
    Echophobia-specific Wallhack / ESP simulator:
    When player is SENSORY BLIND (hasSight=False and noiseAge>=4.0), cheater still
    tracks enemy bearing through walls and closes/evades with unnatural precision,
    and ignores fake decoy noises (noiseIsFake=True).
    """
    out = df.copy()
    n = len(out)
    is_hunter = int(out["role"].iloc[0]) == 1
    ang_col = "preyAng" if is_hunter else "threatAng"
    dist_col = "preyDist" if is_hunter else "threatDist"

    ry = out["ry"].to_numpy(dtype=np.float64).copy()
    e_ang = out[ang_col].to_numpy(dtype=np.float64).copy()
    e_dist = out[dist_col].to_numpy(dtype=np.float64).copy()
    has_sight = out["hasSight"].to_numpy(dtype=bool)
    noise_age = out["noiseAge"].to_numpy(dtype=np.float64)
    noise_fake = out["noiseIsFake"].to_numpy(dtype=bool)

    has_enemy = (e_dist < 900.0) & (out["hpState"].to_numpy() == 0)
    blind = has_enemy & (~has_sight) & (noise_age >= 4.0)
    fake_only = has_enemy & (~has_sight) & (noise_age < 4.0) & noise_fake

    active = _select_active_mask(
        n, rng,
        active_fraction=0.85 if severity == "blatant" else 0.55,
        min_seg_len=100, max_seg_len=300,
    )
    esp_mask = (blind | fake_only) & active

    # If a session has very few blind ticks, expand to all non-sight enemy ticks
    if esp_mask.sum() < max(40, int(0.08 * n)):
        esp_mask = has_enemy & (~has_sight) & active

    if severity == "blatant":
        # Strong wall tracking: keeps enemy centered within +-9 deg even through walls
        # and steadily closes distance (Hunter) or pre-aims/monitors Hunter (Runner)
        pull_strength = float(rng.uniform(0.65, 0.85))
        jitter_sd = 5.5
        closing_bias = 0.28 if is_hunter else 0.14  # m per tick (2.8 or 1.4 m/s extra closing/positioning)
    else:
        # Stealth ESP: peeks through walls smoothly without sudden snaps, keeping enemy
        # within +-20 deg during blind segments and subtly improving pathing
        pull_strength = float(rng.uniform(0.35, 0.52))
        jitter_sd = 12.0
        closing_bias = 0.13 if is_hunter else 0.06

    cum_dist_shift = 0.0
    for i in range(1, n):
        if not esp_mask[i]:
            cum_dist_shift *= 0.92
            continue
        target_ang = float(rng.normal(0.0, jitter_sd))
        # Smooth camera turn toward enemy behind wall (staying within human yaw speed!)
        max_turn = 25.0 if severity == "blatant" else 14.0
        desired_turn = (e_ang[i] - target_ang) * pull_strength
        turn = float(np.clip(desired_turn, -max_turn, max_turn))
        ry[i] = (ry[i - 1] + turn + rng.normal(0.0, 1.0)) % 360.0
        e_ang[i] = float(np.clip(e_ang[i] - turn, -180.0, 180.0))

        # Consistent distance closing (Hunter stalking through walls) or keeping tabs
        if is_hunter and e_dist[i] > 4.0:
            cum_dist_shift = min(cum_dist_shift + closing_bias, e_dist[i] - 3.5)
            e_dist[i] = max(2.5, e_dist[i] - cum_dist_shift * 0.25)
        elif (not is_hunter) and e_dist[i] < 55.0:
            # Runner with wallhack maintains safer distance when blind
            e_dist[i] = min(85.0, e_dist[i] + closing_bias * 1.2)

    out["ry"] = ry.astype(np.float32)
    out[ang_col] = e_ang.astype(np.float32)
    out[dist_col] = e_dist.astype(np.float32)
    return out


def _inject_resource_exploit(df: pd.DataFrame, severity: str, rng: np.random.Generator) -> pd.DataFrame:
    """
    Resource / Stat / Flyhack exploit simulator:
    - Infinite or reduced stamina drain while sprinting
    - Accelerated ability cooldown recovery
    - Optional fly/hover anomaly (blatant)
    """
    out = df.copy()
    n = len(out)
    stam = out["stam"].to_numpy(dtype=np.float64).copy()
    sprint = out["sprint"].to_numpy(dtype=bool).copy()
    vel = out["vel"].to_numpy(dtype=np.float64).copy()
    abil_cd = out["abilCd"].to_numpy(dtype=np.float64).copy()
    ground = out["ground"].to_numpy(dtype=bool).copy()
    ground_dist = out["groundDist"].to_numpy(dtype=np.float64).copy()
    vel_y = out["velY"].to_numpy(dtype=np.float64).copy()
    py = out["py"].to_numpy(dtype=np.float64).copy()

    active = _select_active_mask(
        n, rng,
        active_fraction=0.85 if severity == "blatant" else 0.65,
        min_seg_len=100, max_seg_len=300,
    )

    if severity == "blatant":
        # 1. Infinite stamina while sprinting (and sprint more frequently)
        moving_active = active & (vel > 2.5) & (out["hpState"].to_numpy() == 0)
        sprint = np.where(moving_active, True, sprint)
        vel = np.where(moving_active & (vel < 5.8), 6.0, vel)
        stam = np.where(active, np.clip(98.5 + rng.normal(0.0, 0.8, size=n), 95.0, 100.0), stam)

        # 2. Cooldown hack: decay 2.8x-4.5x faster
        cd_mult = float(rng.uniform(2.8, 4.5))
        for i in range(1, n):
            if active[i] and abil_cd[i] > 0.2 and abil_cd[i - 1] > 0.2:
                if abil_cd[i] < abil_cd[i - 1]:
                    abil_cd[i] = max(0.0, abil_cd[i - 1] - 0.1 * cd_mult)

        # 3. Intermittent Fly/Hover glitch (in ~35% of blatant resource exploits)
        if rng.random() < 0.45:
            fly_mask = _select_active_mask(n, rng, active_fraction=0.20, min_seg_len=30, max_seg_len=90)
            ground = np.where(fly_mask, False, ground)
            hover_h = float(rng.uniform(2.5, 5.5))
            ground_dist = np.where(fly_mask, hover_h + rng.normal(0.0, 0.1, size=n), ground_dist)
            vel_y = np.where(fly_mask, rng.normal(0.0, 0.08, size=n), vel_y)
            py = np.where(fly_mask, py + hover_h, py)
    else:
        # Stealth resource exploit: 60-75% reduced stamina drain + 1.45x-1.75x faster cooldown
        drain_factor = float(rng.uniform(0.25, 0.42))  # ~ -4.5 to -6.3 /s instead of -15/s
        cd_mult = float(rng.uniform(1.45, 1.80))
        cur_stam = stam[0]
        for i in range(1, n):
            if not active[i]:
                cur_stam = stam[i]
                continue
            if sprint[i] and vel[i] > 3.5:
                cur_stam = max(0.0, cur_stam - 1.5 * drain_factor)
            else:
                cur_stam = min(100.0, cur_stam + 1.15)
            stam[i] = cur_stam

            if abil_cd[i] > 0.2 and abil_cd[i - 1] > 0.2 and abil_cd[i] < abil_cd[i - 1]:
                abil_cd[i] = max(0.0, abil_cd[i - 1] - 0.1 * cd_mult)

    out["stam"] = stam.astype(np.float32)
    out["sprint"] = sprint
    out["vel"] = vel.astype(np.float32)
    out["abilCd"] = abil_cd.astype(np.float32)
    out["ground"] = ground
    out["groundDist"] = ground_dist.astype(np.float32)
    out["velY"] = vel_y.astype(np.float32)
    out["py"] = py.astype(np.float32)
    return out


def _inject_macro_bot(df: pd.DataFrame, severity: str, rng: np.random.Generator) -> pd.DataFrame:
    """
    Tool-Assisted Macro / Visual Bot simulator (Weatherton 2025 & Bruno 2024):
    - Unnaturally consistent input hold durations (#Field) and periodic cadence
      (bunnyhop macro, auto-stamina cycling, 1-tick robotic action taps)
    - Mechanically smooth / constant-velocity camera sweeps (abnormally low angular jerk)
    """
    out = df.copy()
    n = len(out)
    jump = out["jump"].to_numpy(dtype=bool).copy()
    sprint = out["sprint"].to_numpy(dtype=bool).copy()
    act = out["act"].to_numpy(dtype=bool).copy()
    ry = out["ry"].to_numpy(dtype=np.float64).copy()
    rx = out["rx"].to_numpy(dtype=np.float64).copy()
    vel = out["vel"].to_numpy(dtype=np.float64)

    active = _select_active_mask(
        n, rng,
        active_fraction=0.80 if severity == "blatant" else 0.60,
        min_seg_len=100, max_seg_len=300,
    )

    if severity == "blatant":
        # 1. Exact-cadence BunnyHop / auto-jump macro (period 5-7 ticks, hold exactly 1 tick)
        period = int(rng.integers(5, 8))
        idx = np.arange(n)
        bhop_on = active & (vel > 2.0) & ((idx % period) == 0)
        jump = np.where(active & (vel > 2.0), bhop_on, jump)

        # 2. Robotic sprint-cycling macro (exact 12 ticks on, 8 ticks off)
        s_on = ((idx % 20) < 12)
        sprint = np.where(active & (vel > 1.5), s_on, sprint)

        # 3. Auto-action spam (exact 1-tick pulses every 9 ticks)
        act_on = ((idx % 9) == 0)
        act = np.where(active, act_on, act)

        # 4. Robotic constant-step camera turns (quantized yaw rate, zero micro-jitter)
        for i in range(1, n):
            if not active[i]:
                continue
            dy = shortest_angle_diff_deg(np.array([ry[i]]), np.array([ry[i - 1]]))[0]
            # Quantize to rigid bot turning increments (0, +-8 deg/tick)
            q_dy = np.round(dy / 8.0) * 8.0
            ry[i] = (ry[i - 1] + q_dy) % 360.0
            rx[i] = rx[i - 1]  # Bot keeps pitch completely flat
    else:
        # Stealth human-mimicking bot: slight +-1 tick jitter on periodic sprint/jump macros
        # and overly uniform 1-2 tick holds with dampened pitch variance
        t_ptr = 0
        while t_ptr < n:
            if not active[t_ptr] or vel[t_ptr] <= 1.5:
                t_ptr += 1
                continue
            # Semi-periodic jump with tiny jitter (period 7-9 ticks, hold 1 tick)
            step = int(rng.integers(7, 10))
            jump[t_ptr : min(n, t_ptr + step)] = False
            jump[t_ptr] = True
            t_ptr += step

        # Mechanical stamina-optimal sprint toggling (14-16 ticks on, 9-11 ticks off)
        t_ptr = 0
        while t_ptr < n:
            if not active[t_ptr]:
                t_ptr += 1
                continue
            on_len = int(rng.integers(14, 17))
            off_len = int(rng.integers(9, 12))
            sprint[t_ptr : min(n, t_ptr + on_len)] = True
            sprint[min(n, t_ptr + on_len) : min(n, t_ptr + on_len + off_len)] = False
            t_ptr += on_len + off_len

        # Unnaturally low pitch variation & smoothed yaw turns
        for i in range(1, n):
            if not active[i]:
                continue
            dp = shortest_angle_diff_deg(np.array([rx[i]]), np.array([rx[i - 1]]))[0]
            rx[i] = (rx[i - 1] + dp * 0.15) % 360.0

    out["jump"] = jump
    out["sprint"] = sprint
    out["act"] = act
    out["ry"] = ry.astype(np.float32)
    out["rx"] = rx.astype(np.float32)
    return out


INJECTORS = {
    "speedhack": _inject_speedhack,
    "aimbot": _inject_aimbot,
    "wallhack": _inject_wallhack,
    "resource_exploit": _inject_resource_exploit,
    "macro_bot": _inject_macro_bot,
}


def simulate_cheat_session(
    session_ticks: pd.DataFrame,
    cheat_family: str,
    severity: str,
    cfg: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """
    Generate a physics-consistent cheated copy of a single legitimate session.

    Recomputes all derived features via `_compute_session_derivatives` so
    cheated ticks pass through the exact same pipeline as clean ticks.
    """
    if cheat_family not in INJECTORS:
        raise ValueError(f"Unknown cheat_family: {cheat_family}")
    if severity not in SEVERITIES:
        raise ValueError(f"Unknown severity: {severity}")

    rng = np.random.default_rng(seed)
    base_cols = [c for c in session_ticks.columns if c not in DERIVED_COLS]
    base_df = session_ticks[base_cols].reset_index(drop=True).copy()

    perturbed = INJECTORS[cheat_family](base_df, severity=severity, rng=rng)
    enriched = _compute_session_derivatives(perturbed, cfg)

    orig_sid = str(session_ticks["session_id"].iloc[0])
    enriched["base_session_id"] = orig_sid
    enriched["session_id"] = f"{orig_sid}__{cheat_family}_{severity}"
    enriched["label_binary"] = np.int8(1)
    enriched["cheat_family"] = cheat_family
    enriched["severity"] = severity
    return enriched
