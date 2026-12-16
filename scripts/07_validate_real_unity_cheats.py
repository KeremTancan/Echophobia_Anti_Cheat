"""
Phase 5 — Zero-Shot Real Unity Cheat Validation Pipeline.

Once real live-recorded cheat sessions are captured in Unity (CodeName_Echo) using
`CheatTestHarness.cs` and saved to `data/real_cheat_sessions/*.json`, run this script
to evaluate the ALREADY-TRAINED Unity Sentis ONNX model (`echophobia_hybrid_anticheat.onnx`)
ZERO-SHOT (without any retraining!) on real in-engine cheat recordings!

Usage:
    .venv/Scripts/python.exe scripts/07_validate_real_unity_cheats.py --input-dir data/real_cheat_sessions
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config
from src.data_loader import _compute_session_derivatives
from src.feature_engineering import ALL_FEATURES, extract_session_windows


def load_single_json_session(fpath: str, cfg: dict) -> pd.DataFrame:
    with open(fpath, "r", encoding="utf-8-sig") as fp:
        data = json.load(fp)
    ticks = data.get("ticks", [])
    if not ticks:
        raise ValueError(f"No ticks in {fpath}")
    tdf = pd.DataFrame(ticks)
    if "rays" in tdf.columns:
        rays_mat = np.array(
            [r if isinstance(r, list) and len(r) == 5 else [10.0] * 5 for r in tdf["rays"]],
            dtype=np.float32,
        )
        for i in range(5):
            tdf[f"ray_{i}"] = rays_mat[:, i]
        tdf = tdf.drop(columns=["rays"])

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
    for fc in [c for c in tdf.columns if c not in bool_cols and c not in int_cols]:
        tdf[fc] = pd.to_numeric(tdf[fc], errors="coerce").astype(np.float32)

    tdf["session_id"] = str(data.get("sessionId") or Path(fpath).stem)
    tdf["player_guid"] = str(data.get("playerGuid") or "unity_live_test")
    tdf["tick_idx"] = np.arange(len(tdf), dtype=np.int32)
    return _compute_session_derivatives(tdf, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot validation of real Unity cheat JSON recordings.")
    parser.add_argument(
        "--input-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "real_cheat_sessions"),
        help="Directory containing live Unity telemetry JSON sessions recorded with CheatTestHarness.",
    )
    args = parser.parse_args()

    cfg = load_config()
    models_dir = Path(cfg["paths"]["models_dir"])
    onnx_path = models_dir / "echophobia_hybrid_anticheat.onnx"
    contract_path = models_dir / "feature_contract.json"

    with open(contract_path, "r", encoding="utf-8") as fp:
        contract = json.load(fp)

    files = sorted(glob.glob(str(Path(args.input_dir) / "**" / "*.json"), recursive=True))
    if not files:
        print(f"[INFO] No JSON files found in: {args.input_dir}")
        print("       Record real cheat sessions in Unity using CheatTestHarness.cs, copy them there, and re-run!")
        return

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    class_names = contract["class_names"]
    flag_thr = float(contract["recommended_thresholds"]["session_flag_threshold_strict_1pct_fpr"])
    topk_frac = float(contract["recommended_thresholds"]["session_topk_fraction"])

    print(f"Loaded ONNX model: {onnx_path.name} (Strict Session Flag Threshold = {flag_thr:.4f})")
    print("-" * 105)
    print(f"{'Session File':38s} | {'Win':>3s} | {'CM%':>6s} | {'PM%':>6s} | {'OC%':>6s} | {'Decision':10s} | {'Top Diagnosis'}")
    print("-" * 105)

    rows = []
    for fpath in files:
        tdf = load_single_json_session(fpath, cfg)
        wdf = extract_session_windows(tdf, window_sec=30, stride_ratio=0.5, sampling_hz=10.0)
        if len(wdf) == 0:
            print(f"{Path(fpath).name:38s} |  0  | [Session < 30s — skipped]")
            continue

        X = wdf[ALL_FEATURES].to_numpy(dtype=np.float32)
        cm_p, pm_p, oc_p, mc_p = sess.run(None, {"window_features": X})
        cm_s = cm_p.squeeze(1)
        pm_s = pm_p.squeeze(1)
        oc_s = oc_p.squeeze(1)

        k = max(1, int(np.ceil(len(oc_s) * topk_frac)))
        cm_top = float(np.sort(cm_s)[-k:].mean())
        pm_top = float(np.sort(pm_s)[-k:].mean())
        oc_top = float(np.sort(oc_s)[-k:].mean())

        mc_mean = mc_p.mean(axis=0)
        # Most probable cheat family (excluding normal if flagged)
        cheat_idx = int(np.argmax(mc_mean[1:]) + 1)
        top_diag = f"{class_names[cheat_idx]} ({mc_mean[cheat_idx]*100:.1f}%)"
        decision = "CHEAT FLAG" if oc_top >= flag_thr else "CLEAN"

        print(
            f"{Path(fpath).name:38s} | {len(wdf):3d} | {cm_top*100:5.1f}% | {pm_top*100:5.1f}% | "
            f"{oc_top*100:5.1f}% | {decision:10s} | {top_diag}"
        )
        rows.append({
            "file": Path(fpath).name,
            "n_windows": len(wdf),
            "cm_topk": cm_top,
            "pm_topk": pm_top,
            "oc_topk": oc_top,
            "decision": decision,
            "predicted_cheat_family": class_names[cheat_idx],
            "predicted_family_prob": float(mc_mean[cheat_idx]),
        })

    out_path = Path(cfg["paths"]["reports_dir"]) / "phase5_real_unity_zeroshot_validation.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2, ensure_ascii=False)
    print("-" * 105)
    print(f"[DONE] Saved zero-shot validation results to {out_path}")


if __name__ == "__main__":
    main()
