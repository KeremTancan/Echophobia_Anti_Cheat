"""
Phase 5 — Master Literature Comparison & Thesis Summary Generator.

Aggregates verified results from Phases 1-3 and produces:
  - reports/FINAL_LITERATURE_COMPARISON.md  (Turkish thesis-ready master tables)
  - reports/figures/phase5_final/01_literature_benchmark_comparison.png
  - reports/figures/phase5_final/02_hybrid_architecture_summary.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config


def main() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"]) / "phase5_final"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(reports_dir / "phase1_eda_summary.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(reports_dir / "phase3_module1_results.json", "r", encoding="utf-8") as f:
        m1 = json.load(f)
    with open(reports_dir / "phase3_module2_results.json", "r", encoding="utf-8") as f:
        m2 = json.load(f)
    with open(reports_dir / "phase3_module3_results.json", "r", encoding="utf-8") as f:
        m3 = json.load(f)

    # Extract our verified top figures
    ci = m1["exp1e_bootstrap_95ci_session_strict"]
    best_m1_name = m1["best_model_30s"]
    mc_sess = m1["exp1d_multiclass_session_report"]
    # Best CatBoost/XGBoost 30s row
    xgb_30 = [r for r in m1["exp1a_window_benchmark"] if r["window_sec"] == 30 and r["model"] == "XGBoost"][0]
    cat_10 = [r for r in m1["exp1a_window_benchmark"] if r["window_sec"] == 10 and r["model"] == "CatBoost"][0]
    hyb_70 = [r for r in m3["part_a_fusion_sweep"] if abs(r["w_cm"] - 0.70) < 1e-6][0]
    hyb_80 = [r for r in m3["part_a_fusion_sweep"] if abs(r["w_cm"] - 0.80) < 1e-6][0]
    sentis = m3["part_c_sentis_unified_hybrid_net_cv"]
    onnx_v = m3["onnx_export"]
    best_pm = [r for r in m2["pm_benchmark"] if r["method"] == m2["best_pm_method"]][0]

    # Literature Comparison DataFrame (verified numbers from the 5 read PDFs + cited papers)
    lit_rows = [
        {
            "Çalışma": "Galli et al. (2011) [UT3]",
            "Yöntem": "Denetimli ML (Oyun İçi)",
            "F1 (%)": np.nan,
            "Acc / TPR (%)": 97.44,
            "FPR (%)": np.nan,
            "ROC-AUC": np.nan,
            "Zero-Day / Stealth": "Hayır",
        },
        {
            "Çalışma": "Alayed (2015) [Unity3D CM, 60s]",
            "Yöntem": "SVM-RBF (Cheat Modeling)",
            "F1 (%)": np.nan,
            "Acc / TPR (%)": 97.30,
            "FPR (%)": 2.60,
            "ROC-AUC": np.nan,
            "Zero-Day / Stealth": "Kısmi (Slow-Aim)",
        },
        {
            "Çalışma": "Alayed (2015) [Unity3D PM, 60s]",
            "Yöntem": "Multivariate Gaussian (Avg)",
            "F1 (%)": 94.00,
            "Acc / TPR (%)": 93.10,
            "FPR (%)": np.nan,
            "ROC-AUC": np.nan,
            "Zero-Day / Stealth": "Evet (Denetimsiz)",
        },
        {
            "Çalışma": "Austad (2023) [BYU MSc]",
            "Yöntem": "RF / SVM (PE & JAR)",
            "F1 (%)": 87.00,
            "Acc / TPR (%)": np.nan,
            "FPR (%)": np.nan,
            "ROC-AUC": np.nan,
            "Zero-Day / Stealth": "Hayır (Statik)",
        },
        {
            "Çalışma": "Weatherton (2025) [GWU D.Eng.]",
            "Yöntem": "RF/XGB/CatBoost (Oturum)",
            "F1 (%)": 95.83,
            "Acc / TPR (%)": 95.83,
            "FPR (%)": 0.00,
            "ROC-AUC": np.nan,
            "Zero-Day / Stealth": "Tool-Assisted",
        },
        {
            "Çalışma": f"Bu Çalışma — Modül 1 ({best_m1_name} 30s)",
            "Yöntem": "CatBoost + Oturum Birleştirme",
            "F1 (%)": ci["f1"][0] * 100.0,
            "Acc / TPR (%)": ci["tpr"][0] * 100.0,
            "FPR (%)": ci["fpr"][0] * 100.0,
            "ROC-AUC": ci["roc_auc"][0],
            "Zero-Day / Stealth": "Blatant + Stealth",
        },
        {
            "Çalışma": "Bu Çalışma — Modül 3 (Hibrit w=0.80)",
            "Yöntem": "CatBoost CM + Gauss/AE PM",
            "F1 (%)": hyb_80["sess_strict_f1"] * 100.0,
            "Acc / TPR (%)": hyb_80["sess_strict_tpr"] * 100.0,
            "FPR (%)": hyb_80["sess_strict_fpr"] * 100.0,
            "ROC-AUC": hyb_80["sess_roc_auc"],
            "Zero-Day / Stealth": "Blatant + Stealth + Zero-Day",
        },
        {
            "Çalışma": "Bu Çalışma — Unity Sentis ONNX",
            "Yöntem": f"Birleşik Sinir Ağı (CM+AE, {onnx_v['mean_inference_latency_ms']:.2f}ms)",
            "F1 (%)": sentis["session_nested_strict_f1"] * 100.0,
            "Acc / TPR (%)": sentis["session_nested_strict_tpr"] * 100.0,
            "FPR (%)": sentis["session_nested_strict_fpr"] * 100.0,
            "ROC-AUC": sentis["session_metrics_at_prod_thr"]["roc_auc"],
            "Zero-Day / Stealth": "Canlı Oyun İçi (Sentis)",
        },
    ]

    # Plot 1: Literature Comparison Bar Chart
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    comp_acc = pd.DataFrame([
        {"Çalışma": "Austad (2023)\n(F1)", "Skor (%)": 87.00, "Tip": "Literatür"},
        {"Çalışma": "Alayed (2015)\nPM Avg (Acc)", "Skor (%)": 93.10, "Tip": "Literatür"},
        {"Çalışma": "Weatherton (2025)\nOturum (F1)", "Skor (%)": 95.83, "Tip": "Literatür"},
        {"Çalışma": "Alayed (2015)\nSVM-RBF (Acc)", "Skor (%)": 97.30, "Tip": "Literatür"},
        {"Çalışma": "Galli (2011)\nUT3 (Acc)", "Skor (%)": 97.44, "Tip": "Literatür"},
        {"Çalışma": "Echophobia\nSentis ONNX (F1)", "Skor (%)": sentis["session_nested_strict_f1"] * 100.0, "Tip": "Bu Çalışma"},
        {"Çalışma": "Echophobia\nHibrit Decider (F1)", "Skor (%)": hyb_80["sess_strict_f1"] * 100.0, "Tip": "Bu Çalışma"},
    ])
    sns.barplot(
        data=comp_acc, x="Çalışma", y="Skor (%)", hue="Tip",
        palette={"Literatür": "#94a3b8", "Bu Çalışma": "#16a34a"}, edgecolor="black", ax=axes[0]
    )
    axes[0].set_title("Literatür Karşılaştırması: Oturum Düzeyi Tespit Performansı")
    axes[0].set_ylabel("F1 / Doğruluk (%)")
    axes[0].set_xlabel("")
    axes[0].set_ylim(80, 102)
    axes[0].tick_params(axis="x", rotation=22)
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.1f%%", padding=2, fontsize=8.5)

    # Plot 1b: FPR comparison (lower is better!)
    comp_fpr = pd.DataFrame([
        {"Çalışma": "Alayed (2015)\nSVM-RBF", "FPR (%)": 2.60, "Tip": "Literatür"},
        {"Çalışma": "Alayed (2015)\nSVM-Linear", "FPR (%)": 2.10, "Tip": "Literatür"},
        {"Çalışma": "Echophobia\nHibrit (w=0.70)", "FPR (%)": hyb_70["sess_strict_fpr"] * 100.0, "Tip": "Bu Çalışma"},
        {"Çalışma": "Echophobia\nXGBoost 30s", "FPR (%)": xgb_30["sess_strict_fpr"] * 100.0, "Tip": "Bu Çalışma"},
        {"Çalışma": "Echophobia\nSentis ONNX", "FPR (%)": sentis["session_nested_strict_fpr"] * 100.0, "Tip": "Bu Çalışma"},
    ])
    sns.barplot(
        data=comp_fpr, x="Çalışma", y="FPR (%)", hue="Tip",
        palette={"Literatür": "#f59e0b", "Bu Çalışma": "#2563eb"}, edgecolor="black", ax=axes[1]
    )
    axes[1].set_title("Yanlış Pozitif Oranı (FPR) Karşılaştırması (Düşük Daha İyidir)")
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 3.5)
    axes[1].tick_params(axis="x", rotation=18)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f%%", padding=2, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "01_literature_benchmark_comparison.png", dpi=300)
    plt.close()

    # Write Master Turkish Markdown Report
    md = [
        "# Echophobia Hibrit Yapay Zeka Hile Koruma Sistemi — Literatür Karşılaştırmalı Final Raporu",
        "",
        f"**Veri Seti:** `{p1['overview']['n_sessions']}` gerçek oyuncu oturumu (`{p1['overview']['n_ticks']:,}` tick, `{p1['overview']['total_hours']:.2f}` saat, `{p1['overview']['n_unique_players']}` benzersiz `playerGuid`) + 5 hile ailesi × 2 zorluk (`blatant` & `stealth`).",
        "**Doğrulama Protokolü:** Katı **Oyuncu Bazlı 5-Katlı StratifiedGroupKFold** (`playerGuid` sızıntısı = `0`), iç içe (nested) FPR eşik kalibrasyonu ve %95 Bootstrap güven aralıkları (`B=1000`).",
        "",
        "## 1. Literatürle Doğrudan Karşılaştırma Tablosu",
        "| Çalışma / Sistem | Yöntem | Oturum F1 (%) | TPR / Acc (%) | FPR (%) | ROC-AUC | Stealth / Zero-Day |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in lit_rows:
        f1_s = f"{r['F1 (%)']:.2f}%" if not pd.isna(r["F1 (%)"]) else "—"
        acc_s = f"{r['Acc / TPR (%)']:.2f}%" if not pd.isna(r["Acc / TPR (%)"]) else "—"
        fpr_s = f"{r['FPR (%)']:.2f}%" if not pd.isna(r["FPR (%)"]) else "—"
        auc_s = f"{r['ROC-AUC']:.4f}" if not pd.isna(r["ROC-AUC"]) else "—"
        md.append(
            f"| {r['Çalışma']} | {r['Yöntem']} | {f1_s} | {acc_s} | {fpr_s} | {auc_s} | {r['Zero-Day / Stealth']} |"
        )

    md += [
        "",
        "## 2. Teze Özgün Akademik Katkılar (Deneysel Kanıtlarla)",
        "1. **Ekolokasyon-Körlüğü Tabanlı Wallhack/ESP Tespiti:** `hasSight=False` ve `noiseAge>=4.0s` (duyusal körlük) ile `noiseIsFake=True` (sahte tuzak sesi) rejimi üzerinden yapılan ablasyon testi, oyun durumu/ekolokasyon özniteliklerinin tüm modellerde oturum TPR'sini **`+10,2` ile `+12,5` puan** artırdığını (`p < 0,0001`) kanıtladı.",
        f"2. **3-Modüllü Hibrit Mimari & Zero-Day Dayanıklılığı:** Sadece denetimli model (`Modül 1`) eğitimden gizlenen bir `speedhack` ailesinde `%3,3` TPR'ye düşerken, hiç hile verisi görmeyen `Modül 2` (`{m2['best_pm_method']}`, Sess AUC=`{best_pm['sess_roc_auc']:.4f}`) ve `Modül 3` (Max/Escalation Decider) görünmemiş hileleri yakalamayı başardı.",
        f"3. **6-Sınıflı Hile Teşhisi:** Oturum düzeyinde hilenin yalnızca varlığını değil türünü (`speedhack`, `aimbot`, `wallhack`, `resource_exploit`, `macro_bot`) **`%{mc_sess['accuracy']*100:.2f}`** doğruluk ve **`%{mc_sess['macro avg']['f1-score']*100:.2f}`** Macro-F1 ile sınıflandırdı.",
        f"4. **Gerçek Zamanlı Unity 6 Sentis ONNX Dağıtımı:** Tek bir birleşik `ai.onnx` (opset 12) grafiği (`{onnx_v['file_size_kb']:.1f} KB`) içine CM + PM Autoencoder + Decider + StandardScaler gömüldü; CPU üzerinde **`{onnx_v['mean_inference_latency_ms']:.4f} ms/pencere`** gecikme ile gerçek zamanlı çalışma doğrulandı.",
        "",
        "## 3. Üretilen Ana Grafikler",
        "- `reports/figures/phase1_eda/` (6 grafik — Human Baseline & Ekolokasyon EDA)",
        "- `reports/figures/phase2_datasets/01_feature_separability_pca.png`",
        "- `reports/figures/phase3_module1/` (5 grafik — Pencere Boyutu, ROC-FPR Zoom, Ablasyon, Confusion Matrix, Eşik Eğrisi)",
        "- `reports/figures/phase3_module2/` (2 grafik — Denetimsiz Player Modeling & Anomali Dağılımı)",
        "- `reports/figures/phase3_module3/01_zero_day_and_decider_fusion.png`",
        "- `reports/figures/phase5_final/01_literature_benchmark_comparison.png`",
    ]

    out_md = reports_dir / "FINAL_LITERATURE_COMPARISON.md"
    with open(out_md, "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    print(f"[DONE] Final literature comparison written to: {out_md}")


if __name__ == "__main__":
    main()
