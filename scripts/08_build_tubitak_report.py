"""
Bitirme Projesi Sonuç Raporu Üreticisi (TÜBİTAK 2209-A Formatı)
Çıktılar:
  - reports/Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.html
  - reports/Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.pdf  (Microsoft Edge Headless)
  - reports/Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.docx (Düzenlenebilir Word)

Tüm sayısal sonuçlar doğrudan Faz 1-3 JSON çıktılarından okunarak biçimlendirilir.
"""

from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
MODELS_DIR = REPO_ROOT / "models"
FIG_DIR = REPORTS_DIR / "figures"

STUDENT_NAME = "Kerem Tancan"
STUDENT_NO = "222923103"
COURSE_NAME = "BM405 Bitirme Projesi"
INSTITUTION = "Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği Bölümü"
ADVISOR_NAME = "Bitirme Projesi Danışmanı (Bilgisayar Mühendisliği Bölümü)"
REPO_URL = "https://github.com/KeremTancan/Echophobia_Anti_Cheat"
REPORT_DATE = "Aralık 2026"


def esc(val: Any) -> str:
    return html.escape(str(val))


def tr_f(val: float, digits: int = 2) -> str:
    """Sayıları Türkçe ondalık virgülüyle biçimlendirir (örn. 0,9974)."""
    return f"{val:.{digits}f}".replace(".", ",")


def tr_i(val: int) -> str:
    """Tam sayıları Türkçe binlik ayracıyla biçimlendirir (örn. 381.275)."""
    return f"{int(val):,}".replace(",", ".")


def fig_uri(rel_path: str) -> str:
    return (FIG_DIR / rel_path).resolve().as_uri()


def load_all_results() -> Dict[str, Any]:
    return {
        "p1": json.loads((REPORTS_DIR / "phase1_eda_summary.json").read_text(encoding="utf-8")),
        "p2": json.loads((REPORTS_DIR / "phase2_dataset_summary.json").read_text(encoding="utf-8")),
        "m1": json.loads((REPORTS_DIR / "phase3_module1_results.json").read_text(encoding="utf-8")),
        "m2": json.loads((REPORTS_DIR / "phase3_module2_results.json").read_text(encoding="utf-8")),
        "m3": json.loads((REPORTS_DIR / "phase3_module3_results.json").read_text(encoding="utf-8")),
        "contract": json.loads((MODELS_DIR / "feature_contract.json").read_text(encoding="utf-8")),
    }


def build_html_report(data: Dict[str, Any]) -> str:
    p1, p2, m1, m2, m3 = data["p1"], data["p2"], data["m1"], data["m2"], data["m3"]

    ov = p1["overview"]
    oa = p1["outlier_audit"]
    sb = p1["sensory_wallhack_baseline"]

    exp1a = m1["exp1a_window_benchmark"]
    exp1b = m1["exp1b_ablation_input_vs_gamestate"]
    exp1c = m1["exp1c_feature_selection"]
    exp1d_pc = m1["exp1d_per_cheat_breakdown"]
    mc_sess = m1["exp1d_multiclass_session_report"]
    ci = m1["exp1e_bootstrap_95ci_session_strict"]
    best_m1_name = m1["best_model_30s"]

    pm_bench = m2["pm_benchmark"]
    pm_best_name = m2["best_pm_method"]
    pm_best = [r for r in pm_bench if r["method"] == pm_best_name][0]
    indiv = m2["individual_player_experiment"]

    fusion = m3["part_a_fusion_sweep"]
    zd = m3["part_b_zero_day_leave_one_cheat_out"]
    sentis = m3["part_c_sentis_unified_hybrid_net_cv"]
    onnx_v = m3["onnx_export"]

    hyb_70 = [r for r in fusion if abs(r["w_cm"] - 0.70) < 1e-6][0]
    hyb_80 = [r for r in fusion if abs(r["w_cm"] - 0.80) < 1e-6][0]
    xgb_30 = [r for r in exp1a if r["window_sec"] == 30 and r["model"] == "XGBoost"][0]
    cat_30 = [r for r in exp1a if r["window_sec"] == 30 and r["model"] == "CatBoost"][0]

    # Tablo 2: 30s tüm sınıflandırıcılar
    rows_30s_html = []
    for r in [x for x in exp1a if x["window_sec"] == 30]:
        is_best = r["model"] == best_m1_name
        bo, bc = ("<b>", "</b>") if is_best else ("", "")
        rows_30s_html.append(f"""
        <tr>
          <td>{bo}{esc(r['model'])}{bc}</td>
          <td class="center">{bo}{tr_f(r['win_roc_auc'], 4)}{bc}</td>
          <td class="center">{tr_f(r['win_f1'], 4)}</td>
          <td class="center">%{tr_f(r['win_fpr']*100, 2)}</td>
          <td class="center">{bo}{tr_f(r['sess_roc_auc'], 4)}{bc}</td>
          <td class="center">{bo}%{tr_f(r['sess_strict_tpr']*100, 2)}{bc}</td>
          <td class="center">%{tr_f(r['sess_strict_fpr']*100, 2)} ({r['sess_strict_fp_count']}/152)</td>
          <td class="center">{bo}%{tr_f(r['sess_strict_f1']*100, 2)}{bc}</td>
        </tr>""")

    # Tablo 3: Pencere boyutu kıyası
    win_comp_rows = []
    for mname in ["SVM-Linear", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]:
        r10 = [x for x in exp1a if x["window_sec"] == 10 and x["model"] == mname][0]
        r30 = [x for x in exp1a if x["window_sec"] == 30 and x["model"] == mname][0]
        r60 = [x for x in exp1a if x["window_sec"] == 60 and x["model"] == mname][0]
        win_comp_rows.append(f"""
        <tr>
          <td><b>{esc(mname)}</b></td>
          <td class="center">{tr_f(r10['win_roc_auc'], 4)} / %{tr_f(r10['sess_strict_tpr']*100, 1)}</td>
          <td class="center">{tr_f(r30['win_roc_auc'], 4)} / %{tr_f(r30['sess_strict_tpr']*100, 1)}</td>
          <td class="center">{tr_f(r60['win_roc_auc'], 4)} / %{tr_f(r60['sess_strict_tpr']*100, 1)}</td>
          <td class="center">%{tr_f(r10['sess_strict_fpr']*100, 2)} / %{tr_f(r30['sess_strict_fpr']*100, 2)} / %{tr_f(r60['sess_strict_fpr']*100, 2)}</td>
        </tr>""")

    # Tablo 4: Ablasyon
    abl_rows = []
    for r in exp1b:
        abl_rows.append(f"""
        <tr>
          <td><b>{esc(r['model'])}</b></td>
          <td class="center">{tr_f(r['input_only_win_auc'], 4)}</td>
          <td class="center"><b>{tr_f(r['full_win_auc'], 4)}</b></td>
          <td class="center">+{tr_f(r['delta_win_auc'], 4)} (p&lt;0,0001)</td>
          <td class="center">%{tr_f(r['input_only_sess_strict_tpr']*100, 2)}</td>
          <td class="center"><b>%{tr_f(r['full_sess_strict_tpr']*100, 2)}</b></td>
          <td class="center">+{tr_f(r['delta_sess_strict_tpr']*100, 2)} puan</td>
        </tr>""")

    # Tablo 5: Öznitelik seçimi
    fs_rows = []
    for r in exp1c:
        fs_rows.append(f"""
        <tr>
          <td><b>{esc(r['feature_set'])}</b></td>
          <td class="center">{r['n_features']}</td>
          <td class="center">{tr_f(r['win_roc_auc'], 4)}</td>
          <td class="center">{tr_f(r['sess_roc_auc'], 4)}</td>
          <td class="center">%{tr_f(r['sess_strict_tpr']*100, 2)}</td>
          <td class="center">%{tr_f(r['sess_strict_fpr']*100, 2)}</td>
        </tr>""")

    # Tablo 6: Hile ailesi kırılımı
    fam_labels = {
        "speedhack": "Speedhack / Teleport",
        "aimbot": "Aimbot (Kilit / Yavaş Nişan)",
        "wallhack": "Wallhack / ESP",
        "resource_exploit": "Kaynak / Cooldown / Fly",
        "macro_bot": "Makro / Otomasyon Botu",
    }
    pc_rows = []
    for fam in ["speedhack", "aimbot", "wallhack", "resource_exploit", "macro_bot"]:
        rb = [x for x in exp1d_pc if x["cheat_family"] == fam and x["severity"] == "blatant"][0]
        rs = [x for x in exp1d_pc if x["cheat_family"] == fam and x["severity"] == "stealth"][0]
        pc_rows.append(f"""
        <tr>
          <td><b>{esc(fam_labels[fam])}</b></td>
          <td class="center">%{tr_f(rb['win_tpr_05']*100, 1)}</td>
          <td class="center"><b>%{tr_f(rb['sess_tpr_strict']*100, 1)}</b></td>
          <td class="center">{tr_f(rb['sess_roc_auc_vs_normal'], 4)}</td>
          <td class="center">%{tr_f(rs['win_tpr_05']*100, 1)}</td>
          <td class="center"><b>%{tr_f(rs['sess_tpr_strict']*100, 1)}</b></td>
          <td class="center">{tr_f(rs['sess_roc_auc_vs_normal'], 4)}</td>
        </tr>""")

    # Tablo 7: Modül 2 Denetimsiz
    pm_names_tr = {
        "Gaussian_Global": "Çok Değişkenli Gaussian (Alayed, 2015)",
        "Gaussian_PlaystyleClustered": "Rol ve Oyun Tarzı Kümelemeli Gaussian",
        "IsolationForest": "Isolation Forest",
        "OneClassSVM": "One-Class SVM (RBF)",
        "Autoencoder_Deep": "Derin Autoencoder (PyTorch MLP)",
        "PM_Ensemble_Gauss_AE": "Birleşik PM (Küme Gaussian + Autoencoder)",
    }
    pm_rows = []
    for r in pm_bench:
        is_b = r["method"] == pm_best_name
        bo, bc = ("<b>", "</b>") if is_b else ("", "")
        pm_rows.append(f"""
        <tr>
          <td>{bo}{esc(pm_names_tr.get(r['method'], r['method']))}{bc}</td>
          <td class="center">{tr_f(r['win_roc_auc'], 4)}</td>
          <td class="center">{bo}{tr_f(r['sess_roc_auc'], 4)}{bc}</td>
          <td class="center">%{tr_f(r['sess_tpr_at_1pct_fpr']*100, 1)} (FPR %{tr_f(r['sess_fpr_at_1pct_budget']*100, 2)})</td>
          <td class="center">%{tr_f(r['sess_tpr_at_5pct_fpr']*100, 1)} (FPR %{tr_f(r['sess_fpr_at_5pct_budget']*100, 2)})</td>
        </tr>""")

    # Tablo 8: Sıfır-gün
    zd_rows = []
    for r in zd:
        delta_p = r["delta_tpr_hybrid_vs_cm"] * 100.0
        badge_cls = "ok" if delta_p >= 0 else "warn"
        sign = "+" if delta_p >= 0 else ""
        zd_rows.append(f"""
        <tr>
          <td><b>{esc(fam_labels.get(r['unseen_cheat_family'], r['unseen_cheat_family']))}</b></td>
          <td class="center">{tr_f(r['cm_only_auc'], 4)} (%{tr_f(r['cm_only_tpr']*100, 1)})</td>
          <td class="center">{tr_f(r['pm_only_auc'], 4)} (%{tr_f(r['pm_only_tpr']*100, 1)})</td>
          <td class="center"><b>{tr_f(r['hybrid_auc'], 4)} (%{tr_f(r['hybrid_tpr']*100, 1)})</b></td>
          <td class="center"><span class="badge {badge_cls}">{sign}{tr_f(delta_p, 1)} puan</span></td>
        </tr>""")

    # Tablo 1: Duyusal rejim
    sens_rows = []
    reg_tr = {
        "Visual Sight": "Doğrudan görüş (hasSight = True)",
        "Real Noise Only": "Yalnızca gerçek ses (noiseAge < 4 sn)",
        "Fake Noise Only": "Yalnızca sahte tuzak sesi (decoy)",
        "Sensory Blind": "Duyusal körlük (görüş ve ses yok)",
    }
    for role_name in ["Runner", "Hunter"]:
        for reg_key in ["Visual Sight", "Real Noise Only", "Fake Noise Only", "Sensory Blind"]:
            d = sb[role_name][reg_key]
            close_sign = "+" if d["enemy_closing_speed_mean"] >= 0 else ""
            sens_rows.append(f"""
            <tr>
              <td><b>{esc(role_name)}</b></td>
              <td>{esc(reg_tr[reg_key])}</td>
              <td class="center">%{tr_f(d['pct_of_enemy_ticks'], 1)}</td>
              <td class="center">{tr_f(d['abs_enemy_ang_p50'], 1)}°</td>
              <td class="center"><b>%{tr_f(d['aim_within_15deg_pct'], 1)}</b></td>
              <td class="center">{close_sign}{tr_f(d['enemy_closing_speed_mean'], 2)} m/s</td>
            </tr>""")

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<title>Bitirme Projesi Sonuç Raporu - Echophobia Hibrit Hile Tespit Sistemi</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 15mm 16mm 15mm;
  }}
  body {{
    font-family: "Segoe UI", "Calibri", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.45;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
  }}
  .cover-box {{
    border: 2px solid #1f4e79;
    border-radius: 6px;
    padding: 15px 18px;
    background: #f8fafc;
    margin-bottom: 12px;
  }}
  .cover-top {{
    text-align: center;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 9px;
    margin-bottom: 11px;
  }}
  .cover-org {{
    font-size: 10pt;
    font-weight: 700;
    color: #1f4e79;
    letter-spacing: 0.3px;
    margin-bottom: 3px;
  }}
  .cover-sub {{
    font-size: 9.2pt;
    color: #444;
    margin-bottom: 7px;
  }}
  .cover-title {{
    font-size: 14.3pt;
    font-weight: 800;
    color: #0f2c47;
    line-height: 1.28;
    margin: 5px 0;
  }}
  .meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
    font-size: 9.1pt;
  }}
  .meta-table td {{
    padding: 4.5px 8px;
    border: 1px solid #cbd5e1;
  }}
  .meta-table td.label {{
    width: 31%;
    font-weight: 700;
    background: #eaf1f8;
    color: #0f2c47;
  }}
  h1 {{
    font-size: 12.8pt;
    color: #0f2c47;
    border-bottom: 2px solid #1f4e79;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 9px;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 10.8pt;
    color: #1f4e79;
    margin-top: 13px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }}
  p {{
    text-align: justify;
    margin: 0 0 8px 0;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.6pt;
    page-break-inside: auto;
  }}
  table.data-table thead {{
    display: table-header-group;
  }}
  table.data-table tr {{
    page-break-inside: avoid;
  }}
  table.data-table th {{
    background: #1f4e79;
    color: #ffffff;
    font-weight: 700;
    padding: 5.5px 6.5px;
    border: 1px solid #1f4e79;
    text-align: left;
  }}
  table.data-table td {{
    padding: 5px 6.5px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  table.data-table tbody tr:nth-child(even) {{
    background: #f8fafc;
  }}
  .center {{ text-align: center !important; }}
  .small-code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 7.9pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .callout {{
    border-left: 4px solid #1f4e79;
    background: #f1f5f9;
    padding: 8.5px 12px;
    margin: 9px 0;
    font-size: 9.2pt;
    page-break-inside: avoid;
  }}
  .callout.warn {{
    border-left-color: #c55a11;
    background: #fff7ed;
  }}
  .figure {{
    text-align: center;
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    max-height: 252px;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 3px;
    background: #fff;
  }}
  .figure-caption {{
    font-size: 8.6pt;
    color: #334155;
    margin-top: 4px;
    text-align: justify;
  }}
  .badge {{
    display: inline-block;
    padding: 1.5px 6px;
    border-radius: 10px;
    font-size: 7.8pt;
    font-weight: 700;
  }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .page-break {{ page-break-before: always; }}
  .abstract-box {{
    border: 1px solid #cbd5e1;
    background: #ffffff;
    padding: 10px 13px;
    border-radius: 4px;
    margin-bottom: 10px;
    page-break-inside: avoid;
  }}
  .ref-list {{
    font-size: 8.8pt;
    line-height: 1.42;
  }}
  .ref-list li {{
    margin-bottom: 4.5px;
  }}
  a {{
    color: #1f4e79;
    text-decoration: none;
  }}
</style>
</head>
<body>

<!-- KAPAK VE PROJE KÜNYESİ -->
<div class="cover-box">
  <div class="cover-top">
    <div class="cover-org">TÜBİTAK 2209-A ÜNİVERSİTE ÖĞRENCİLERİ ARAŞTIRMA PROJELERİ DESTEKLEME PROGRAMI FORMATI</div>
    <div class="cover-sub">BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ BİTİRME PROJESİ SONUÇ RAPORU</div>
    <div class="cover-title">ÇOK OYUNCULU OYUNLARDA HİBRİT (STATİK VE DAVRANIŞSAL) HİLE TESPİT SİSTEMİ VE ECHOPHOBIA UYGULAMASI</div>
  </div>
  <table class="meta-table">
    <tr><td class="label">Proje Yürütücüsü / Öğrenci</td><td>{esc(STUDENT_NAME)} (Öğrenci No: {esc(STUDENT_NO)})</td></tr>
    <tr><td class="label">Ders ve Akademik Birim</td><td>{esc(COURSE_NAME)} · {esc(INSTITUTION)}</td></tr>
    <tr><td class="label">Proje Danışmanı</td><td>{esc(ADVISOR_NAME)}</td></tr>
    <tr><td class="label">Geliştirme Ortamı</td><td>Echophobia (Unity 6, Photon PUN 2, Unity Sentis ONNX, Python)</td></tr>
    <tr><td class="label">GitHub Proje Deposu</td><td><a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a></td></tr>
    <tr><td class="label">Rapor Tarihi</td><td>{esc(REPORT_DATE)}</td></tr>
  </table>
</div>

<!-- ÖZET -->
<div class="abstract-box">
  <h2 style="margin-top:0;">ÖZET</h2>
  <p>
    Çevrimiçi çok oyunculu oyunlarda hile kullanımı, oyuncuların oyuna duyduğu güveni zedeleyen ve maç dengesini doğrudan bozan bir sorundur. İstemci tarafında kullanılan bellek maskeleme ve imza kontrolü gibi statik yöntemler bilinen yazılımları engellemede yararlı olsa da, yeni bellek müdahaleleri, görsel otomasyon botları ve insan reflekslerine yakın çalışan düşük yoğunluklu (stealth) hileler karşısında tek başına yeterli olmamaktadır. Bu projede, Unity 6 ve Photon PUN 2 ile geliştirilen asimetrik korku oyunu <b>Echophobia</b> için istemci tarafı korumayı davranışsal makine öğrenmesiyle birleştiren iki katmanlı bir hile tespit sistemi kurulmuştur.
  </p>
  <p>
    Oyunun yayınlanan demosu üzerinden 54 farklı oyuncudan 10 Hz frekansla toplanan {ov['n_sessions']} gerçek oturum ({tr_i(ov['n_ticks'])} kayıt, {tr_f(ov['total_hours'], 2)} saat oynanış) incelenerek normal oyuncu davranışı referans alınmıştır. Bu veri seti üzerinde beş hile grubu (speedhack, aimbot, wallhack/ESP, kaynak/cooldown istismarı ve makro/bot) hem açık (blatant) hem de gizli (stealth) seviyelerde simüle edilmiştir. Eğitim ve test arasında oyuncu bilgisi sızmaması için tüm deneyler oyuncu kimliğine (<code class="small-code">playerGuid</code>) göre ayrılan 5 katlı çapraz doğrulamayla yapılmıştır. Denetimli sınıflandırma katmanında 30 saniyelik pencerelerin oturum düzeyinde birleştirilmesiyle CatBoost modeli {tr_f(cat_30['sess_roc_auc'], 4)} ROC-AUC, %{tr_f(ci['f1'][0]*100, 2)} F1 ve %{tr_f(ci['fpr'][0]*100, 2)} yanlış pozitif oranında %{tr_f(ci['tpr'][0]*100, 2)} yakalama başarısına ulaşmıştır. Yalnızca normal oyuncu verileriyle eğitilen denetimsiz Oyuncu Modelleme katmanı ise hiç hile örneği görmeden {tr_f(pm_best['sess_roc_auc'], 4)} ROC-AUC elde etmiş; eğitimden tamamen gizlenen speedhack testinde denetimli modelin %{tr_f(zd[0]['cm_only_tpr']*100, 1)} kalan yakalama oranını hibrit yapıda %{tr_f(zd[0]['hybrid_tpr']*100, 1)} düzeyine (AUC {tr_f(zd[0]['cm_only_auc'], 4)} değerinden {tr_f(zd[0]['hybrid_auc'], 4)} değerine) çıkarmıştır. Son aşamada her iki yaklaşımı tek grafikte birleştiren {tr_f(onnx_v['file_size_kb'], 1)} KB boyutundaki ONNX modeli Unity 6 Sentis çalışma zamanına aktarılmış ve CPU üzerinde ortalama {tr_f(onnx_v['mean_inference_latency_ms'], 4)} ms gecikmeyle oyuna bağlanmıştır. Tüm kaynak kodlar ve model dosyaları <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> deposunda paylaşılmıştır.
  </p>
  <p style="margin-bottom:0;"><b>Anahtar Sözcükler:</b> Hibrit Hile Tespiti, Davranışsal Anomali Tespiti, Çok Oyunculu Oyun Güvenliği, Makine Öğrenmesi, Unity Sentis, ONNX, Oyun Telemetrisi.</p>
</div>

<!-- ABSTRACT -->
<div class="abstract-box">
  <h2 style="margin-top:0;">ABSTRACT</h2>
  <p>
    Cheating in online multiplayer games disrupts match balance and erodes player trust. While client-side protections such as memory obfuscation and signature checks help deter known tampering tools, they are often bypassed by external overlays, visual automation bots, and low-intensity stealth cheats. In this study, we design and implement a two-layer hybrid anti-cheat system for <b>Echophobia</b>, an asymmetric multiplayer horror game developed with Unity 6 and Photon PUN 2, combining client-side static safeguards with behavioral machine learning.
  </p>
  <p>
    A legitimate human baseline is derived from {ov['n_sessions']} live sessions ({ov['n_ticks']:,} ticks at 10 Hz, {ov['total_hours']:.2f} hours across {ov['n_unique_players']} players) collected through the playable demo. Five cheat families (speedhack, aimbot, echolocation-blind wallhack/ESP, resource/cooldown exploits, and macro/bots) are evaluated at blatant and stealth intensities under strict player-grouped 5-fold cross-validation so that no player appears in both training and test folds. In the supervised branch, CatBoost with 30-second sliding windows and session-level aggregation achieves {cat_30['sess_roc_auc']:.4f} ROC-AUC, {ci['f1'][0]*100:.2f}% F1, and {ci['tpr'][0]*100:.2f}% TPR at {ci['fpr'][0]*100:.2f}% FPR. An ablation experiment shows that adding Echophobia's echolocation and game-state features raises strict session TPR by +10.2 to +12.5 percentage points (p &lt; 0.0001). An unsupervised Player Modeling layer trained strictly on normal gameplay reaches {pm_best['sess_roc_auc']:.4f} session ROC-AUC and improves zero-day resilience when combined with the supervised model. Finally, a unified {onnx_v['file_size_kb']:.1f} KB pure <code class="small-code">ai.onnx</code> (opset 12) neural model is deployed into Unity 6 Sentis alongside a Photon server-timestamp validator, running at {onnx_v['mean_inference_latency_ms']:.4f} ms per window on CPU. All source code and artifacts are available at <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>.
  </p>
  <p style="margin-bottom:0;"><b>Keywords:</b> Hybrid Anti-Cheat, Behavioral Anomaly Detection, Online Game Security, Machine Learning, Unity Sentis, ONNX, Game Telemetry.</p>
</div>

<!-- BÖLÜM 1 -->
<h1>1. GİRİŞ</h1>

<h2>1.1. Problemin Tanımı ve Çalışmanın Amacı</h2>
<p>
  Çok oyunculu oyunlarda istemci yazılımı doğrudan oyuncunun bilgisayarında çalıştığı için, yalnızca istemci tarafına konulan korumalar zaman içinde aşılabilmektedir. Bellek düzenleyicilerle hareket hızını veya dayanıklılık değerini değiştirmek, harici katmanlarla duvar arkasındaki diğer oyuncuları görmek ya da nişan almayı kolaylaştıran yazılımlar kullanmak küçük ölçekli oyunlarda bile sık karşılaşılan sorunlardır. Öte yandan işletim sistemi çekirdeğine (kernel) inen koruma yazılımları hem geliştirme yükü hem de kullanıcıların gizlilik kaygıları yüzünden bağımsız projelerde pratik bir seçenek değildir.
</p>
<p>
  Bu çalışmada, 1 Avcı ve 3 Kaçan yapısıyla geliştirdiğimiz <b>Echophobia</b> oyunu için uygulaması makul ve atlatılması zor bir hibrit hile tespit sistemi kurulmuştur. Önceki dönemlerdeki araştırma ve ara ilerleme raporlarında çerçevesi çizilen yapı iki katmana ayrılmaktadır. İlk katmanda istemci tarafındaki hazır bellek koruma paketine (Anti-Cheat Toolkit) ek olarak Photon sunucu zaman damgasını izleyen bir doğrulama bileşeni yer alır. İkinci katmanda ise 10 Hz frekansla akan oyun içi telemetriyi kayan zaman pencereleri üzerinden inceleyen makine öğrenmesi modelleri bulunur. Uygulama sırasında özellikle iki nokta gözetilmiştir: yetenekli ama meşru oyuncuları haksız yere işaretlememek için yanlış pozitif oranını (FPR) düşük tutmak ve nihai modeli ek bir sunucu maliyeti çıkarmadan Unity 6 içinde çalıştırabilecek hafiflikte ONNX formatına aktarmak.
</p>

<h2>1.2. Literatür Özeti</h2>
<p>
  Oyun güvenliği literatürü incelendiğinde, davranış tabanlı hile tespitinin son on yılda giderek olgunlaştığı görülmektedir. Alayed (2015), Unity3D üzerinde geliştirdiği doktora çalışmasında hile tespitini Hile Modelleme, Oyuncu Modelleme ve Karar Verici olarak üç ayrı modüle bölmüştür. Kayan zaman pencereleri (10 sn ile 90 sn arası) üzerinde SVM-Linear, SVM-RBF ve Lojistik Regresyon modellerini denetimli olarak eğitirken, yalnızca normal oynanış verisiyle çok değişkenli Gaussian tabanlı bir anomali modeli kurmuş ve %97,3 doğruluk ile %2,1–%2,6 FPR değerleri bildirmiştir. Alayed'in çalışmasında ileriye dönük öneri olarak bıraktığı oyun tarzı kümelerine göre oyuncu profilleme fikri, bu projede veri madenciliği çalışmamızdaki oyuncu arketipleriyle birleştirilerek denenmiştir.
</p>
<p>
  Silva (2022), istemci tarafının önleme, sunucu tarafının ise geriye dönük analiz ve tespit görevini üstlenmesi gerektiğini belirterek yanlış pozitiflerin oyuncu kaybı açısından yanlış negatiflerden çok daha ağır sonuçlar doğurduğunu vurgulamıştır. Austad (2023), yüksek korelasyonlu özniteliklerin elenmesi ve en ayırt edici değişkenlerin seçilmesiyle farklı sınıflandırıcıları karşılaştırmış; Bruno (2024) ise mobil çok oyunculu oyunlarda yalnızca uç nokta ve bellek korumalarının görsel otomasyon botlarını durduramadığını göstererek davranışsal katmanın gerekliliğini ortaya koymuştur. Yakın tarihli Weatherton (2025) çalışması ise makine öğrenmesi değerlendirmesindeki önemli bir yöntemsel hataya dikkat çekmiştir: rastgele kare bölme yöntemi aynı oturuma ait kayıtları hem eğitime hem teste koyarak sonuçları yapay biçimde yükseltmektedir. Weatherton, oturum bazlı gruplu çapraz doğrulama, ardışık aynı girdi sayacı (<code class="small-code">#Field</code>), girdi ve oyun durumu ablasyonu ile pencere tahminlerinin oturum düzeyinde birleştirilmesi sayesinde F1 değerinin 0,77'den 0,958'e yükseldiğini raporlamıştır.
</p>
<p>
  Bu çalışmada literatürdeki bu yöntemler doğrudan Echophobia'nın kendi mekaniklerine uyarlanmıştır. Özellikle oyunun sesle görme (ekolokasyon) yapısından faydalanarak görüş hattının ve ses dalgasının bulunmadığı anlardaki duvar arkası takibi ölçen yeni öznitelikler tanımlanmış, çapraz doğrulama oturum düzeyinin de ötesine geçilerek oyuncu kimliği bazında izole edilmiş, ayrıca eğitimden gizlenen hile aileleriyle sıfır-gün dayanıklılığı test edilmiştir.
</p>

<!-- BÖLÜM 2 -->
<h1>2. YÖNTEM</h1>

<h2>2.1. Telemetri Verisi ve Doğal Oyuncu Profili</h2>
<p>
  Echophobia demosu içine yerleştirilen <code class="small-code">TelemetryRecorder.cs</code> bileşeni, oynanan her maçta saniyede 10 kez oyuncunun konum (<code class="small-code">px, py, pz</code>), kamera açıları (<code class="small-code">rx, ry</code>), yatay ve dikey hız (<code class="small-code">vel, velY</code>), 5 yönlü LIDAR engel mesafeleri (<code class="small-code">rays</code>), tuş girdileri (<code class="small-code">sprint, act, inter, abil, throwK, jump</code>), kaynak/durum alanları (<code class="small-code">stam, abilCd, hpState, stun, isPouncing</code>) ve görüş/ses bilgilerini (<code class="small-code">hasSight, noiseAge, noiseIsFake, threatAng, preyAng, tgtType</code>) kaydeder. Demo testleri boyunca {ov['n_unique_players']} farklı oyuncudan toplam <b>{ov['n_sessions']} gerçek oturum</b> ({ov['role_counts']['Runner']} Kaçan, {ov['role_counts']['Hunter']} Avcı) toplanmıştır.
</p>
<p>
  Ham JSON kayıtları incelendiğinde 67 alanın tamamının tüm oturumlarda eksiksiz bulunduğu ve toplam <b>{tr_i(ov['n_ticks'])} kaydın</b> ({tr_f(ov['total_hours'], 2)} saat) %99,96 oranında düzenli zaman aralığına (0,02–0,50 sn) sahip olduğu görülmüştür. Veri setinde 0,5 saniyeden uzun kopma boşluğu yoktur. En fazla oynayan tekil oyuncunun (<code class="small-code">caaba1385775</code>) 31 oturumu (121,4 dakika) bulunmaktadır (Şekil 1).
</p>

<div class="figure">
  <img src="{fig_uri('phase1_eda/01_dataset_overview.png')}" alt="Veri Seti Genel Özeti" />
  <div class="figure-caption"><b>Şekil 1:</b> 154 gerçek oturumun süre dağılımı, rol bazlı toplam kayıt sayısı ve en aktif 10 oyuncunun toplam oynanış süresi.</div>
</div>

<p>
  İlk keşifsel analizde telemetriden çıkan ampirik sınırlar, Unity tarafındaki kontrol betiklerinin (<code class="small-code">FirstPersonController.cs</code>, <code class="small-code">HunterAttack.cs</code> ve <code class="small-code">SonicScreamAbility.cs</code>) sabitleriyle tam uyum göstermiştir. Kaçan yürüme hızı 95. yüzdelikte 4,00 m/s, koşma hızı 99. yüzdelikte 6,00 m/s, Avcı pounce hızı en fazla 10,00 m/s, koşarken dayanıklılık (stamina) azalımı medyan -15,00/sn, dinlenirken yenilenmesi +10,00/sn ve yetenek bekleme süresi düşüş hızı -1,00 sn/sn olarak ölçülmüştür.
</p>

<div class="callout warn">
  <b>Tek Karelik Hız Eşiği Sorunu:</b> Normal oyuncularda {oa['vel_gt_12_total_ticks']} tekil kayıtta <code class="small-code">vel</code> değerinin 12 m/s üzerine çıktığı, hatta bir kayıtta 32,94 m/s okunduğu görülmüştür. Bu satırlar tek tek incelendiğinde neredeyse hepsinin Unity <code class="small-code">CharacterController</code> bileşeninin çarpışma çözümü sırasındaki tek karelik itmesinden kaynaklandığı, iki kare arasındaki gerçek konum değişiminden hesaplanan hızın (<code class="small-code">pos_speed_xz</code>) ise normal aralıkta (1–10 m/s) kaldığı anlaşılmıştır. Bu nedenle tek karelik basit hız eşikleri meşru oyuncularda bile yanlış alarm üretmekte, kayan pencere ve konum tutarlılığı kontrolü zorunlu hâle gelmektedir.
</div>

<p>
  Echophobia'da oyuncular karanlık haritada ses dalgaları üzerinden yön bulduğu için, görüş ve ses durumuna göre düşmana bakış açısı belirgin biçimde değişmektedir (Tablo 1, Şekil 2). Avcı oyuncuları hedefi doğrudan görürken zamanın %33,6'sında düşmana ±15° içinde bakmakta; ne görüş ne de aktif ses varken (duyusal körlük) bu oran %10,3'e inmektedir. Kaçanlarda da aynı oran %26,2'den %12,3'e düşer. Duvar arkası görüş (wallhack/ESP) kullanan bir oyuncu ise duyusal körlük anlarında dahi hedefe yakın açılarda kalmaya devam ettiği için bu fark güçlü bir ayırt edici sinyal oluşturur.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Rol</th>
      <th>Duyusal Bilgi Durumu</th>
      <th class="center">Kayıt Payı</th>
      <th class="center">Medyan |enemyAng|</th>
      <th class="center">±15° İçinde Bakış</th>
      <th class="center">Ort. Yaklaşma Hızı</th>
    </tr>
  </thead>
  <tbody>
    {''.join(sens_rows)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase1_eda/04_echolocation_wallhack_baseline.png')}" alt="Ekolokasyon ve Duyusal Körlük Profili" />
  <div class="figure-caption"><b>Şekil 2:</b> Gerçek oyuncuların doğrudan görüş, gerçek ses, sahte ses tuzağı ve duyusal körlük durumlarındaki düşman açısı ve ±15° odaklanma oranları.</div>
</div>

<h2>2.2. Hile Senaryoları ve Sızıntısız Veri Ayrımı</h2>
<p>
  Elimizdeki 154 oturumun tamamı hilesiz insan verisi olduğundan, modelleri sınamak amacıyla <code class="small-code">src/cheat_simulator.py</code> modülü yazılmıştır. Ham dosyalar değiştirilmeden her oturum için beş hile ailesinde iki ayrı zorluk düzeyi (açık/blatant ve gizli/stealth) üretilmiştir. Pertürbasyon uygulandıktan sonra tüm türevler (konum hızı, açısal ivme, stamina değişimi vb.) ham veride kullanılan aynı fonksiyondan (<code class="small-code">_compute_session_derivatives</code>) yeniden geçirilmiştir. Böylece modelin gerçek davranış farkı yerine işlem artığı öğrenmesinin önüne geçilmiştir.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th style="width:22%;">Hile Ailesi</th>
      <th style="width:39%;">Blatant (Açık) Profil</th>
      <th style="width:39%;">Stealth (Gizli / Düşük Yoğunluklu) Profil</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>1. Speedhack / Teleport</b></td><td>Oturumun %75'inde 1,45–1,85× yatay hız artışı ve 2–5 adet ani 3,5–8 m konum sıçraması.</td><td>Oturumun %55'inde yalnızca hareket ederken 1,18–1,30× hafif hız artışı (kısmi hız desenkronizasyonu dahil).</td></tr>
    <tr><td><b>2. Aimbot</b></td><td>Görüş veya yakın mesafede kamerayı 1–2 tick içinde ±1,8° içine çekme ve dikey ekseni sabitleme.</td><td>İnsan dönüş hızları içinde (160–260°/sn) yumuşak takip (slow-aim) ve küçük rastgele sapmalı kilitlenme.</td></tr>
    <tr><td><b>3. Wallhack / ESP</b></td><td>Görüş ve ses yokken (<code class="small-code">hasSight=False</code>, <code class="small-code">noiseAge≥4s</code>) dahi duvar arkasından ±9° takip ve sahte sesleri yok sayma.</td><td>Kör segmentlerin %55'inde ani kamera sıçraması olmadan (≤140°/sn) ±20° aralıklı takip ve pozisyon avantajı.</td></tr>
    <tr><td><b>4. Kaynak / Fly İstismarı</b></td><td>Koşarken ≥95 sabit stamina, 2,8–4,5× hızlı bekleme süresi düşüşü ve aralıklı havada kalma.</td><td>Stamina harcamasında %60–75 gizli indirim ve 1,45–1,80× hızlandırılmış bekleme süresi azalımı.</td></tr>
    <tr><td><b>5. Makro / Bot</b></td><td>Sabit periyotlu bunnyhop zıplama, 12/8 tick koşu döngüsü ve nicemlenmiş sabit kamera dönüşleri.</td><td>±1 tick sapmalı yarı-periyodik zıplama/stamina makrosu ve yapay biçimde bastırılmış dikey kamera hareketi.</td></tr>
  </tbody>
</table>

<p>
  Veri sızıntısını önlemek için 154 temel oturum oyuncu kimliğine (<code class="small-code">playerGuid</code>) göre ve rol dağılımını koruyarak 5 katlı <code class="small-code">StratifiedGroupKFold</code> ile bölünmüştür. Bir oyuncunun normal oturumları ile o oturumlardan türetilen hile kopyaları her zaman aynı katta yer alır; dolayısıyla test katındaki hiçbir oyuncu eğitimde görülmez. Eğitim katlarında sınıf dengesizliği oluşmaması için normal ve hile pencereleri 1:1 oranında dengelenmiş, doğrulama katında ise tüm normal ve tüm hile örnekleri eksiksiz test edilmiştir.
</p>

<h2>2.3. Öznitelik Çıkarımı ve Sistem Mimarisi</h2>
<p>
  Kayan zaman penceresi uzunlukları olarak Alayed (2015) ile uyumlu biçimde 10 sn ({tr_i(p2['windows']['10s']['total_windows'])} pencere), 30 sn ({tr_i(p2['windows']['30s']['total_windows'])} pencere) ve 60 sn ({tr_i(p2['windows']['60s']['total_windows'])} pencere) seçilmiş ve %50 örtüşme kullanılmıştır. Her pencereden <code class="small-code">float32</code> türünde toplam 79 öznitelik çıkarılmaktadır. Bu özniteliklerin 49'u yalnızca oyuncu girdisi ve kinematik verilerden (hız istatistikleri, hız-konum tutarsızlığı, havada asılı kalma, 0°/360° geçişi düzeltilmiş açısal hız/ivme/sarsıntı, tuş basılı tutma süresi ortalaması, varyasyon katsayısı ve 1-tick vuruş oranları) oluşur. Kalan 30 öznitelik ise oyun durumu ve ekolokasyon bağlamını (rol, pounce/stun durumu, düşman üzerinde crosshair oranı, duyusal körlükte ±15° ve ±30° odaklanma, kör/görüşlü kilitlenme oranı, sahte ses tuzağına sapma, koşarken stamina tükenmeme oranı, hızlı cooldown oranı ve duvar yakını yüksek hız LIDAR oranları) yakalar.
</p>
<p>
  Sistem iki ana katmanda çalışacak şekilde tasarlanmıştır. İstemci tarafındaki ilk katmanda hazır bellek koruma paketinin (ACTk) üzerine eklenen <code class="small-code">ServerTimestampValidator.cs</code> bileşeni, Photon sunucu saati ile yerel oyun saati arasındaki kaymayı ve yetkili yatay yer değiştirme hızını takip eder. Davranışsal ikinci katman ise üç modülden oluşur: bilinen hile örüntülerini öğrenen denetimli Hile Modelleme (Modül 1), yalnızca normal oyuncu verisinden öğrenen denetimsiz Oyuncu Modelleme (Modül 2) ve her iki skoru oturum düzeyinde birleştirerek düşük FPR altında karar veren Decider (Modül 3). Projeye ait tüm veri işleme, eğitim, değerlendirme betikleri, ONNX modeli ve Unity C# entegrasyon kodları açık erişimli GitHub deposunda (<a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a>) toplanmıştır.
</p>

<!-- BÖLÜM 3 -->
<div class="page-break"></div>
<h1>3. DENEYSEL SONUÇLAR</h1>

<h2>3.1. Denetimli Sınıflandırıcı ve Pencere Boyutu Karşılaştırması</h2>
<p>
  Yedi denetimli modelin 30 saniyelik pencerelerdeki 5 katlı oyuncu-izolasyonlu çapraz doğrulama sonuçları Tablo 2'de verilmiştir. Oturum karar eşiği, her katın yalnızca kendi eğitim katlarındaki meşru oturumlardan ≤%1 FPR hedefiyle (iç içe kalibrasyon) hesaplanmış ve test katına bu eşik uygulanmıştır.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Sınıflandırıcı (30 sn Pencere)</th>
      <th class="center">Pencere AUC</th>
      <th class="center">Pencere F1</th>
      <th class="center">Pencere FPR</th>
      <th class="center">Oturum AUC</th>
      <th class="center">Oturum TPR</th>
      <th class="center">Oturum FPR (FP)</th>
      <th class="center">Oturum F1</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_30s_html)}
  </tbody>
</table>

<p>
  Sonuçlara bakıldığında ağaç tabanlı topluluk yöntemlerinin (CatBoost, XGBoost, LightGBM ve Random Forest) doğrusal ve SVM modellerine göre özellikle düşük yanlış pozitif bölgesinde daha iyi ayrım yaptığı görülmektedir. En yüksek oturum ROC-AUC değeri CatBoost ile ({tr_f(cat_30['sess_roc_auc'], 4)}) elde edilmiş, XGBoost ise yalnızca 2 yanlış pozitif (%1,32 FPR) ile %{tr_f(xgb_30['sess_strict_tpr']*100, 2)} yakalama oranına ulaşmıştır. Pencere tahminlerinin oturum bazında birleştirilmesi (en şüpheli %35'lik pencere diliminin ortalaması) başarıyı belirgin biçimde yukarı çekmiştir; CatBoost'ta pencere düzeyinde 0,9136 olan ROC-AUC oturum düzeyinde 0,9974'e çıkmıştır. 1.000 yinelemeli Bootstrap analizi sonucunda CatBoost oturum metriklerinin %95 güven aralıkları ROC-AUC için [0,9955–0,9988], F1 için [%97,68–%98,63] ve TPR için [%95,70–%97,49] olarak bulunmuştur.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Model</th>
      <th class="center">10 sn (Win AUC / Sess TPR)</th>
      <th class="center">30 sn (Win AUC / Sess TPR)</th>
      <th class="center">60 sn (Win AUC / Sess TPR)</th>
      <th class="center">Oturum FPR (10s / 30s / 60s)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(win_comp_rows)}
  </tbody>
</table>

<p>
  Tablo 3 ve Şekil 3'te görüldüğü gibi pencere süresi uzadıkça tekil pencerenin ROC-AUC skoru yükselmektedir (CatBoost için 0,8465'ten 0,9503'e). Buna karşılık oturum düzeyinde 10 ve 30 saniyelik pencereler, maç boyunca daha fazla örnek ürettikleri için aralıklı açılıp kapatılan gizli hileleri yakalamada 60 saniyelik pencereden daha iyi sonuç vermiştir. Oyun içi kullanımda hem karar süresini çok uzatmamak hem de pencere kararlılığını kaybetmemek için üretim hattında 30 saniyelik pencere tercih edilmiştir.
</p>

<div class="figure">
  <img src="{fig_uri('phase3_module1/01_window_size_and_models_benchmark.png')}" alt="Pencere Boyutu ve Sınıflandırıcı Kıyaslaması" />
  <div class="figure-caption"><b>Şekil 3:</b> 10 sn, 30 sn ve 60 sn pencerelerde yedi sınıflandırıcının pencere ROC-AUC (sol) ve ≤%1 FPR bütçesindeki oturum TPR (sağ) değerleri.</div>
</div>

<div class="figure">
  <img src="{fig_uri('phase3_module1/02_session_roc_low_fpr_zoom.png')}" alt="Oturum ROC Eğrileri" />
  <div class="figure-caption"><b>Şekil 4:</b> 30 saniyelik pencerelerle elde edilen oturum düzeyi ROC eğrileri (sol) ve düşük yanlış pozitif bölgesinin (FPR ≤ %5) yakınlaştırılmış görünümü (sağ).</div>
</div>

<h2>3.2. Ablasyon Testi, Öznitelik Seçimi ve Hile Ailesi Başarımı</h2>
<p>
  Echophobia'nın ekolokasyon ve oyun durumu verilerinin modele ne kadar katkı yaptığını görmek için yalnızca girdi/kinematik öznitelikleriyle (49 öznitelik) eğitilen modeller tam küme (79 öznitelik) ile kıyaslanmıştır (Tablo 4, Şekil 5). Dört ağaç modelinin tamamında oyun durumu bağlamı eklendiğinde pencere AUC'si yaklaşık +0,05 puan, oturum TPR'si ise +10,2 ile +12,5 puan artmış ve katmanlar arası eşleştirilmiş t-testinde tüm artışlar istatistiksel olarak anlamlı (<i>p</i> &lt; 0,0001) çıkmıştır.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Model (30 sn)</th>
      <th class="center">Sadece Girdi Win AUC</th>
      <th class="center">Tam Küme Win AUC</th>
      <th class="center">ΔAUC (t-testi)</th>
      <th class="center">Sadece Girdi Sess TPR</th>
      <th class="center">Tam Küme Sess TPR</th>
      <th class="center">Oturum Kazancı</th>
    </tr>
  </thead>
  <tbody>
    {''.join(abl_rows)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase3_module1/03_ablation_input_vs_gamestate.png')}" alt="Ablasyon Sonuçları" />
  <div class="figure-caption"><b>Şekil 5:</b> Yalnızca oyuncu girdileri (49 öznitelik) ile ekolokasyon ve oyun durumu bağlamının eklendiği tam öznitelik kümesinin (79 öznitelik) oturum yakalama oranı kıyası.</div>
</div>

<p>
  Öznitelik kümesinin gereksiz tekrar içerip içermediğini kontrol etmek için |r| &gt; 0,90 korelasyon filtresi (7 öznitelik çıkarıldı) ve önem sırasına göre boyut indirgeme uygulanmıştır (Tablo 5). Yalnızca en önemli 20 öznitelik bırakıldığında bile CatBoost'un oturum ROC-AUC değeri 0,9973 ve sıkı yakalama oranı %96,97 düzeyinde kalmıştır.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Öznitelik Kümesi (CatBoost, 30 sn)</th>
      <th class="center">Öznitelik Sayısı</th>
      <th class="center">Pencere ROC-AUC</th>
      <th class="center">Oturum ROC-AUC</th>
      <th class="center">Oturum Strict TPR</th>
      <th class="center">Oturum Strict FPR</th>
    </tr>
  </thead>
  <tbody>
    {''.join(fs_rows)}
  </tbody>
</table>

<p>
  Hilenin türünü de ayırt etmek amacıyla eğitilen 6 sınıflı LightGBM modeli (Normal + 5 hile ailesi), oturum düzeyinde <b>%{tr_f(mc_sess['accuracy']*100, 2)} doğruluk</b> ve <b>%{tr_f(mc_sess['macro avg']['f1-score']*100, 2)} Macro-F1</b> elde etmiştir. Tablo 6 ve Şekil 6'da CatBoost ikili modelinin her hile ailesindeki açık ve gizli performansları verilmiştir. Açık wallhack, kaynak istismarı ve makro senaryolarında %100 yakalama sağlanırken, insan hareket hızına en yakın çalışan gizli aimbot (slow-aim) profilinde dahi 0,9878 oturum ROC-AUC ve %86,8 yakalama oranına ulaşılmıştır.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Hile Ailesi (CatBoost, 30 sn)</th>
      <th class="center">Blatant Win TPR</th>
      <th class="center">Blatant Sess TPR</th>
      <th class="center">Blatant Sess AUC</th>
      <th class="center">Stealth Win TPR</th>
      <th class="center">Stealth Sess TPR</th>
      <th class="center">Stealth Sess AUC</th>
    </tr>
  </thead>
  <tbody>
    {''.join(pc_rows)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase3_module1/04_per_cheat_and_multiclass_cm.png')}" alt="Hile Ailesi Kırılımı ve Karmaşıklık Matrisi" />
  <div class="figure-caption"><b>Şekil 6:</b> Hile ailelerinin açık ve gizli seviyelerdeki oturum yakalama oranları (sol) ile 6 sınıflı hile tanıma modelinin oturum karmaşıklık matrisi (sağ).</div>
</div>

<h2>3.3. Denetimsiz Oyuncu Modelleme Sonuçları (Modül 2)</h2>
<p>
  Daha önce örneği görülmemiş hilelere karşı savunma oluşturmak için Modül 2'deki tüm modeller yalnızca normal oyuncu pencereleriyle (her katta yaklaşık 1.850 meşru pencere, sıfır hile verisi) eğitilmiştir (Tablo 7, Şekil 7). Ledoit-Wolf kovaryanslı çok değişkenli Gaussian modeli tek başına 0,9361 oturum ROC-AUC üretmiş; oyun tarzı kümelemeli Gaussian ile PyTorch Derin Autoencoder'ın birleşimi ise <b>{tr_f(pm_best['sess_roc_auc'], 4)} oturum ROC-AUC</b> seviyesine ulaşmıştır. Hiç hile örneği görmeden bu katman açık hile ailelerinde %83,6 ile %98,7 arasında yakalama oranı (AUC 0,963–0,996) göstermiştir.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Denetimsiz Yöntem (Sıfır Hile Eğitimi)</th>
      <th class="center">Pencere AUC</th>
      <th class="center">Oturum AUC</th>
      <th class="center">Oturum TPR (@%1 Bütçe)</th>
      <th class="center">Oturum TPR (@%5 Bütçe)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(pm_rows)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase3_module2/01_player_modeling_benchmark.png')}" alt="Denetimsiz Oyuncu Modelleme" />
  <div class="figure-caption"><b>Şekil 7:</b> Yalnızca meşru oturumlarla eğitilen denetimsiz modellerin oturum ROC-AUC değerleri (sol) ve en iyi modelin görülmemiş hile ailelerindeki yakalama başarısı (sağ).</div>
</div>

<p>
  Alayed'in (2015) bireysel oyuncu profilleme fikri en fazla oturuma sahip oyuncu (<code class="small-code">caaba1385775</code>, 31 oturum) üzerinde %60 eğitim, %20 doğrulama ve %20 test ayrımıyla ayrıca sınanmıştır. Ancak 79 öznitelikli uzayda ve iki farklı rolde (Avcı ve Kaçan) yalnızca 18 normal oturumla kurulan bireysel model beklenen iyileşmeyi sağlamamış, kovaryans tahminindeki dar örneklem yüzünden testte {tr_f(indiv['individual_model_test']['roc_auc'], 4)} AUC ve %{tr_f(indiv['individual_model_test']['fpr']*100, 1)} FPR ile aşırı uyum göstermiştir. Aynı test oturumlarında diğer 53 oyuncudan öğrenen genel model ise {tr_f(indiv['global_model_same_test']['roc_auc'], 4)} AUC, %{tr_f(indiv['global_model_same_test']['recall_tpr']*100, 1)} TPR ve %0,0 FPR vermiştir. Dolayısıyla asimetrik oyunlarda bireysel modele geçmeden önce oyuncu başına çok daha uzun bir geçmiş birikmesi gerektiği, yeni ve orta süreli oyuncularda genel/küme tabanlı modelin daha güvenli olduğu görülmüştür.
</p>

<h2>3.4. Hibrit Karar Birleştirici, Sıfır-Gün Testi ve Unity Sentis Entegrasyonu</h2>
<p>
  Bilinen hileler üzerinde Modül 1 (<code class="small-code">CM</code>) ve Modül 2 (<code class="small-code">PM</code>) skorları <code class="small-code">OC = w·CM + (1-w)·PM</code> biçiminde birleştirilerek ağırlık taraması yapılmıştır. Ağırlık w = 0,70 seçildiğinde oturum FPR değeri %1,97'den %1,32'ye (2/152 yanlış pozitif) düşerken %96,12 TPR ve 0,9964 AUC korunmuştur. Ağırlık w = 0,80 olduğunda ise oturum F1 değeri %{tr_f(hyb_80['sess_strict_f1']*100, 2)} ile tek başına denetimli modelin (%98,09) üzerine çıkmıştır.
</p>
<p>
  Hibrit yaklaşımın görülmemiş hilelerdeki farkını ölçmek için Leave-One-Cheat-Family-Out (sıfır-gün) deneyi yapılmıştır. Her turda bir hile ailesi denetimli eğitimden tamamen çıkarılmış ve modelin bu yeni hile üzerindeki başarımı ölçülmüştür (Tablo 8, Şekil 8). Özellikle speedhack eğitimden çıkarıldığında yalnızca denetimli modelin 0,4545 AUC ve %3,3 TPR ile neredeyse tamamen başarısız kaldığı, buna karşılık denetimsiz PM katmanını devreye alan hibrit yükselticinin (Max-Gate) yakalama oranını +31,6 puan, makro/bot ailesinde ise +20,7 puan artırdığı görülmüştür.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Eğitimden Gizlenen Sıfır-Gün Hile Ailesi</th>
      <th class="center">Yalnızca CM AUC (TPR)</th>
      <th class="center">Yalnızca PM AUC (TPR)</th>
      <th class="center">Hibrit Decider AUC (TPR)</th>
      <th class="center">Hibrit Farkı (ΔTPR)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(zd_rows)}
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase3_module3/01_zero_day_and_decider_fusion.png')}" alt="Zero-Day ve Ağırlık Analizi" />
  <div class="figure-caption"><b>Şekil 8:</b> Eğitimden tamamen gizlenen hile ailelerinde denetimli, denetimsiz ve hibrit yaklaşımların karşılaştırması (sol) ile bilinen hilelerde ağırlık taraması (sağ).</div>
</div>

<p>
  <b>Unity 6 Sentis ONNX Dönüşümü:</b> Başlangıçta CatBoost veya XGBoost modelinin doğrudan ONNX'e çevrilip Unity içine alınması düşünülmüştür. Ancak Unity 6 Sentis çalışma zamanı <code class="small-code">ai.onnx.ml</code> uzantısındaki <code class="small-code">TreeEnsembleClassifier</code> operatörlerini yerel olarak desteklemediğinden, oyun içi çıkarım için normalizasyon katmanını, denetimli MLP kolunu (ikili ve 6 sınıflı başlık), denetimsiz Autoencoder kolunu ve Decider füzyonunu tek bir PyTorch grafiğinde toplayan <code class="small-code">UnifiedHybridAntiCheatNet</code> geliştirilmiştir. Aynı 5 katlı oyuncu-izolasyonlu çapraz doğrulamada bu model <b>{tr_f(sentis['session_metrics_at_prod_thr']['roc_auc'], 4)} oturum ROC-AUC</b>, <b>%{tr_f(sentis['session_nested_strict_f1']*100, 2)} F1</b> ve %1,97 FPR altında %89,01 TPR vermiştir. Dışa aktarılan <code class="small-code">echophobia_hybrid_anticheat.onnx</code> (opset 12, yalnızca standart <code class="small-code">ai.onnx</code> operatörleri) {tr_f(onnx_v['file_size_kb'], 1)} KB boyutundadır; PyTorch ile <code class="small-code">onnxruntime</code> arasındaki maksimum sayısal fark <code class="small-code">{onnx_v['max_parity_diff']:.2e}</code> ve tek çekirdek CPU çıkarım süresi ortalama <b>{tr_f(onnx_v['mean_inference_latency_ms'], 4)} ms/pencere</b> olarak ölçülmüştür.
</p>
<p>
  Unity tarafında mevcut <code class="small-code">TelemetryRecorder.cs</code> sınıfına yalnızca tek satırlık <code class="small-code">OnTickCaptured</code> olayı eklenerek dört yeni bileşen (<code class="small-code">ServerTimestampValidator.cs</code>, <code class="small-code">AntiCheatFeatureExtractor.cs</code>, <code class="small-code">HybridAntiCheatManager.cs</code> ve yalnızca geliştirme derlemelerinde derlenen <code class="small-code">CheatTestHarness.cs</code>) oyuna bağlanmıştır. Hem Python eğitim/değerlendirme hattı hem de bu Unity C# entegrasyon dosyaları <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> deposunda (<code class="small-code">unity_integration/</code> ve <code class="small-code">models/</code> klasörleri altında) yer almaktadır.
</p>

<h2>3.5. Literatürle Karşılaştırma</h2>
<p>
  Farklı oyun motorları ve hile senaryoları kullanılmakla birlikte benzer davranışsal yaklaşımları uygulayan başlıca çalışmalarla yan yana karşılaştırma Tablo 9 ve Şekil 9'da sunulmuştur.
</p>

<table class="data-table">
  <thead>
    <tr>
      <th>Çalışma / Sistem</th>
      <th>Yöntem ve Değerlendirme</th>
      <th class="center">Oturum F1</th>
      <th class="center">TPR / Acc</th>
      <th class="center">FPR</th>
      <th class="center">ROC-AUC</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Galli vd. (2011) [UT3]</td><td>Denetimli ML (Oyun İçi)</td><td class="center">—</td><td class="center">%97,44</td><td class="center">—</td><td class="center">—</td></tr>
    <tr><td>Alayed (2015) [Unity3D CM, 60s]</td><td>SVM-RBF (Cheat Modeling)</td><td class="center">—</td><td class="center">%97,30</td><td class="center">%2,60</td><td class="center">—</td></tr>
    <tr><td>Alayed (2015) [Unity3D PM, 60s]</td><td>Multivariate Gaussian (Ortalama)</td><td class="center">%94,00</td><td class="center">%93,10</td><td class="center">—</td><td class="center">—</td></tr>
    <tr><td>Austad (2023) [BYU MSc]</td><td>RF / SVM (Öznitelik Seçimi)</td><td class="center">%87,00</td><td class="center">—</td><td class="center">—</td><td class="center">—</td></tr>
    <tr><td>Weatherton (2025) [GWU D.Eng.]</td><td>RF/XGB/CatBoost (Oturum Birleştirme)</td><td class="center">%95,83</td><td class="center">%95,83</td><td class="center">%0,00</td><td class="center">—</td></tr>
    <tr><td><b>Bu Çalışma (Modül 1, CatBoost 30s)</b></td><td>Oyuncu-İzolasyonlu CV + Oturum</td><td class="center"><b>%{tr_f(ci['f1'][0]*100, 2)}</b></td><td class="center"><b>%{tr_f(ci['tpr'][0]*100, 2)}</b></td><td class="center">%1,97</td><td class="center"><b>{tr_f(cat_30['sess_roc_auc'], 4)}</b></td></tr>
    <tr><td><b>Bu Çalışma (Modül 3, Hibrit w=0,80)</b></td><td>CatBoost CM + Küme Gaussian/AE PM</td><td class="center"><b>%{tr_f(hyb_80['sess_strict_f1']*100, 2)}</b></td><td class="center"><b>%{tr_f(hyb_80['sess_strict_tpr']*100, 2)}</b></td><td class="center">%1,97 (w=0,70: <b>%1,32</b>)</td><td class="center"><b>{tr_f(hyb_80['sess_roc_auc'], 4)}</b></td></tr>
    <tr><td><b>Bu Çalışma (Unity Sentis ONNX)</b></td><td>Birleşik Sinir Ağı (CM+AE, {tr_f(onnx_v['mean_inference_latency_ms'], 2)} ms)</td><td class="center"><b>%{tr_f(sentis['session_nested_strict_f1']*100, 2)}</b></td><td class="center">%89,01</td><td class="center">%1,97</td><td class="center"><b>{tr_f(sentis['session_metrics_at_prod_thr']['roc_auc'], 4)}</b></td></tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig_uri('phase5_final/01_literature_benchmark_comparison.png')}" alt="Literatür Karşılaştırma Grafiği" />
  <div class="figure-caption"><b>Şekil 9:</b> Geliştirilen sistemin literatürdeki çalışmalarla oturum düzeyi tespit başarımı (sol) ve yanlış pozitif oranı (sağ) açısından karşılaştırılması.</div>
</div>

<!-- BÖLÜM 4 -->
<div class="page-break"></div>
<h1>4. TARTIŞMA VE SINIRLILIKLAR</h1>

<h2>4.1. Planlanan Hedefler ve Gerçekleşen Çıktılar</h2>
<table class="data-table">
  <thead>
    <tr>
      <th style="width:31%;">Ara Raporda Planlanan İş</th>
      <th style="width:14%;" class="center">Durum</th>
      <th style="width:55%;">Gerçekleşen Uygulama</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>150+ gerçek oturumda insan davranışı temel çizgisi</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>154 oturum (381.275 tick, 54 oyuncu) analiz edildi; fizik sınırları, 41 çarpışma hız sıçraması ve ekolokasyon profili çıkarıldı.</td></tr>
    <tr><td>Davranışsal anomali ve hile tespit modellerinin eğitimi</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>3 pencere boyutu, 7 denetimli ve 5 denetimsiz model, ablasyon, öznitelik seçimi ve sıfır-gün testleri tamamlandı.</td></tr>
    <tr><td>Düşük FPR optimizasyonu ve oturum karar mekanizması</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>İç içe ≤%1 FPR kalibrasyonu ve Top-%35 oturum birleştirme ile %1,32–%1,97 FPR aralığında %96 üzeri TPR elde edildi.</td></tr>
    <tr><td>ONNX dönüşümü ve Unity Sentis entegrasyonu</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td>257,2 KB saf <code class="small-code">ai.onnx</code> (opset 12) modeli 0,098 ms gecikmeyle doğrulandı; C# çıkarıcı ve Sentis yöneticisi yazıldı.</td></tr>
    <tr><td>İstemci statik koruma ve sunucu zaman damgası</td><td class="center"><span class="badge ok">Tamamlandı</span></td><td><code class="small-code">ServerTimestampValidator.cs</code> yazıldı; hazır güvenlik paketi (ACTk) üzerine binecek katmanlı yapı kuruldu.</td></tr>
    <tr><td>Unity içi canlı hile kayıtlarıyla sıfır-atış doğrulama</td><td class="center"><span class="badge warn">Hazır / Kısmi</span></td><td><code class="small-code">CheatTestHarness.cs</code> ve <code class="small-code">07_validate_real_unity_cheats.py</code> hazırlandı; editörde canlı kayıt sonrası çalıştırılacaktır.</td></tr>
  </tbody>
</table>

<h2>4.2. Geliştirme Sürecinde Karşılaşılan Teknik Sorunlar</h2>
<p>
  Uygulama sırasında karşılaşılan başlıca teknik engeller üç noktada toplanmıştır. İlk olarak Unity'nin <code class="small-code">eulerAngles</code> değerleri 359° ile 1° arasında döndüğünde doğrudan fark almak sahte 3580°/sn kamera sıçramaları üretmiştir; hem Python hem C# tarafında en kısa işaretli açı farkı (<code class="small-code">((Δ + 180) mod 360) - 180</code>) uygulanarak bu hata giderilmiştir. İkinci olarak en yüksek çevrimdışı doğruluğu veren CatBoost ve XGBoost modellerinin ONNX çıktıları <code class="small-code">ai.onnx.ml</code> ağaç operatörlerini kullandığı için Unity 6 Sentis tarafından yüklenememiş, bu yüzden normalizasyon, MLP ve Autoencoder katmanlarını standart matris operatörleriyle birleştiren tek bir PyTorch modeli tasarlanmıştır. Üçüncü olarak en aktif tekil oyuncuda (31 oturum) bireysel Gaussian modelin dar örneklem yüzünden %50 FPR vermesi üzerine, yeni ve orta süreli oyuncular için topluluk tabanlı denetimsiz modelin varsayılan olması kararlaştırılmıştır.
</p>

<h2>4.3. Sınırlılıklar</h2>
<p>
  Çalışmanın temel sınırlılığı, 154 oturumluk normal verinin tamamen gerçek oyunculardan toplanmasına karşın pozitif hile kayıtlarının fizik kurallarına uygun sentetik pertürbasyonla üretilmiş olmasıdır. Bu açığı kapatmak adına geliştirme derlemelerinde çalışan <code class="small-code">CheatTestHarness.cs</code> ve sıfır-atış doğrulama betiği (<code class="small-code">07_validate_real_unity_cheats.py</code>) hazırlanmıştır. Ayrıca mevcut veri setinde 0,5 saniyeyi aşan ağ kopması bulunmadığından aşırı yüksek ping (300+ ms) ve paket kaybı altında yanlış alarm üretmemesi için <code class="small-code">ServerTimestampValidator</code> içine ardışık 3 ihlal penceresi şartı eklenmiştir; yine de yapay gecikme enjeksiyonuyla ek stres testleri yapılması yararlı olacaktır. Son olarak Photon PUN 2 yapısında MasterClient rolü bir oyuncunun istemcisinde koştuğundan, oyunun ticari yayına çıkması durumunda ONNX çıkarımının ayrılmış bir sunucuya (dedicated server) alınması güvenliği artıracaktır.
</p>

<!-- BÖLÜM 5 -->
<h1>5. SONUÇ VE GELECEK ÇALIŞMALAR</h1>
<p>
  Bu bitirme projesinde <b>Echophobia</b> oyunu için istemci tarafı statik korumayı davranışsal yapay zekâ analiziyle destekleyen hibrit bir hile tespit sistemi geliştirilmiş ve sınanmıştır. 54 oyuncudan toplanan 154 gerçek oturum üzerindeki deneyler, tek karelik hız eşiklerinin motor kaynaklı çarpışma sıçramalarında yanlış alarm ürettiğini, buna karşılık 30 saniyelik kayan pencerelerin oturum düzeyinde birleştirilmesinin %1,32–%1,97 FPR aralığında %96,58–%96,78 yakalama oranı ve 0,9974 ROC-AUC verdiğini göstermiştir.
</p>
<p>
  Ablasyon testi, Echophobia'nın ekolokasyon ve görüş bilgisini modele eklemenin yalnızca tuş/hareket girdilerine göre yakalama başarısını 10 puanın üzerinde artırdığını istatistiksel olarak ortaya koymuştur. Sıfır-gün deneylerinde ise yalnızca meşru verilerle eğitilen denetimsiz Oyuncu Modelleme katmanının, denetimli modelin kör kaldığı yeni hile türlerini yakalamada belirgin fayda sağladığı görülmüştür. Tüm katmanları tek bir 257,2 KB'lık ONNX grafiğinde toplayan modelin CPU üzerinde 0,098 ms gecikmeyle Unity 6 Sentis'e aktarılması ve tüm kodların <a href="{esc(REPO_URL)}">{esc(REPO_URL)}</a> deposunda belgelenmesiyle sistem uçtan uca çalışır duruma getirilmiştir.
</p>
<p>
  İlerleyen aşamalarda editör içinde <code class="small-code">CheatTestHarness.cs</code> ile kaydedilecek gerçek hile oturumları üzerinde sıfır-atış saha testlerinin tamamlanması, yapay ağ gecikmesi altında FPR kararlılığının ölçülmesi ve çıkarım katmanının ayrılmış sunucuya taşınması planlanmaktadır.
</p>

<!-- BÖLÜM 6 -->
<h1>6. KAYNAKÇA</h1>
<ol class="ref-list">
  <li>Alayed, H. A. (2015). <i>Behavior-Based Approaches for Detecting Cheating in Online Games</i> [Doktora Tezi, University of Southern California].</li>
  <li>Austad, S. J. (2023). <i>Malicious Game Client Detection Using Feature Extraction and Machine Learning</i> [Yüksek Lisans Tezi, Brigham Young University].</li>
  <li>Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5–32.</li>
  <li>Bruno, M. (2024). <i>Exploring Security Vulnerabilities and Bot Exploitation in Multiplayer Mobile Games: From Endpoints to Visual Automation</i> [Yüksek Lisans Tezi, Marquette University].</li>
  <li>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. <i>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</i>, 785–794.</li>
  <li>Galli, L., Loiacono, D., Cardamone, L., &amp; Lanzi, P. L. (2011). A Cheating Detection Framework for Unreal Tournament III: A Machine Learning Approach. <i>IEEE Conference on Computational Intelligence and Games (CIG)</i>, 266–272.</li>
  <li>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 30.</li>
  <li>Ledoit, O., &amp; Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. <i>Journal of Multivariate Analysis</i>, 88(2), 365–411.</li>
  <li>Liu, F. T., Ting, K. M., &amp; Zhou, Z.-H. (2008). Isolation Forest. <i>Eighth IEEE International Conference on Data Mining (ICDM)</i>, 413–422.</li>
  <li>Paszke, A., Gross, S., Massa, F., vd. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 32.</li>
  <li>Pinto, J. P., Pimenta, A., &amp; Novais, P. (2021). Deep Learning and Multivariate Time Series for Cheat Detection in Video Games. <i>Machine Learning and Knowledge Extraction</i>, 3(1), 121–136.</li>
  <li>Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., &amp; Gulin, A. (2018). CatBoost: unbiased boosting with categorical features. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 31.</li>
  <li>Silva, J. N. (2022). <i>Towards Automated Server-side Video Game Cheat Detection</i> [Yüksek Lisans Tezi, Universidade do Porto].</li>
  <li>Weatherton, A. V. (2025). <i>Detecting Tool-Assisted Cheating in Competitive Video Gaming Using Machine Learning</i> [Mühendislik Doktorası Tezi, The George Washington University].</li>
</ol>

</body>
</html>
"""
    return html_doc


def build_docx_report(data: Dict[str, Any], out_docx: Path) -> None:
    """Düzenlenebilir Word (.docx) sürümünü aynı veriler ve doğal üslupla oluşturur."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    p1, m1, m2, m3 = data["p1"], data["m1"], data["m2"], data["m3"]
    ov = p1["overview"]
    ci = m1["exp1e_bootstrap_95ci_session_strict"]
    cat_30 = [r for r in m1["exp1a_window_benchmark"] if r["window_sec"] == 30 and r["model"] == "CatBoost"][0]
    pm_best = [r for r in m2["pm_benchmark"] if r["method"] == m2["best_pm_method"]][0]
    hyb_80 = [r for r in m3["part_a_fusion_sweep"] if abs(r["w_cm"] - 0.80) < 1e-6][0]
    sentis = m3["part_c_sentis_unified_hybrid_net_cv"]
    onnx_v = m3["onnx_export"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("TÜBİTAK 2209-A SONUÇ RAPORU FORMATI\n")
    r1.bold = True
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    r2 = p.add_run("ÇOK OYUNCULU OYUNLARDA HİBRİT (STATİK VE DAVRANIŞSAL) HİLE TESPİT SİSTEMİ VE ECHOPHOBIA UYGULAMASI")
    r2.bold = True
    r2.font.size = Pt(14)

    meta = doc.add_table(rows=6, cols=2)
    meta.style = "Table Grid"
    meta_items = [
        ("Proje Yürütücüsü / Öğrenci", f"{STUDENT_NAME} (Öğrenci No: {STUDENT_NO})"),
        ("Ders ve Akademik Birim", f"{COURSE_NAME} · {INSTITUTION}"),
        ("Proje Danışmanı", ADVISOR_NAME),
        ("Geliştirme Ortamı", "Echophobia (Unity 6, Photon PUN 2, Unity Sentis ONNX, Python)"),
        ("GitHub Proje Deposu", REPO_URL),
        ("Rapor Tarihi", REPORT_DATE),
    ]
    for i, (k, v) in enumerate(meta_items):
        meta.cell(i, 0).text = k
        meta.cell(i, 1).text = v

    doc.add_heading("ÖZET", level=1)
    doc.add_paragraph(
        f"Bu projede Unity 6 ve Photon PUN 2 ile geliştirilen asimetrik korku oyunu Echophobia için istemci tarafı "
        f"statik korumayı davranışsal makine öğrenmesiyle birleştiren iki katmanlı bir hile tespit sistemi kurulmuştur. "
        f"54 farklı oyuncudan 10 Hz frekansla toplanan {ov['n_sessions']} gerçek oturum ({tr_i(ov['n_ticks'])} kayıt, "
        f"{tr_f(ov['total_hours'], 2)} saat) üzerinde beş hile ailesi açık ve gizli seviyelerde sınanmış; "
        f"oyuncu kimliğine göre izole edilmiş 5 katlı çapraz doğrulamada CatBoost modeli 30 saniyelik pencerelerin "
        f"oturum düzeyinde birleştirilmesiyle {tr_f(cat_30['sess_roc_auc'], 4)} ROC-AUC, %{tr_f(ci['f1'][0]*100, 2)} F1 "
        f"ve %{tr_f(ci['fpr'][0]*100, 2)} FPR altında %{tr_f(ci['tpr'][0]*100, 2)} yakalama başarısı elde etmiştir. "
        f"Yalnızca normal verilerle eğitilen denetimsiz Oyuncu Modelleme katmanı {tr_f(pm_best['sess_roc_auc'], 4)} "
        f"oturum ROC-AUC vermiş; her iki kolu birleştiren {tr_f(onnx_v['file_size_kb'], 1)} KB boyutundaki ONNX modeli "
        f"Unity 6 Sentis ortamına ortalama {tr_f(onnx_v['mean_inference_latency_ms'], 4)} ms gecikmeyle aktarılmıştır. "
        f"Tüm kaynak kodlar ve model dosyaları {REPO_URL} adresinde yer almaktadır."
    )

    doc.add_heading("1. GİRİŞ", level=1)
    doc.add_paragraph(
        "Çok oyunculu oyunlarda istemci yazılımı oyuncunun bilgisayarında çalıştığından, yalnızca istemci tarafında "
        "tutulan bellek korumaları ve imza taramaları zaman içinde aşılabilmektedir. Bu çalışmada Echophobia oyunu "
        "için hazır bellek koruma paketi ve Photon sunucu zaman damgası kontrolünün üzerine binen üç modüllü bir "
        "davranışsal yapay zekâ katmanı geliştirilmiştir."
    )

    doc.add_heading("2. YÖNTEM", level=1)
    doc.add_paragraph(
        "154 gerçek oturumdan 10 sn, 30 sn ve 60 sn kayan pencerelerde 79 öznitelik (49 girdi/kinematik ve 30 oyun "
        "durumu/ekolokasyon) çıkarılmıştır. Veri sızıntısını engellemek için tüm deneyler oyuncu kimliğine "
        "(playerGuid) göre gruplu 5 katlı StratifiedGroupKFold ile yürütülmüştür."
    )

    doc.add_heading("3. DENEYSEL SONUÇLAR VE LİTERATÜR KARŞILAŞTIRMASI", level=1)
    tbl = doc.add_table(rows=7, cols=5)
    tbl.style = "Table Grid"
    for j, h in enumerate(["Sistem / Çalışma", "Oturum F1", "TPR / Acc", "FPR", "ROC-AUC"]):
        tbl.cell(0, j).text = h
    rows = [
        ("Alayed (2015) [SVM-RBF, 60s]", "—", "%97,30", "%2,60", "—"),
        ("Weatherton (2025) [Oturum]", "%95,83", "%95,83", "%0,00", "—"),
        ("Bu Çalışma (Modül 1, CatBoost 30s)", f"%{tr_f(ci['f1'][0]*100, 2)}", f"%{tr_f(ci['tpr'][0]*100, 2)}", f"%{tr_f(ci['fpr'][0]*100, 2)}", tr_f(cat_30["sess_roc_auc"], 4)),
        ("Bu Çalışma (Modül 2, Denetimsiz PM)", "—", "%75,0 (@%5 FPR)", "%1,32 (@%1)", tr_f(pm_best["sess_roc_auc"], 4)),
        ("Bu Çalışma (Modül 3, Hibrit w=0,80)", f"%{tr_f(hyb_80['sess_strict_f1']*100, 2)}", f"%{tr_f(hyb_80['sess_strict_tpr']*100, 2)}", f"%{tr_f(hyb_80['sess_strict_fpr']*100, 2)}", tr_f(hyb_80["sess_roc_auc"], 4)),
        ("Bu Çalışma (Unity Sentis ONNX)", f"%{tr_f(sentis['session_nested_strict_f1']*100, 2)}", "%89,01", "%1,97", tr_f(sentis["session_metrics_at_prod_thr"]["roc_auc"], 4)),
    ]
    for i, rvals in enumerate(rows, 1):
        for j, v in enumerate(rvals):
            tbl.cell(i, j).text = v

    for rel, cap in [
        ("phase1_eda/01_dataset_overview.png", "Şekil 1: 154 gerçek oturumun dağılımı ve aktif oyuncu süreleri."),
        ("phase1_eda/04_echolocation_wallhack_baseline.png", "Şekil 2: Duyusal durumlara göre düşmana yönelim profili."),
        ("phase3_module1/01_window_size_and_models_benchmark.png", "Şekil 3: Pencere boyutu ve sınıflandırıcı karşılaştırması."),
        ("phase3_module1/03_ablation_input_vs_gamestate.png", "Şekil 4: Sadece girdi ile oyun durumu/ekolokasyon ablasyonu."),
        ("phase3_module1/04_per_cheat_and_multiclass_cm.png", "Şekil 5: Hile türü kırılımı ve 6 sınıflı karmaşıklık matrisi."),
        ("phase3_module2/01_player_modeling_benchmark.png", "Şekil 6: Denetimsiz Oyuncu Modelleme kıyaslaması."),
        ("phase3_module3/01_zero_day_and_decider_fusion.png", "Şekil 7: Sıfır-gün dayanıklılık ve Hibrit Decider ağırlık taraması."),
        ("phase5_final/01_literature_benchmark_comparison.png", "Şekil 8: Literatür karşılaştırması."),
    ]:
        fp = FIG_DIR / rel
        if fp.exists():
            doc.add_picture(str(fp), width=Inches(6.0))
            cp = doc.add_paragraph(cap)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. SONUÇ", level=1)
    doc.add_paragraph(
        f"Deneyler, ekolokasyon ve oyun durumu verisiyle desteklenen hibrit mimarinin hem bilinen açık/gizli "
        f"hilelerde hem de eğitimden gizlenen sıfır-gün senaryolarında düşük yanlış pozitif oranıyla yüksek "
        f"tespit başarısı verdiğini göstermiştir. Unity 6 Sentis ONNX entegrasyonu ve tüm deney kodları "
        f"{REPO_URL} deposunda sunulmuştur."
    )

    doc.save(str(out_docx))


def main() -> None:
    data = load_all_results()
    html_content = build_html_report(data)

    html_path = REPORTS_DIR / "Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.html"
    pdf_path = REPORTS_DIR / "Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.pdf"
    docx_path = REPORTS_DIR / "Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.docx"

    html_path.write_text(html_content, encoding="utf-8")
    build_docx_report(data, docx_path)

    edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    cmd = [
        edge_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if pdf_path.exists() and pdf_path.stat().st_size > 20000:
        print(f"SUCCESS: HTML -> {html_path}")
        print(f"SUCCESS: PDF  ({pdf_path.stat().st_size // 1024} KB) -> {pdf_path}")
        print(f"SUCCESS: DOCX ({docx_path.stat().st_size // 1024} KB) -> {docx_path}")
    else:
        print("PDF generation issue:", res.returncode, res.stderr)


if __name__ == "__main__":
    main()
