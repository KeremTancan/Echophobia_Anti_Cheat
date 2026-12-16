# Echophobia Hibrit Yapay Zeka Hile Koruma Sistemi — Literatür Karşılaştırmalı Final Raporu

**Veri Seti:** `154` gerçek oyuncu oturumu (`381,275` tick, `10.59` saat, `54` benzersiz `playerGuid`) + 5 hile ailesi × 2 zorluk (`blatant` & `stealth`).
**Doğrulama Protokolü:** Katı **Oyuncu Bazlı 5-Katlı StratifiedGroupKFold** (`playerGuid` sızıntısı = `0`), iç içe (nested) FPR eşik kalibrasyonu ve %95 Bootstrap güven aralıkları (`B=1000`).

## 1. Literatürle Doğrudan Karşılaştırma Tablosu
| Çalışma / Sistem | Yöntem | Oturum F1 (%) | TPR / Acc (%) | FPR (%) | ROC-AUC | Stealth / Zero-Day |
|---|---|---:|---:|---:|---:|---|
| Galli et al. (2011) [UT3] | Denetimli ML (Oyun İçi) | — | 97.44% | — | — | Hayır |
| Alayed (2015) [Unity3D CM, 60s] | SVM-RBF (Cheat Modeling) | — | 97.30% | 2.60% | — | Kısmi (Slow-Aim) |
| Alayed (2015) [Unity3D PM, 60s] | Multivariate Gaussian (Avg) | 94.00% | 93.10% | — | — | Evet (Denetimsiz) |
| Austad (2023) [BYU MSc] | RF / SVM (PE & JAR) | 87.00% | — | — | — | Hayır (Statik) |
| Weatherton (2025) [GWU D.Eng.] | RF/XGB/CatBoost (Oturum) | 95.83% | 95.83% | 0.00% | — | Tool-Assisted |
| Bu Çalışma — Modül 1 (CatBoost 30s) | CatBoost + Oturum Birleştirme | 98.16% | 96.58% | 1.97% | 0.9974 | Blatant + Stealth |
| Bu Çalışma — Modül 3 (Hibrit w=0.80) | CatBoost CM + Gauss/AE PM | 98.26% | 96.78% | 1.97% | 0.9969 | Blatant + Stealth + Zero-Day |
| Bu Çalışma — Unity Sentis ONNX | Birleşik Sinir Ağı (CM+AE, 0.10ms) | 94.09% | 89.01% | 1.97% | 0.9907 | Canlı Oyun İçi (Sentis) |

## 2. Teze Özgün Akademik Katkılar (Deneysel Kanıtlarla)
1. **Ekolokasyon-Körlüğü Tabanlı Wallhack/ESP Tespiti:** `hasSight=False` ve `noiseAge>=4.0s` (duyusal körlük) ile `noiseIsFake=True` (sahte tuzak sesi) rejimi üzerinden yapılan ablasyon testi, oyun durumu/ekolokasyon özniteliklerinin tüm modellerde oturum TPR'sini **`+10,2` ile `+12,5` puan** artırdığını (`p < 0,0001`) kanıtladı.
2. **3-Modüllü Hibrit Mimari & Zero-Day Dayanıklılığı:** Sadece denetimli model (`Modül 1`) eğitimden gizlenen bir `speedhack` ailesinde `%3,3` TPR'ye düşerken, hiç hile verisi görmeyen `Modül 2` (`PM_Ensemble_Gauss_AE`, Sess AUC=`0.9446`) ve `Modül 3` (Max/Escalation Decider) görünmemiş hileleri yakalamayı başardı.
3. **6-Sınıflı Hile Teşhisi:** Oturum düzeyinde hilenin yalnızca varlığını değil türünü (`speedhack`, `aimbot`, `wallhack`, `resource_exploit`, `macro_bot`) **`%95.39`** doğruluk ve **`%94.46`** Macro-F1 ile sınıflandırdı.
4. **Gerçek Zamanlı Unity 6 Sentis ONNX Dağıtımı:** Tek bir birleşik `ai.onnx` (opset 12) grafiği (`257.2 KB`) içine CM + PM Autoencoder + Decider + StandardScaler gömüldü; CPU üzerinde **`0.0980 ms/pencere`** gecikme ile gerçek zamanlı çalışma doğrulandı.

## 3. Üretilen Ana Grafikler
- `reports/figures/phase1_eda/` (6 grafik — Human Baseline & Ekolokasyon EDA)
- `reports/figures/phase2_datasets/01_feature_separability_pca.png`
- `reports/figures/phase3_module1/` (5 grafik — Pencere Boyutu, ROC-FPR Zoom, Ablasyon, Confusion Matrix, Eşik Eğrisi)
- `reports/figures/phase3_module2/` (2 grafik — Denetimsiz Player Modeling & Anomali Dağılımı)
- `reports/figures/phase3_module3/01_zero_day_and_decider_fusion.png`
- `reports/figures/phase5_final/01_literature_benchmark_comparison.png`
