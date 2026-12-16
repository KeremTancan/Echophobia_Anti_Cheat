# Faz 3 — Modül 2: Denetimsiz Oyuncu Modelleme (Player Modeling) Raporu

Bu modüldeki tüm modeller **yalnızca meşru insan oturumlarıyla** (sıfır hile verisi!) eğitilmiştir.

## 1. Anomali Tespit Yöntemleri Kıyaslaması (30s Pencere, 5-Katlı Oyuncu İzolasyonlu CV)
| Yöntem | Win ROC-AUC | Sess ROC-AUC | TPR @ ≤%1 FPR | TPR @ ≤%5 FPR (FPR) |
|---|---:|---:|---:|---:|
| Gaussian_Global | 0.8340 | 0.9361 | 57.2% | 81.0% (5.9%) |
| Gaussian_PlaystyleClustered | 0.8285 | 0.9334 | 51.4% | 73.3% (7.2%) |
| IsolationForest | 0.7485 | 0.8015 | 30.3% | 42.0% (5.3%) |
| OneClassSVM | 0.8134 | 0.9089 | 44.5% | 65.6% (5.3%) |
| Autoencoder_Deep | 0.8214 | 0.9301 | 40.7% | 72.0% (4.6%) |
| PM_Ensemble_Gauss_AE | 0.8376 | 0.9446 | 48.0% | 75.0% (6.6%) |

## 2. Alayed (2015) Bireysel Oyuncu Modeli Deneyi (`caaba1385775`, 31 Oturum / 121.4 dk)
- **Bireysel Model (60/20/20 ayrım):** Sess ROC-AUC = `0.8319`, TPR = `%96.7`, FPR = `%50.0`
- **Global Model (Diğer 53 oyuncu, aynı test seti):** Sess ROC-AUC = `0.9458`, TPR = `%81.7`, FPR = `%0.0`
