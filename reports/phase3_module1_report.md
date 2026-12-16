# Faz 3 — Modül 1: Denetimli Hile Modelleme (Cheat Modeling) Sonuç Raporu

Tüm deneyler **oyuncu bazlı 5-Katlı StratifiedGroupKFold** (`playerGuid` sızıntısı = `0`) ile yürütülmüştür.

## 1. Pencere Boyutu (10s / 30s / 60s) ve 7 Sınıflandırıcı Kıyaslaması
| Pencere | Model | Win ROC-AUC | Win F1 | Sess ROC-AUC | Strict Sess TPR | Strict Sess FPR (FP) |
|---:|---|---:|---:|---:|---:|---:|
| 10s | LogisticRegression | 0.8157 | 0.7713 | 0.9858 | 91.10% | 1.95% (3/154) |
| 10s | SVM-Linear | 0.8171 | 0.7727 | 0.9854 | 91.69% | 1.95% (3/154) |
| 10s | SVM-RBF | 0.8169 | 0.7810 | 0.9840 | 89.61% | 1.30% (2/154) |
| 10s | RandomForest | 0.8408 | 0.7627 | 0.9947 | 97.21% | 1.95% (3/154) |
| 10s | XGBoost | 0.8462 | 0.7861 | 0.9967 | 97.73% | 1.30% (2/154) |
| 10s | LightGBM | 0.8462 | 0.7812 | 0.9969 | 96.95% | 2.60% (4/154) |
| 10s | CatBoost | 0.8465 | 0.7883 | 0.9965 | 97.92% | 1.30% (2/154) |
| 30s | LogisticRegression | 0.8937 | 0.8637 | 0.9890 | 90.99% | 1.97% (3/154) |
| 30s | SVM-Linear | 0.8974 | 0.8647 | 0.9895 | 93.09% | 1.32% (2/154) |
| 30s | SVM-RBF | 0.8951 | 0.8663 | 0.9906 | 92.30% | 2.63% (4/154) |
| 30s | RandomForest | 0.9044 | 0.8507 | 0.9948 | 95.66% | 1.97% (3/154) |
| 30s | XGBoost | 0.9134 | 0.8700 | 0.9973 | 96.84% | 1.32% (2/154) |
| 30s | LightGBM | 0.9144 | 0.8725 | 0.9963 | 94.67% | 1.97% (3/154) |
| 30s | CatBoost | 0.9136 | 0.8736 | 0.9974 | 96.45% | 1.97% (3/154) |
| 60s | LogisticRegression | 0.9325 | 0.9047 | 0.9883 | 91.26% | 1.32% (2/154) |
| 60s | SVM-Linear | 0.9372 | 0.9021 | 0.9899 | 93.77% | 1.32% (2/154) |
| 60s | SVM-RBF | 0.9322 | 0.9024 | 0.9869 | 91.19% | 1.32% (2/154) |
| 60s | RandomForest | 0.9387 | 0.9018 | 0.9908 | 92.91% | 1.99% (3/154) |
| 60s | XGBoost | 0.9500 | 0.9123 | 0.9934 | 93.18% | 1.99% (3/154) |
| 60s | LightGBM | 0.9497 | 0.9126 | 0.9939 | 93.91% | 1.32% (2/154) |
| 60s | CatBoost | 0.9503 | 0.9139 | 0.9935 | 92.98% | 1.99% (3/154) |

## 2. Weatherton (2025) Ablasyon: Input-Only (49) vs. Input+GameState (79)
| Model | Input-Only Win AUC | Full Win AUC | ΔAUC (p-değeri) | Input-Only Sess TPR | Full Sess TPR |
|---|---:|---:|---:|---:|---:|
| RandomForest | 0.8557 | 0.9044 | +0.0487 (p=0.0000) | 85.46% | 95.66% |
| XGBoost | 0.8631 | 0.9134 | +0.0503 (p=0.0000) | 84.34% | 96.84% |
| LightGBM | 0.8639 | 0.9144 | +0.0505 (p=0.0000) | 84.14% | 94.67% |
| CatBoost | 0.8640 | 0.9136 | +0.0495 (p=0.0000) | 85.13% | 96.45% |

## 3. Hile Ailesi ve Zorluk (Blatant vs Stealth) Dağılımı (CatBoost, 30s)
| Hile Ailesi | Zorluk | Win TPR @ 0.5 | Sess TPR @ Strict FPR | Sess ROC-AUC |
|---|---|---:|---:|---:|
| speedhack | blatant | 87.6% | 98.7% | 0.9997 |
| speedhack | stealth | 68.4% | 92.8% | 0.9954 |
| aimbot | blatant | 71.6% | 95.4% | 0.9957 |
| aimbot | stealth | 58.8% | 86.8% | 0.9878 |
| wallhack | blatant | 78.8% | 100.0% | 0.9999 |
| wallhack | stealth | 59.1% | 94.1% | 0.9960 |
| resource_exploit | blatant | 96.1% | 100.0% | 1.0000 |
| resource_exploit | stealth | 75.0% | 98.7% | 0.9992 |
| macro_bot | blatant | 97.5% | 100.0% | 1.0000 |
| macro_bot | stealth | 87.1% | 99.3% | 0.9999 |

## 4. En İyi Model %95 Bootstrap Güven Aralıkları (CatBoost, 30s, Oturum Düzeyi)
- **ROC-AUC:** `0.9974` (95% GA: `[0.9955, 0.9988]`)
- **F1-Skoru:** `%98.16` (95% GA: `[%97.68, %98.63]`)
- **Yakalama Oranı (TPR):** `%96.58` (95% GA: `[%95.70, %97.49]`)
- **Yanlış Pozitif Oranı (FPR):** `%1.97` (95% GA: `[%0.00, %4.40]`)
- **6-Sınıflı Hile Ailesi Sınıflandırma (Oturum):** Accuracy = `%95.39`, Macro-F1 = `%94.46`
