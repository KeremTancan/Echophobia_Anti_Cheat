# Faz 3 — Modül 3: Hibrit Decider Füzyon, Zero-Day Testi ve Unity Sentis ONNX Raporu

## 1. Sıfır-Gün (Zero-Day) Hile Dayanıklılığı (Leave-One-Cheat-Family-Out)
Her satırda ilgili hile ailesi denetimli eğitimden **tamamen çıkarılmış**, yalnızca diğer 4 hileyle eğitilen CM modeli, hilesiz eğitilen PM modeli ve Hibrit Decider kıyaslanmıştır (`≤%2` oturum FPR bütçesi):
| Görülmemiş Hile Ailesi | CM-Only AUC (TPR) | PM-Only AUC (TPR) | Hibrit Decider AUC (TPR) | ΔTPR (Hibrit - CM) |
|---|---:|---:|---:|---:|
| `speedhack` | 0.4545 (3.3%) | 0.9166 (61.5%) | **0.8909 (34.9%)** | +31.6% |
| `aimbot` | 0.9694 (76.6%) | 0.9167 (61.5%) | **0.9707 (71.1%)** | -5.6% |
| `wallhack` | 0.9943 (96.1%) | 0.9368 (52.6%) | **0.9923 (91.1%)** | -4.9% |
| `resource_exploit` | 0.8270 (51.6%) | 0.9618 (75.7%) | **0.9466 (55.6%)** | +3.9% |
| `macro_bot` | 0.9407 (60.5%) | 0.9911 (96.7%) | **0.9885 (81.2%)** | +20.7% |

## 2. Unity Sentis Birleşik Hibrit ONNX Modeli (`echophobia_hybrid_anticheat.onnx`)
- **5-Katlı Oyuncu İzolasyonlu CV (Oturum Düzeyi):** ROC-AUC = `0.9907` (95% GA: `[0.9843, 0.9956]`), Strict TPR = `%89.01`, Strict FPR = `%1.97` (`FP = 3/152`), F1 = `%94.09`.
- **ONNX Boyutu & Uyumluluk:** `257.2 KB`, Domainler = `['ai.onnx']` (`ai.onnx.ml` yok → %100 Unity Sentis uyumlu!), Opset = `12`.
- **Sayısal Tutarlılık (`PyTorch` vs `onnxruntime`):** Maks fark = `7.15e-07`.
- **Çıkarım Gecikmesi (CPU, tek pencere):** **`0.0980 ms`** (~`10,203` pencere/saniye).
