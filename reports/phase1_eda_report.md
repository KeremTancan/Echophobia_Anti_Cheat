# Faz 1 — Anti-Cheat Human Baseline (Doğal İnsan Profili) EDA Raporu

## 1. Veri Seti Genel Özeti
- **Toplam Oturum:** `154` (`Runner: 111`, `Hunter: 43`)
- **Toplam Telemetri Hacmi:** `381,275` tick (10 Hz ≈ `10.59` saat canlı oynanış)
- **Benzersiz Oyuncu (`playerGuid`):** `54` (`≥5` oturumlu `5`, `≥3` oturumlu `18` oyuncu)
- **Oturum Süresi:** Medyan `259.4 sn`, Min `27.4 sn`, Maks `420.2 sn`
- **Zamanlama Kalitesi (`0.02s ≤ dt ≤ 0.50s`):** `%99.96` geçerli ardışık adım (`dt > 0.5s` boşluk sayısı: `0`)

## 2. Fiziksel Hareket Sınırları ve Uç Değer Denetimi
| Rol / Durum | Ortalama (m/s) | p95 (m/s) | p99 (m/s) | p99.9 (m/s) | Maks (m/s) |
|---|---:|---:|---:|---:|---:|
| Runner (Sağlıklı) | 2.53 | 6.00 | 6.00 | 6.12 | 32.94 |
| Hunter (Normal) | 3.31 | 6.00 | 6.00 | 7.47 | 18.80 |
| Hunter (Pounce) | 6.20 | 9.90 | 10.00 | 10.00 | 10.00 |
| Hunter (Stun) | 2.70 | 6.00 | 8.53 | 9.01 | 9.01 |

- **Yüksek Hız (`vel > 12 m/s`) Denetimi:** Toplam `41` tick; rol dağılımı `{'Runner': 30, 'Hunter': 11}`, pounce oranı `%0.0`, havada olma oranı `%7.3`.
- **Hız Tutarsızlığı (`|Δpos/Δt - vel|`):** Runner p99 = `2.66 m/s`, Hunter p99 = `2.68 m/s`.

## 3. Kamera ve Nişan Biyomekaniği (Aimbot Referansı)
- **Açısal Hız (`ang_speed`):** Medyan `2.2°/s`, p95 `233.2°/s`, p99 `486.0°/s`, p99.9 `874.6°/s`, Maks `1912.2°/s`.
- **Crosshair Düşman Üzerinde Oranı:** Runner `%0.78`, Hunter `%2.95`.

## 4. Ekolokasyon ve Duyusal Körlük Profili (Wallhack / ESP Referansı)
| Rol | Duyusal Rejim | Tick Payı (%) | Medyan `|enemyAng|` (°) | ±15° Kilit (%) | Ort. Yaklaşma Hızı (m/s) |
|---|---|---:|---:|---:|---:|
| Runner | Visual Sight | 30.5% | 53.5° | 26.2% | +0.38 |
| Runner | Real Noise Only | 14.7% | 76.7° | 12.3% | +0.31 |
| Runner | Fake Noise Only | 3.2% | 67.6° | 13.5% | +0.09 |
| Runner | Sensory Blind | 51.6% | 69.6° | 12.3% | +0.44 |
| Hunter | Visual Sight | 48.0% | 32.0° | 33.6% | +0.18 |
| Hunter | Real Noise Only | 19.1% | 56.4° | 18.3% | -0.00 |
| Hunter | Fake Noise Only | 2.1% | 58.0° | 18.8% | +0.23 |
| Hunter | Sensory Blind | 30.8% | 50.7° | 10.3% | +0.62 |

## 5. Kaynak / Durum Değişmezleri (Resource Invariants)
- **Runner Koşarken Stamina Hızı (`Δstam/Δt`):** Medyan `-15.00/s`, p95 `0.00/s`.
- **Runner Dinlenirken Stamina Yenilenmesi:** Medyan `10.00/s`.
- **Cooldown Azalma Hızı (`ΔabilCd/Δt`):** Medyan `-1.00 s/s` (teorik: `-1.00 s/s`).

## 6. Üretilen Grafikler
- `reports/figures/phase1_eda/01_dataset_overview.png`
- `reports/figures/phase1_eda/02_locomotion_physics_bounds.png`
- `reports/figures/phase1_eda/03_camera_aim_biomechanics.png`
- `reports/figures/phase1_eda/04_echolocation_wallhack_baseline.png`
- `reports/figures/phase1_eda/05_resource_state_invariants.png`
- `reports/figures/phase1_eda/06_input_timing_runs.png`
