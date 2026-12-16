# Echophobia Hybrid Anti-Cheat System

Çok oyunculu asimetrik korku oyunu **Echophobia** (Unity 6 + Photon PUN 2) için geliştirilen iki katmanlı (**statik + davranışsal yapay zekâ**) hile tespit sistemi.

Bu depo, Afyon Kocatepe Üniversitesi Bilgisayar Mühendisliği Bölümü **BM405 Bitirme Projesi** kapsamında gerçekleştirilen veri analizi, hile simülasyonu, denetimli/denetimsiz makine öğrenmesi deneyleri, **Unity 6 Sentis ONNX** dışa aktarımı, Unity C# entegrasyon bileşenleri ve sonuç raporlarını içermektedir.

---

## Sistem Mimarisi

```text
[Oyuncu İstemcisi (Unity 6 + Photon PUN 2)]
   ├── Katman 1 (Statik & Sunucu Saati Koruması)
   │     ├── Hazır Bellek Koruması (Anti-Cheat Toolkit / ACTk)
   │     └── ServerTimestampValidator.cs (Photon ServerTimestamp kayması + Time.timeScale + yetkili hız)
   │
   └── Katman 2 (Davranışsal Yapay Zekâ — 10 Hz Telemetri -> 30s Kayan Pencere -> 79 Öznitelik)
         ├── Modül 1: Cheat Modeling (Denetimli — CatBoost / XGBoost / LightGBM / Sentis MLP) -> CM% + 6-Sınıf Teşhis
         ├── Modül 2: Player Modeling (Denetimsiz, 0 Hile Verisi — Küme Gaussian + PyTorch Autoencoder) -> PM%
         └── Modül 3: Hibrit Decider (OC = w·CM + (1-w)·PM & Max-Gate) -> Oturum Top-%35 Birleştirme -> MasterClient RPC
```

## Veri Seti ve Doğrulama Protokolü

* **Gerçek Oyuncu Telemetrisi:** Echophobia demosundan `10 Hz` frekansla toplanan **154 gerçek oturum** (`381.275` tick, `10,59` saat, `54` benzersiz `playerGuid`; `111` Runner, `43` Hunter).
* **Hile Senaryoları:** `speedhack`, `aimbot`, `wallhack` (ekolokasyon körlüğü ve sahte ses tuzağı tabanlı), `resource_exploit` (stamina/cooldown/fly) ve `macro_bot` ailelerinin hem **blatant (açık)** hem **stealth (gizli)** profilleri.
* **Sızıntısız Doğrulama:** Tüm deneyler oyuncu kimliğine (`playerGuid`) göre izole edilmiş **5 katlı `StratifiedGroupKFold`** ile yürütülmüştür (test katındaki hiçbir oyuncu eğitimde yer almaz). Oturum karar eşikleri kat bazlı iç içe (nested) ≤%1 FPR bütçesiyle kalibre edilmiştir.

## Temel Deney Sonuçları

### 1. Literatür Karşılaştırması ve Ana Performans (30 sn Pencere, Oturum Düzeyi)

| Sistem / Referans | Yöntem | Oturum F1 | TPR / Acc | FPR | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Alayed (2015) [Unity3D, 60s] | SVM-RBF (Cheat Modeling) | — | %97,30 | %2,60 | — |
| Alayed (2015) [Unity3D, 60s] | Multivariate Gaussian (PM Avg) | %94,00 | %93,10 | — | — |
| Austad (2023) [BYU MSc] | RF / SVM (Öznitelik Seçimi) | %87,00 | — | — | — |
| Weatherton (2025) [GWU D.Eng.] | RF/XGB/CatBoost (Oturum) | %95,83 | %95,83 | %0,00 | — |
| **Modül 1 (CatBoost, 30s)** | Oyuncu-İzolasyonlu CV + Oturum | **%98,16** | **%96,58** | %1,97 | **0,9974** |
| **Modül 2 (Küme Gaussian + AE)** | **Sıfır Hile Verisiyle** Denetimsiz | — | %75,0 (@%5 FPR) | %1,32 (@%1) | **0,9446** |
| **Modül 3 (Hibrit, w = 0,80)** | CatBoost CM + PM Füzyon | **%98,26** | **%96,78** | %1,97 (`w=0,70`: **%1,32**) | **0,9969** |
| **Unity 6 Sentis ONNX** | Birleşik Sinir Ağı (CM+AE, `0,098 ms`) | **%94,09** | %89,01 | %1,97 | **0,9907** |

### 2. Öne Çıkan Deneysel Bulgular

* **Ekolokasyon / Oyun Durumu Ablasyonu (`p < 0,0001`):** Yalnızca girdi/kinematik öznitelikleri (`49`) yerine oyun durumu ve ekolokasyon öznitelikleri (`79`) eklendiğinde tüm ağaç modellerinde sıkı oturum TPR'si **`+10,2` ile `+12,5` puan** yükselmiştir.
* **6-Sınıflı Hile Teşhisi:** Oturum düzeyinde `%95,39` doğruluk ve `%94,46` Macro-F1.
* **Sıfır-Gün (Leave-One-Cheat-Out) Dayanıklılığı:** Eğitimden tamamen çıkarılan `speedhack` ailesinde yalnızca denetimli model `%3,3` TPR (`0,4545` AUC) verirken, Hibrit Decider yakalama oranını **`+31,6` puan** (`0,8909` AUC) artırmıştır.
* **Unity 6 Sentis ONNX Profili:** `models/echophobia_hybrid_anticheat.onnx` — `257,2 KB`, yalnızca saf `ai.onnx` (opset 12) operatörleri, PyTorch ile `onnxruntime` farkı `7,15e-07`, CPU çıkarım süresi **`0,0980 ms/pencere`**.

<p align="center">
  <img src="reports/figures/phase5_final/01_literature_benchmark_comparison.png" width="90%" alt="Literatür Karşılaştırması" />
</p>

---

## Proje Yapısı

```text
Echophobia_Anti_Cheat/
├── configs/config.yaml                   # Veri yolları, pencere boyutları, CV ve FPR ayarları
├── src/
│   ├── config.py                         # Yapılandırma yükleyici
│   ├── data_loader.py                    # 154 JSON oturum yükleyici + kinematik/kamera/ekolokasyon türevleri
│   ├── cheat_simulator.py                # 5 hile ailesi x 2 zorluk (blatant / stealth) simülatörü
│   ├── feature_engineering.py            # 79 öznitelikli kayan pencere çıkarıcı (49 Input + 30 GameState)
│   └── metrics.py                        # Oturum birleştirme, iç içe FPR eşikleme, Bootstrap %95 GA, t-test
├── scripts/
│   ├── 01_eda_human_baseline.py          # Faz 1: 154 oturum EDA ve doğal insan sınırları
│   ├── 02_build_datasets.py              # Faz 2: Hile simülasyonu ve oyuncu-izolasyonlu 10s/30s/60s veri setleri
│   ├── 03_module1_cheat_modeling.py      # Faz 3 (Modül 1): 7 sınıflandırıcı, ablasyon, öznitelik seçimi, 6-sınıf
│   ├── 04_module2_player_modeling.py     # Faz 3 (Modül 2): Sıfır hile verisiyle denetimsiz anomali modelleri
│   ├── 05_module3_decider_and_onnx.py    # Faz 3 (Modül 3): Hibrit Decider, Zero-Day testi ve Sentis ONNX export
│   ├── 06_literature_comparison_report.py# Literatür karşılaştırma özet tablosu ve grafiği
│   ├── 07_validate_real_unity_cheats.py  # Unity içi canlı hile kayıtları için sıfır-atış (zero-shot) doğrulayıcı
│   └── 08_build_tubitak_report.py        # TÜBİTAK 2209-A formatında HTML / PDF / DOCX sonuç raporu üreticisi
├── models/
│   ├── echophobia_hybrid_anticheat.onnx  # Unity 6 Sentis uyumlu birleşik hibrit ONNX modeli (257 KB)
│   └── feature_contract.json             # 79 öznitelik sırası, kalibre eşikler ve ONNX doğrulama metrikleri
├── unity_integration/
│   ├── ServerTimestampValidator.cs       # Katman 1: Photon ServerTimestamp & yetkili hız doğrulayıcı
│   ├── AntiCheatFeatureExtractor.cs      # 300-tick halka tamponunda 79 özniteliğin birebir C# karşılığı
│   ├── HybridAntiCheatManager.cs         # Katman 2: Unity 6 Sentis ONNX çalıştırıcı + oturum RPC bayraklama
│   └── CheatTestHarness.cs               # Geliştirme derlemeleri için kontrollü canlı hile test aracı (F5-F8)
└── reports/
    ├── Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.pdf
    ├── Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.docx
    ├── FINAL_LITERATURE_COMPARISON.md
    └── figures/                          # Tüm fazlara ait yüksek çözünürlüklü (300 DPI) grafikler
```

---

## Kurulum ve Yeniden Üretilebilirlik

```powershell
# 1. Sanal ortam ve bağımlılıkların kurulumu (Python 3.11+ / 3.13)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Deney hattının uçtan uca çalıştırılması
python scripts/01_eda_human_baseline.py
python scripts/02_build_datasets.py
python scripts/03_module1_cheat_modeling.py
python scripts/04_module2_player_modeling.py
python scripts/05_module3_decider_and_onnx.py
python scripts/06_literature_comparison_report.py
python scripts/08_build_tubitak_report.py
```

### Unity 6 Sentis Entegrasyonu

1. Unity Package Manager üzerinden `com.unity.sentis` (v2.1+) paketini yükleyin ve `Project Settings → Player → Scripting Define Symbols` bölümüne `UNITY_SENTIS` ekleyin.
2. `unity_integration/*.cs` dosyalarını projenin `Assets/Scripts/AntiCheat/` klasörüne, `models/echophobia_hybrid_anticheat.onnx` dosyasını ise `Assets/AI_Models/` altına yerleştirin.
3. Sahnedeki kalıcı yönetici objeye `ServerTimestampValidator` ve `HybridAntiCheatManager` bileşenlerini ekleyip `_hybridModelAsset` alanına ONNX modelini atayın.
4. Canlı sıfır-atış saha doğrulaması için `CheatTestHarness.cs` ile kaydedilen oturumları `data/real_cheat_sessions/` klasörüne koyup doğrulayıcıyı çalıştırın:
   ```powershell
   python scripts/07_validate_real_unity_cheats.py --input-dir data/real_cheat_sessions
   ```

---

## Rapor ve Kaynaklar

Projenin tam sonuç raporuna [Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.pdf](reports/Echophobia_AntiCheat_TUBITAK_2209A_Sonuc_Raporu.pdf) dosyasından ulaşılabilir.

**Başlıca Referanslar:** Alayed (2015), Silva (2022), Austad (2023), Bruno (2024), Weatherton (2025), Galli vd. (2011), Pinto vd. (2021).
