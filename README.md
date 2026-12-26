# Kaotik Çok-Cisimli Manyetik Sistemlerde Vekil Modelleme ve Hibrit Hızlandırma

**TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri — Yazılım**

Bu proje, MAGLY mıknatıs taşlarını kontrollü bir bilimsel test ortamı olarak kullanarak **heterojen 2D manyetik dipol fiziğini** simüle eder, **40.000 senaryoluk sentetik veri seti** üretir ve ağır fizik hesaplarını milisaniyeler içinde tahmin edebilen **Vekil Yapay Zeka Modelleri** (`LightGBM`, `XGBoost`, `Random Forest` ve **RTX 3050 CUDA üzerinde PyTorch Graf Sinir Ağı**) eğitip karşılaştırır.

📄 **[Sonuç Raporunu Görüntüle (PDF)](outputs/MAGLY_Sonuc_Raporu.pdf)**

---

## Öne Çıkan Sonuçlar

| Metrik | Sonuç | Açıklama |
| :--- | :---: | :--- |
| **Isı Haritası Hızlanması** | **37,6× daha hızlı** | `12` taşlı, `55×55×4` (7.112 değerlendirme) haritası: `2.608,6 ms` → **`69,4 ms`** (`LightGBM`) |
| **Kalabalık Tahta Yanlış Alarm (FPR)** | **4,1× düşüş** | Hiç görülmemiş `14–19` taşlı tahtalarda: `%34,73` (`t=0` kuralı) → **`%8,53`** (`PyTorch GNN`) |
| **Hibrit (GNN + Fizik) Doğruluk** | **`%99,88`** | Fizik simülasyonlarının **`~%80`'i atlanırken** neredeyse hatasız karar |
| **Normal Test (`4–13` taş)** | **`%96,95` Acc / `%99,63` AUC** | `LightGBM` (43 fizik bilgili öznitelik) |

### Fizik vs. Yapay Zeka Risk Isı Haritası
![Fizik vs LightGBM vs PyTorch GNN Isı Haritası](outputs/benchmark/ai_vs_physics_heatmap.png)

### Model Kıyaslaması ve Hibrit (AI + Fizik) Eğrisi
![Model Kıyaslaması ve Hibrit Analiz](outputs/benchmark/model_comparison.png)

### Veri Seti Özeti (40.000 Senaryo, Sıfır Veri Sızıntısı)
![Veri Seti Özeti](outputs/datasets/dataset_overview.png)

---

## Kurulum ve Çalıştırma

> **Not:** `.venv/` klasörü büyüklüğü (PyTorch CUDA) ve bilgisayara özel yollar içerdiği için GitHub'a yüklenmez. Aşağıdaki komutlarla sıfırdan kurabilirsiniz.

```bash
# 1. Sanal ortam oluştur ve etkinleştir (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Temel ve klasik ML paketlerini kur
pip install -r requirements.txt

# 3. (Opsiyonel) RTX / NVIDIA GPU için CUDA destekli PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### İnteraktif Canlı Demo (Fizik vs. Yapay Zeka)
`run_demo.bat` dosyasına çift tıklayın veya terminalde çalıştırın:
```bash
python -m src.physics.interactive_demo
```
* **Fareyi gezdirme:** Canlı yapay zeka patlama olasılığı tahmini (`~5 ms`)
* **`Y`:** Anlık Yapay Zeka Isı Haritası (`LightGBM`)
* **`H`:** Gerçek Fizik Motoru Isı Haritası (`Numba`) — ikisinin süresini ve uyumunu yan yana karşılaştırır
* **Sol Tık:** Taş bırak · **Tekerlek / `A`-`D`:** Döndür · **`Q`/`E`:** Boyut · **`Z`:** Geri al · **`G`:** Yeni tahta

### Deney Hattını Yeniden Üretme
```bash
# Fizik motoru birim testleri (9/9)
python -m pytest -v tests/test_physics.py

# 40.000 senaryoluk veri seti üretimi (~17 sn)
python -m src.data.generate_dataset
python -m pytest -v tests/test_dataset.py

# Klasik ML modelleri ve temel kurallar
python -m src.models.tabular_ml

# PyTorch Graf Sinir Ağı (GNN) eğitimi
python -m src.models.gnn_model

# Birleşik kıyaslama, hibrit analiz ve hız testleri
python -m src.eval.benchmark

# PDF sonuç raporu üretimi
python -m src.eval.export_pdf_report
```

---

## Proje Klasör Yapısı

```text
├── configs/
│   └── physics_config.yaml      # Taş çap aralığı, sürtünme, çember çapı, d_crit
├── src/
│   ├── physics/                 # Numba hızlandırmalı heterojen 2D dipol motoru & canlı GUI
│   ├── data/                    # Çok çekirdekli, sıfır sızıntılı veri üretici
│   ├── models/                  # Öznitelik/graf çıkarıcılar, Baseline, RF/XGB/LGBM, GNN
│   └── eval/                    # Benchmark, hibrit analiz ve PDF rapor üretici
├── tests/                       # Otomatik pytest doğrulama testleri
├── outputs/                     # Grafik çıktıları, JSON özetleri, hafif modeller ve PDF rapor
├── requirements.txt
└── run_demo.bat
```
