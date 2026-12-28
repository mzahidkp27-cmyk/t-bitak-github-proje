# Kaotik Çok-Cisimli Manyetik Sistemlerde Vekil Modelleme ve Hibrit Hızlandırma

**TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri — Yazılım**

Bu proje, MAGLY mıknatıs taşlarını kontrollü bir test ortamı olarak kullanarak **heterojen 2D manyetik dipol fiziğini** simüle eder, **40.000 senaryoluk veri seti** üretir ve ağır fizik hesaplarını hızlandıran **Vekil Yapay Zeka Modelleri** (`LightGBM`, `XGBoost`, `Random Forest` ve **PyTorch `SO(2)` Graf Sinir Ağı**) ile **sızıntısız hibrit (AI + Fizik)** yönlendirmeyi uçtan uca ölçer.

📄 **[Denetlenmiş Sonuç Raporunu Görüntüle (PDF)](outputs/MAGLY_Sonuc_Raporu.pdf)** · 🧪 **[Gerçek Taş Kalibrasyon Protokolü](configs/calibration_protocol.md)**

---

## Doğrulanmış Sonuçlar (P0 + P1 + P2)

> **Kalibrasyon Notu:** `configs/physics_config.yaml` içindeki taş boyutları, kütle, sürtünme ve `d_crit` parametreleri henüz deneysel olarak ölçülmemiş **varsayım / fotoğraftan kestirim** değerleridir. Ölçüm protokolü [`configs/calibration_protocol.md`](configs/calibration_protocol.md) dosyasındadır.

### 1. Tek Başına Vekil Modeller (`test_id`: 4–13 taş, `test_extrap`: görülmemiş 14–19 taş)
| Model | `test_id` Acc | `test_id` F1 | `test_id` AUC | `test_extrap` Acc | `test_extrap` F1 | `test_extrap` AUC | `test_extrap` FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mesafe Eşiği (`Baseline-Dist`) | %89,05 | %89,99 | %94,13 | %91,17 | %94,70 | %93,11 | %25,75 |
| Başlangıç Kuvveti `t=0` (`Baseline-t0`) | %91,77 | %92,87 | %95,29 | %94,20 | %96,64 | %95,21 | %34,73 |
| Random Forest | %96,88 | %97,12 | %99,62 | %96,50 | %97,91 | %99,01 | %14,07 |
| XGBoost | %96,70 | %96,95 | %99,62 | %96,35 | %97,82 | %99,11 | %13,47 |
| **LightGBM** | **%96,95** | **%97,17** | **%99,63** | %96,43 | %97,86 | **%99,13** | %12,13 |
| **PyTorch GNN (`SO(2)`, ham)** | %95,80 | %96,06 | %99,42 | %95,78 | %97,44 | %98,93 | **%8,53** |

* **3 Bağımsız Seed (`test_extrap`, 2026 / 9001 / 9002):** `LightGBM` `%97,08 ± 0,90` (FPR `%8,46 ± 3,53`) · `PyTorch GNN` `%95,96 ± 0,38` (FPR **`%6,63 ± 1,75`**).
* **Değişmezlik Denetimi:** `LightGBM` tam `O(2)` değişmezdir. Ham `PyTorch GNN` `SO(2)` dönme ve tam düğüm permütasyonuna değişmez olup yansımada `0,1280` sapma göstermiştir; `predict_gnn_probs(..., symmetrize_reflection=True)` modu bu farkı **`1,19×10⁻⁷`** düzeyine indirir.

### 2. Gerçek (Sızıntısız) Hibrit Sistem (`val`-seçili ~%20 fallback marjı, 5 tekrar)
Kararsız örneklerde gerçek `simulate_system()` çağrılarak ve test etiketleri tahmin üretiminden tamamen dışlanarak ölçülmüştür:

| Yapılandırma | Bölüm | Doğruluk | FPR | Atlanan Çağrı | Toplam ms | Gerçek Hızlanma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM + Fizik` (Kalibre)** | `test_id` | **`%99,88`** | `%0,27` | `%80,8` | `1.447,2` | **`1,56 ± 0,02×`** |
| **`LightGBM + Fizik` (Kalibre)** | `test_extrap` | **`%99,92`** | `%0,45` | `%77,2` | `4.670,9` | **`1,69 ± 0,10×`** |
| `PyTorch GNN + Fizik` (Kalibre) | `test_id` | `%99,50` | `%0,11` | `%80,7` | `2.315,9` | `0,98 ± 0,07×` |
| `PyTorch GNN + Fizik` (Kalibre) | `test_extrap` | `%99,42` | `%0,00` | `%74,7` | `5.867,6` | `1,34 ± 0,05×` |

> **Amdahl Yasası Bulgusu:** Çağrıların ~%77–81’i atlansa da sınır vakalar (yavaş kayma/dönme) ortalama simülasyondan ~3× uzun sürdüğü için gerçek uçtan uca hibrit hızlanma `1,44–1,73×` bandındadır. Tek başına `55×55×4` (7.112 eval) ısı haritasında ise (son tek koşu) Numba Fizik `7.591,1 ms`, **`LightGBM` `101,5 ms` (`74,8×`, `MAE = 0,0401`)**, `GNN` `2.008,5 ms` (`3,8×`, `MAE = 0,0603`) sürmüştür.

### 3. Zaman Adımı (`dt`) Yakınsaması ve `float32` Yeniden Simülasyon
* `dt ∈ {0.001, 0.0005, 0.00025, 0.000125} s` (200 senaryo): **%100,0 karar uyumu**; varsayılan `dt = 0.0005 s` ortalama konum farkı **`0,071 mm`**.
* `float32` kaydedilen `.npz` test bölümleri yeniden simüle edildiğinde etiketlerle uyum: `test_id` **`%100,000`** (`0` fark), `test_extrap` **`%100,000`** (`0` fark).

---

## Görseller

![Fizik vs LightGBM vs PyTorch GNN Isı Haritası](outputs/benchmark/ai_vs_physics_heatmap.png)
![Model Kıyaslama ve Gerçek Hibrit Eğrisi](outputs/benchmark/model_comparison.png)
![Genelleme, Çoklu Seed ve OOD Fizik Analizi](outputs/benchmark/generalization_breakdown.png)

---

## Kurulum ve Çalıştırma

### Seçenek 1: Tam Kurulum (CPU — PyTorch dahil)
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Seçenek 2: NVIDIA GPU / CUDA 12.x (RTX 3050 için önerilen)
```bash
pip install -r requirements-core.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Seçenek 3: Hafif Kurulum (PyTorch OLMADAN)
Fizik motoru, veri üretimi, canlı `LightGBM` demosu ve `tabular_ml.py` için PyTorch gerekmez *(ancak `gnn_model.py` ve `benchmark.py` PyTorch gerektirir)*:
```bash
pip install -r requirements-core.txt
```

### Komutlar
```bash
# Canlı demo (Y: LightGBM haritası, H: Gerçek fizik haritası)
python -m src.physics.interactive_demo   # veya run_demo.bat

# Tüm otomatik doğrulama testleri (34/34)
python -m pytest -v tests/

# Veri üretimi, model eğitimi ve analizler
python -m src.data.generate_dataset
python -m src.models.tabular_ml
python -m src.models.gnn_model
python -m src.eval.benchmark
python -m src.eval.physics_validation
python -m src.eval.generalization_analysis

# Taşınabilir PDF rapor (Chrome/Edge PATH'ten bulunur veya MAGLY_BROWSER_PATH verilir)
python -m src.eval.export_pdf_report
```
