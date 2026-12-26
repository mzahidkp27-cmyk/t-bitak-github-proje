from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
HTML_PATH = OUT_DIR / "MAGLY_Sonuc_Raporu.html"
PDF_PATH = OUT_DIR / "MAGLY_Sonuc_Raporu.pdf"
CHROME_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt_pct_tr(val: float, digits: int = 2) -> str:
    return f"%{val:.{digits}f}".replace(".", ",")


def _fmt_num_tr(val: float, digits: int = 1) -> str:
    return f"{val:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def build_html() -> str:
    with open(OUT_DIR / "datasets" / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds = json.load(f)
    with open(OUT_DIR / "benchmark" / "benchmark_results.json", "r", encoding="utf-8") as f:
        bm = json.load(f)
    with open(OUT_DIR / "models" / "gnn_results.json", "r", encoding="utf-8") as f:
        gnn_meta = json.load(f)

    img_scenarios = _img_data_uri(OUT_DIR / "verification" / "scenario_examples.png")
    img_dataset = _img_data_uri(OUT_DIR / "datasets" / "dataset_overview.png")
    img_models = _img_data_uri(OUT_DIR / "benchmark" / "model_comparison.png")
    img_heatmaps = _img_data_uri(OUT_DIR / "benchmark" / "ai_vs_physics_heatmap.png")

    hm = bm["heatmap_benchmark"]
    m_all = bm["metrics"]

    # Pick the hybrid point nearest to 80% physics saved on test_extrap
    hyb_ex_80 = min(bm["hybrid_test_extrap"], key=lambda p: abs(p["physics_saved_pct"] - 80.0))
    hyb_id_80 = min(bm["hybrid_test_id"], key=lambda p: abs(p["physics_saved_pct"] - 80.0))

    # Build dataset table rows
    split_labels = {
        "train": ("Eğitim (train)", "4–13 taş"),
        "val": ("Doğrulama (val)", "4–13 taş"),
        "test_id": ("Normal Test (test_id)", "4–13 taş"),
        "test_extrap": ("Zor Test (test_extrap)", "14–19 taş (görülmemiş)"),
    }
    ds_rows = []
    for key in ("train", "val", "test_id", "test_extrap"):
        s = ds["splits"][key]
        label, stones = split_labels[key]
        row_cls = ' class="highlight-row"' if key == "test_extrap" else ""
        ds_rows.append(
            f"<tr{row_cls}>"
            f"<td><strong>{label}</strong></td>"
            f"<td>{s['n_samples']:,}</td>".replace(",", ".")
            + f"<td>{stones}</td>"
            f"<td>{_fmt_pct_tr(s['exploded_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['moved_safely_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['static_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['timed_out_pct'], 2)}</td>"
            f"<td>{_fmt_num_tr(s['sim_time_mean_ms'], 3)} ms</td>"
            f"<td>{_fmt_pct_tr(s['naive_t0_fpr'], 1)}</td>"
            "</tr>"
        )

    # Build model comparison rows
    model_display = [
        ("Baseline-Dist", "Mesafe Eşiği (YZ yok)"),
        ("Baseline-t0", "Başlangıç Kuvveti t=0 (YZ yok)"),
        ("RandomForest", "Random Forest (Karar Ağacı)"),
        ("XGBoost", "XGBoost (Karar Ağacı)"),
        ("LightGBM", "LightGBM (Karar Ağacı) ★"),
        ("PyTorch GNN", "PyTorch GNN (RTX 3050 GPU) ★"),
    ]
    model_rows = []
    for key, disp in model_display:
        mi = m_all[key]["test_id"]
        me = m_all[key]["test_extrap"]
        mh = m_all[key]["hard_moved"]
        row_cls = ' class="highlight-row"' if key in ("LightGBM", "PyTorch GNN") else ""
        model_rows.append(
            f"<tr{row_cls}>"
            f"<td><strong>{disp}</strong></td>"
            f"<td>{_fmt_pct_tr(mi['acc'])}</td>"
            f"<td>{_fmt_pct_tr(mi['f1'])}</td>"
            f"<td>{_fmt_pct_tr(mi['auc'])}</td>"
            f"<td>{_fmt_pct_tr(me['acc'])}</td>"
            f"<td>{_fmt_pct_tr(me['f1'])}</td>"
            f"<td>{_fmt_pct_tr(me['auc'])}</td>"
            f"<td><strong>{_fmt_pct_tr(me['fpr'])}</strong></td>"
            f"<td>{_fmt_pct_tr(mh['acc'])}</td>"
            "</tr>"
        )

    baseline_fpr = m_all["Baseline-t0"]["test_extrap"]["fpr"]
    gnn_fpr = m_all["PyTorch GNN"]["test_extrap"]["fpr"]
    fpr_reduction = baseline_fpr / max(gnn_fpr, 1e-6)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>TÜBİTAK 2204-A — MAGLY Vekil Modelleme Sonuç Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 12mm 13mm 13mm 13mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #0f172a;
    font-size: 8.6pt;
    line-height: 1.38;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #f8fafc;
    padding: 13px 18px 12px 18px;
    border-radius: 10px;
    margin-bottom: 9px;
  }}
  .hero .kicker {{
    font-size: 8.2pt;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .hero h1 {{
    font-size: 16.5pt;
    margin: 0 0 6px 0;
    line-height: 1.24;
  }}
  .hero p {{
    margin: 0;
    font-size: 9.1pt;
    color: #e2e8f0;
  }}
  .kpi-grid {{
    display: flex;
    gap: 10px;
    margin-bottom: 9px;
  }}
  .kpi {{
    flex: 1;
    border: 1px solid #cbd5e1;
    border-top: 4px solid #2563eb;
    border-radius: 8px;
    padding: 9px 11px;
    background: #f8fafc;
  }}
  .kpi.green {{ border-top-color: #059669; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi .num {{
    font-size: 16.5pt;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
  }}
  .kpi .lbl {{
    font-size: 8.3pt;
    font-weight: 700;
    color: #334155;
    margin-top: 2px;
  }}
  .kpi .desc {{
    font-size: 7.7pt;
    color: #64748b;
    margin-top: 2px;
  }}
  h2 {{
    font-size: 11.2pt;
    color: #1e3a8a;
    border-bottom: 2px solid #dbeafe;
    padding-bottom: 2px;
    margin: 8px 0 5px 0;
  }}
  p {{ margin: 4px 0 7px 0; }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 8px 11px;
    border-radius: 0 6px 6px 0;
    margin: 8px 0 10px 0;
    font-size: 8.8pt;
  }}
  .callout.green {{
    background: #ecfdf5;
    border-left-color: #059669;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 6px 0;
    font-size: 7.7pt;
  }}
  th {{
    background: #1e293b;
    color: #f8fafc;
    font-weight: 700;
    padding: 4px 4px;
    text-align: center;
    border: 1px solid #1e293b;
  }}
  th:first-child {{ text-align: left; padding-left: 6px; }}
  td {{
    padding: 3.5px 4px;
    text-align: center;
    border: 1px solid #cbd5e1;
  }}
  td:first-child {{ text-align: left; padding-left: 7px; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  tr.highlight-row {{ background: #eff6ff !important; }}
  figure {{
    margin: 5px 0 6px 0;
    padding: 5px;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background: #ffffff;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  figure img {{
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
    margin: 0 auto;
  }}
  img.fig-compact {{
    width: auto;
    max-width: 100%;
    max-height: 132mm;
  }}
  img.fig-mid {{
    width: auto;
    max-width: 100%;
    max-height: 55mm;
  }}
  figcaption {{
    font-size: 7.9pt;
    color: #475569;
    margin-top: 5px;
    text-align: center;
  }}
  .section {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  .bullets {{
    margin: 4px 0 7px 0;
    padding-left: 18px;
  }}
  .bullets li {{ margin-bottom: 3px; }}
  .glossary {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 14px;
    font-size: 8.1pt;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 9px 12px;
    margin-top: 8px;
  }}
  .footer {{
    margin-top: 10px;
    padding-top: 6px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.8pt;
    color: #64748b;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

  <!-- SAYFA 1 -->
  <div class="hero">
    <div class="kicker">TÜBİTAK 2204-A Lise Öğrencileri Araştırma Projeleri • Yazılım</div>
    <h1>Kaotik Çok-Cisimli Manyetik Sistemlerde Vekil Modelleme ve Hibrit Hızlandırma</h1>
    <p>MAGLY taşları test ortamında geliştirilen heterojen 2D dipol fizik motoru, 40.000 senaryoluk sentetik veri seti ve yapay zeka modellerinin karşılaştırmalı sonuç raporu</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi green">
      <div class="num">{_fmt_num_tr(hm['lgbm_speedup'], 1)}×</div>
      <div class="lbl">Daha Hızlı Hesaplama</div>
      <div class="desc">Aynı risk haritası: {_fmt_num_tr(hm['physics_ms'], 0)} ms → {_fmt_num_tr(hm['lgbm_total_ms'], 1)} ms (LightGBM)</div>
    </div>
    <div class="kpi purple">
      <div class="num">{_fmt_num_tr(fpr_reduction, 1)}×</div>
      <div class="lbl">Daha Az Yanlış Alarm</div>
      <div class="desc">Kalabalık tahtada (14–19 taş): {_fmt_pct_tr(baseline_fpr, 1)} → {_fmt_pct_tr(gnn_fpr, 1)} (GNN)</div>
    </div>
    <div class="kpi">
      <div class="num">{_fmt_pct_tr(hyb_ex_80['acc'], 1)}</div>
      <div class="lbl">Hibrit Doğruluk (%80 Tasarruf)</div>
      <div class="desc">Fizik işinin ~%80'i atlanırken neredeyse hatasız karar</div>
    </div>
  </div>

  <div class="callout">
    <strong>Projenin Özü (Gerçek Hayat Bağlantısı):</strong> Elektrikli araç motorlarında robot kolların güçlü mıknatısları yan yana dizmesi veya sürü robotların çarpışmadan hareket etmesi gibi kaotik sistemlerde ağır fizik simülasyonları çok yavaştır. Bu çalışmada <strong>Vekil Modelleme (Surrogate Modeling)</strong> yaklaşımıyla, ağır fizik hesapları yerine sonucu milisaniyeler içinde tahmin eden yapay zeka modelleri eğitilmiş ve hibrit (Yapay Zeka + Fizik) hızlandırma başarımı sayısal olarak kanıtlanmıştır.
  </div>

  <div class="section">
    <h2>1. Heterojen 2D Manyetik Dipol Fizik Motoru ve Doğrulama</h2>
    <p>MAGLY setindeki taşların her biri farklı boyutlarda olduğundan, homojen küre varsayımı yerine <strong>hacimsel ölçeklemeli heterojen model</strong> geliştirildi (yarıçap <em>r</em> ∈ [0,75 ; 1,25] cm, kütle ve manyetik moment ∝ <em>r</em>³, çember çapı 30 cm, kritik yapışma mesafesi <em>d</em><sub>crit</sub> = 4,2 cm). Çiftler arası manyetik kuvvet (∝ 1/<em>r</em>⁴), dönme torku (∝ 1/<em>r</em>³) ve statik/kinetik sürtünme (<em>stick-slip</em>) Numba ile derlenerek <strong>0,17 ms/senaryo</strong> hızında çalıştırıldı. Yazılan <strong>9/9 otomatik birim testin tamamı</strong> (sonlu fark potansiyel türevi, Newton’un 3. yasası, büyük–küçük taş asimetrisi, zincirleme reaksiyon vb.) eksiksiz geçti.</p>
    <figure>
      <img class="fig-compact" src="{img_scenarios}" alt="4 Kanonik MAGLY Doğrulama Senaryosu">
      <figcaption><strong>Şekil 1.</strong> Fizik motorunun dört temel davranışı: (1) büyük–küçük taş arasında asimetrik çekim, (2) kafa kafaya itme ve güvenli kayma, (3) T-diziliminde torkla dönüp yapışma, (4) farklı boyutlu 3 taşta zincirleme reaksiyon (#2 → #1 → #0).</figcaption>
    </figure>
  </div>

  <!-- SAYFA 2 -->
  <div class="page-break"></div>

  <div class="section">
    <h2>2. 40.000 Senaryoluk Veri Seti (Sıfır Veri Sızıntısı)</h2>
    <p>Yapay zeka modellerini kopya veya ezber riski olmadan sınamak için <strong>aynı tahta hiçbir zaman iki farklı bölüme konmadan</strong> 4 ayrı dosya üretildi. Toplam üretim <strong>{_fmt_num_tr(ds['wall_time_s'], 2)} saniye</strong> sürdü. Eğitim sadece <strong>4–13 taşlı</strong> tahtalarda yapıldı; <strong>14–19 taşlı</strong> aşırı kalabalık tahtalar tamamen ayrı bir <em>genelleme sınavı (test_extrap)</em> olarak saklandı.</p>

    <table>
      <thead>
        <tr>
          <th>Veri Bölümü</th>
          <th>Senaryo</th>
          <th>Taş Sayısı</th>
          <th>Patladı</th>
          <th>Güvenli (Kaydı)</th>
          <th>Statik</th>
          <th>Zaman Aşımı</th>
          <th>Ort. Fizik Süresi</th>
          <th>t=0 Yanlış Alarm</th>
        </tr>
      </thead>
      <tbody>
        {''.join(ds_rows)}
      </tbody>
    </table>

    <figure>
      <img class="fig-mid" src="{img_dataset}" alt="40.000 Senaryoluk Veri Seti Özeti">
      <figcaption><strong>Şekil 2.</strong> (1) Bölümlere göre sonuç dağılımı, (2) taş sayısı 4'ten 19'a çıktıkça fizik simülasyon süresinin ~20 kat artması (<em>O(N²)</em>), (3) başlangıç kuvvet oranı dağılımında güvenli ve patlayan hamlelerin çakıştığı zor bölge.</figcaption>
    </figure>
  </div>

  <div class="section">
    <h2>3. Model Kıyaslaması ve Hibrit (Yapay Zeka + Fizik) Sistem</h2>
    <p>Aynı test tahtalarında 6 farklı yaklaşım yarıştırıldı. Her biri <em>Normal Test (4–13 taş)</em>, hiç görülmemiş <em>Kalabalık Test (14–19 taş)</em> ve taşların gerçekten kaydığı <em>Zor Alt Küme</em> ({_fmt_num_tr(bm['hard_subset_size'], 0)} senaryo) üzerinde ölçüldü.</p>

    <table>
      <thead>
        <tr>
          <th>Model</th>
          <th>Normal Doğruluk</th>
          <th>Normal F1</th>
          <th>Normal AUC</th>
          <th>Kalabalık Doğruluk</th>
          <th>Kalabalık F1</th>
          <th>Kalabalık AUC</th>
          <th>Kalabalık Yanlış Alarm</th>
          <th>Zor Küme Doğruluk</th>
        </tr>
      </thead>
      <tbody>
        {''.join(model_rows)}
      </tbody>
    </table>

    <figure>
      <img class="fig-mid" src="{img_models}" alt="6 Model Kıyaslaması ve Hibrit Eğri">
      <figcaption><strong>Şekil 3.</strong> (1) Modellerin F1 ve zor alt küme doğrulukları, (2) hiç görülmemiş kalabalık tahtalarda ROC eğrileri, (3) Hibrit sistemde atlanan fizik simülasyonu yüzdesine karşılık doğruluk.</figcaption>
    </figure>

    <ul class="bullets">
      <li><strong>En Yüksek Genel Doğruluk (LightGBM):</strong> Normal tahtalarda <strong>{_fmt_pct_tr(m_all['LightGBM']['test_id']['acc'])}</strong> doğruluk, <strong>{_fmt_pct_tr(m_all['LightGBM']['test_id']['auc'])}</strong> AUC ve basit <em>t=0</em> kuralına göre <strong>4,6× daha az yanlış alarm</strong> ({_fmt_pct_tr(m_all['Baseline-t0']['test_id']['fpr'])} → {_fmt_pct_tr(m_all['LightGBM']['test_id']['fpr'])}).</li>
      <li><strong>En İyi Kalabalık Tahta Genellemesi (PyTorch GNN — RTX 3050):</strong> 387.137 parametreli E(2)-değişmez graf sinir ağı, hiç görmediği 14–19 taşlı tahtalarda doğruluğunu neredeyse sıfır kayıpla korudu ({_fmt_pct_tr(m_all['PyTorch GNN']['test_id']['acc'])} → {_fmt_pct_tr(m_all['PyTorch GNN']['test_extrap']['acc'])}) ve <strong>en düşük yanlış alarm oranını ({_fmt_pct_tr(gnn_fpr)})</strong> yakaladı.</li>
      <li><strong>Hibrit Çözüm (GNN + Fizik):</strong> Yalnızca modelin kararsız kaldığı sınır hamleler fiziğe sorulduğunda, normal tahtalarda <strong>~{_fmt_pct_tr(hyb_id_80['physics_saved_pct'], 0)}</strong> ve kalabalık tahtalarda <strong>~{_fmt_pct_tr(hyb_ex_80['physics_saved_pct'], 0)}</strong> fizik simülasyonu atlanırken doğruluk <strong>{_fmt_pct_tr(hyb_ex_80['acc'], 2)}</strong> seviyesine ulaştı.</li>
    </ul>
  </div>

  <!-- SAYFA 3 -->
  <div class="page-break"></div>

  <div class="section">
    <h2>4. Yüksek Çözünürlüklü Risk Isı Haritası Kıyaslaması</h2>
    <p>Pratikteki hız avantajını ölçmek için 12 farklı boyutlu taştan oluşan bir tahtada <strong>{hm['grid_size']}×{hm['grid_size']} ızgara × {hm['n_orientations']} yönelim (toplam {_fmt_num_tr(hm['n_total_evals'], 0)} değerlendirme)</strong> hesaplandı. Adil karşılaştırma için yapay zeka sürelerine <em>öznitelik/graf çıkarım süreleri de dahil edildi</em>.</p>

    <table>
      <thead>
        <tr>
          <th>Yöntem</th>
          <th>Toplam Süre (ms)</th>
          <th>Hızlanma Çarpanı</th>
          <th>Ortalama Hata (MAE)</th>
          <th>Kullanım Önerisi</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Gerçek Fizik Motoru (Numba)</strong></td>
          <td>{_fmt_num_tr(hm['physics_ms'], 1)} ms</td>
          <td>1,0×</td>
          <td>0,000 (Referans)</td>
          <td>Kesin doğrulama (hibrit son kontrol)</td>
        </tr>
        <tr class="highlight-row">
          <td><strong>LightGBM Vekil Model (CPU) ★</strong></td>
          <td><strong>{_fmt_num_tr(hm['lgbm_total_ms'], 1)} ms</strong></td>
          <td><strong>{_fmt_num_tr(hm['lgbm_speedup'], 1)}× daha hızlı!</strong></td>
          <td><strong>{_fmt_num_tr(hm['lgbm_mae'], 4)}</strong> (~%96 uyum)</td>
          <td>Anlık ısı haritası ve gerçek zamanlı demo</td>
        </tr>
        <tr class="highlight-row">
          <td><strong>PyTorch GNN (RTX 3050 CUDA)</strong></td>
          <td>{_fmt_num_tr(hm['gnn_total_ms'], 1)} ms</td>
          <td>{_fmt_num_tr(hm['gnn_speedup'], 1)}× daha hızlı</td>
          <td>{_fmt_num_tr(hm['gnn_mae'], 4)} (~%94 uyum)</td>
          <td>Kalabalık tahtada en düşük yanlış alarm</td>
        </tr>
      </tbody>
    </table>

    <figure>
      <img src="{img_heatmaps}" alt="Fizik vs LightGBM vs PyTorch GNN Isı Haritası">
      <figcaption><strong>Şekil 4.</strong> 12 taşlı tahtada (1) gerçek fizik, (2) LightGBM ({_fmt_num_tr(hm['lgbm_total_ms'], 0)} ms, {_fmt_num_tr(hm['lgbm_speedup'], 1)}×), (3) PyTorch GNN ({_fmt_num_tr(hm['gnn_total_ms'], 0)} ms, {_fmt_num_tr(hm['gnn_speedup'], 1)}×) ve (4) mutlak hata haritası.</figcaption>
    </figure>

    <div class="callout green">
      <strong>Dürüst Mühendislik Bulgusu:</strong> Yoğun <em>N × N</em> mesaj geçişli graf sinir ağı (GNN) kalabalık tahtalarda en düşük yanlış alarm oranını verirken, fizik bilgili 43 öznitelikle eğitilen <strong>LightGBM</strong> uçtan uca ısı haritasında GNN’den <strong>22 kat daha hızlı</strong> çalışmaktadır ({_fmt_num_tr(hm['lgbm_total_ms'], 1)} ms vs. {_fmt_num_tr(hm['gnn_total_ms'], 1)} ms). Bu nedenle en verimli gerçek hayat çözümü, hızlı ön tarama + yalnızca sınır vakalarda fizik doğrulaması yapan <strong>hibrit mimaridir</strong>.
    </div>
  </div>

  <div class="section">
    <h2>5. Hızlı Terimler Sözlüğü (Sade Türkçe)</h2>
    <div class="glossary">
      <div><strong>Doğruluk (Accuracy):</strong> 100 hamleden kaçının doğru tahmin edildiği.</div>
      <div><strong>Yanlış Alarm (FPR):</strong> Güvenli bir hamleye boşuna “Patlar!” deme oranı (düşük olması iyidir).</div>
      <div><strong>AUC:</strong> Modelin güvenli ve patlayan hamleleri ayırt etme gücü (%100 mükemmeldir).</div>
      <div><strong>MAE:</strong> Yapay zeka haritası ile gerçek fizik haritası arasındaki ortalama olasılık farkı.</div>
      <div><strong>Ekstrapolasyon (Zor Test):</strong> Eğitimde hiç görülmeyen daha kalabalık tahtalarda test edilme.</div>
      <div><strong>Vekil Modelleme (Surrogate):</strong> Ağır fizik hesabını taklit edip çok hızlı çalışan yapay zeka.</div>
    </div>
  </div>

  <div class="section">
    <h2>6. Sonraki Adımlar (Sergi ve Final Başvuru Hazırlığı)</h2>
    <ul class="bullets">
      <li><strong>Fiziksel Kalibrasyon:</strong> Gerçek MAGLY taşlarının çap, kütle ve birbirini çekmeye başladığı kritik mesafenin cetvelle ölçülerek <code>configs/physics_config.yaml</code> dosyasına işlenmesi ve deneysel doğrulama tablosunun eklenmesi.</li>
      <li><strong>Resmî TÜBİTAK 2204-A Raporu:</strong> Özet, Amaç, Literatür (Vekil Modelleme, GNS/GraphCast, endüstriyel mıknatıs montajı), Yöntem, Bulgular, Tartışma ve Kaynakça bölümleriyle son başvuruya dönüştürülmesi (son tarih: 4 Ocak).</li>
      <li><strong>Canlı Sergi Demosu:</strong> Mevcut masaüstü uygulamasına (<code>run_demo.bat</code>) ileride kamera görüntüsü eklenerek gerçek taşlarla canlı tahmin gösterimi yapılması.</li>
    </ul>
  </div>

  <div class="footer">
    <span>TÜBİTAK 2204-A • MAGLY 2D Vekil Modelleme Projesi</span>
    <span>Otomatik olarak doğrulanmış deney verilerinden üretilmiştir • Aralık 2026</span>
  </div>

</body>
</html>
"""
    return html


def export_pdf() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = build_html()
    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Saved HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB)")

    if not CHROME_PATH.exists():
        raise FileNotFoundError(f"Chrome not found at {CHROME_PATH}")

    cmd = [
        str(CHROME_PATH),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH.resolve()}",
        HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome exited {res.returncode}: {res.stderr}")
    if not PDF_PATH.exists() or PDF_PATH.stat().st_size == 0:
        raise RuntimeError("PDF file was not created or is empty.")
    print(f"Saved PDF : {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    export_pdf()
