from __future__ import annotations

import base64
import json
from pathlib import Path

from src.eval.export_pdf_report import print_html_to_pdf

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
HTML_PATH = OUT_DIR / "TUBITAK_2204A_Proje_Raporu.html"
PDF_PATH = OUT_DIR / "TUBITAK_2204A_Proje_Raporu.pdf"

PROJECT_TITLE = (
    "Kaotik Çok-Cisimli Manyetik Sistemlerde Vekil Modelleme ve Hibrit Hızlandırma: "
    "MAGLY Test Ortamı"
)

ABSTRACT_TEXT = (
    "Çok-cisimli manyetik etkileşimler, elektrikli araç motorlarında robotik mıknatıs "
    "montajı ve sürü robotik gibi mühendislik problemlerinde yüksek hesaplama maliyeti "
    "yaratmaktadır. Bu çalışmada, farklı boyutlu mıknatıs taşlarından oluşan MAGLY "
    "düzeneği kontrollü bir test ortamı olarak kullanılarak heterojen iki boyutlu "
    "manyetik dipol simülatörü geliştirilmiş; ağır fizik hesaplarını milisaniyeler "
    "içinde kestirebilen vekil makine öğrenmesi modelleri ve sızıntısız hibrit "
    "yönlendirme mimarisi incelenmiştir. Simülatörde çiftler arası dipol kuvveti, "
    "dönme torku ve statik/kinetik sürtünme modellenmiş; on beş fiziksel doğrulama "
    "testi ve iki yüz senaryoluk zaman adımı yakınsama analizi gerçekleştirilmiştir. "
    "Ardından tahta kimliği bazında veri sızıntısı önlenerek 40.000 senaryoluk veri "
    "seti üretilmiş ve eğitimde görülmeyen 14–19 taşlı kalabalık tahtalar ayrı bir "
    "ekstrapolasyon testine ayrılmıştır. İki kural tabanlı temel yöntem, üç karar "
    "ağacı modeli ve bir Graf Sinir Ağı (GNN) karşılaştırılmıştır. Normal testte "
    "LightGBM %96,95 doğruluk ve %99,63 AUC elde etmiş; 12 taşlı yüksek çözünürlüklü "
    "risk haritasında tek koşuda 74,8 kat hızlanma sağlamıştır. Kalabalık tahtalarda "
    "GNN, başlangıç kuvveti kuralına göre yanlış alarm oranını %34,73'ten %8,53'e "
    "düşürmüştür. Gerçek fizik simülasyonu ile çalışan Platt-kalibre LightGBM+Fizik "
    "hibrit sistemi %99,88 (normal) ve %99,92 (kalabalık) doğruluğa ulaşırken "
    "çağrıların ~%80'ini atlamış, ancak sınır vakaların yüksek adım sayısı nedeniyle "
    "uçtan uca hızlanma 1,56–1,69 kat ölçülmüştür. Fizik parametreleri şu an varsayım "
    "düzeyindedir; deneysel ölçüm protokolü ekte sunulmuştur."
)

KEYWORDS = [
    "Vekil Modelleme",
    "Graf Sinir Ağı",
    "Manyetik Dipol",
    "Hibrit Simülasyon",
]


def _img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _pct(val: float, digits: int = 2) -> str:
    return f"%{val:.{digits}f}".replace(".", ",")


def _num(val: float, digits: int = 1) -> str:
    return f"{val:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _check_tubitak_constraints() -> dict:
    title_words = len(PROJECT_TITLE.split())
    abstract_words = len(ABSTRACT_TEXT.split())
    kw_count = len(KEYWORDS)
    assert title_words <= 15, f"Title exceeds 15 words: {title_words}"
    assert 150 <= abstract_words <= 250, f"Abstract must be 150-250 words: {abstract_words}"
    assert kw_count <= 4, f"Keywords exceed 4: {kw_count}"
    return {
        "title_words": title_words,
        "abstract_words": abstract_words,
        "keywords_count": kw_count,
    }


def build_tubitak_html() -> str:
    limits = _check_tubitak_constraints()

    with open(OUT_DIR / "datasets" / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds = json.load(f)
    with open(OUT_DIR / "benchmark" / "benchmark_results.json", "r", encoding="utf-8") as f:
        bm = json.load(f)
    with open(OUT_DIR / "benchmark" / "dt_convergence.json", "r", encoding="utf-8") as f:
        dt_conv = json.load(f)
    with open(OUT_DIR / "benchmark" / "generalization_results.json", "r", encoding="utf-8") as f:
        gen = json.load(f)
    with open(OUT_DIR / "models" / "gnn_results.json", "r", encoding="utf-8") as f:
        gnn_meta = json.load(f)

    img_scenarios = _img_data_uri(OUT_DIR / "verification" / "scenario_examples.png")
    img_dataset = _img_data_uri(OUT_DIR / "datasets" / "dataset_overview.png")
    img_models = _img_data_uri(OUT_DIR / "benchmark" / "model_comparison.png")
    img_gen = _img_data_uri(OUT_DIR / "benchmark" / "generalization_breakdown.png")
    img_heatmaps = _img_data_uri(OUT_DIR / "benchmark" / "ai_vs_physics_heatmap.png")

    m_all = bm["metrics"]
    ops = bm["hybrid_operating_points_val20"]
    cal = bm["calibration"]
    hm = bm["heatmap_benchmark"]
    resim = bm["resim_agreement"]
    seed_id = gen["multi_seed_stability"]["aggregated"]["id"]
    seed_ex = gen["multi_seed_stability"]["aggregated"]["extrap"]
    ood = gen["ood_physics_regimes"]

    # Table 2: dt convergence rows
    dt_rows = []
    for r in dt_conv["results"]:
        tag = " (Varsayılan)" if r["is_default"] else (" (Referans)" if r["is_reference"] else "")
        dt_rows.append(
            f"<tr>"
            f"<td>{r['dt_s']:.6f} s{tag}</td>"
            f"<td>{_pct(r['agree_all_pct'], 1)}</td>"
            f"<td>{_pct(r['agree_id_pct'], 1)}</td>"
            f"<td>{_pct(r['agree_extrap_pct'], 1)}</td>"
            f"<td>{_num(r['mean_disp_diff_cm'] * 10.0, 3)} mm</td>"
            f"<td>{_num(r['p95_disp_diff_cm'] * 10.0, 3)} mm</td>"
            f"<td>{_pct(r['timeout_pct'], 1)}</td>"
            f"<td>{_num(r['mean_wall_ms'], 3)} ms</td>"
            f"</tr>"
        )

    # Table 3: dataset splits
    split_names = [
        ("train", "Eğitim (train)", "4–13 taş"),
        ("val", "Doğrulama (val)", "4–13 taş"),
        ("test_id", "Normal Test (test_id)", "4–13 taş"),
        ("test_extrap", "Ekstrapolasyon Testi (test_extrap)", "14–19 taş"),
    ]
    ds_rows = []
    for k, label, stones in split_names:
        s = ds["splits"][k]
        ds_rows.append(
            f"<tr>"
            f"<td>{label}</td>"
            f"<td>{_num(s['n_boards'], 0)}</td>"
            f"<td>{_num(s['n_samples'], 0)}</td>"
            f"<td>{stones}</td>"
            f"<td>{_pct(s['exploded_pct'], 1)}</td>"
            f"<td>{_pct(s['moved_safely_pct'], 1)}</td>"
            f"<td>{_pct(s['static_pct'], 1)}</td>"
            f"<td>{_pct(s['timed_out_pct'], 2)}</td>"
            f"<td>{_num(s['sim_time_mean_ms'], 3)} ms</td>"
            f"<td>{_pct(s['naive_t0_fpr'], 1)}</td>"
            f"</tr>"
        )

    # Table 4: standalone models
    model_order = [
        ("Baseline-Dist", "Mesafe Eşiği (Kural Tabanlı)"),
        ("Baseline-t0", "Başlangıç Kuvveti t=0 (Kural Tabanlı)"),
        ("RandomForest", "Random Forest"),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
        ("PyTorch GNN", "PyTorch GNN (SO(2), ham)"),
    ]
    model_rows = []
    for k, disp in model_order:
        mi = m_all[k]["test_id"]
        me = m_all[k]["test_extrap"]
        mh = m_all[k]["hard_moved"]
        bold_open, bold_close = ("<strong>", "</strong>") if k in ("LightGBM", "PyTorch GNN") else ("", "")
        model_rows.append(
            f"<tr>"
            f"<td>{bold_open}{disp}{bold_close}</td>"
            f"<td>{_pct(mi['acc'])}</td>"
            f"<td>{_pct(mi['f1'])}</td>"
            f"<td>{_pct(mi['auc'])}</td>"
            f"<td>{_pct(mi['fpr'])}</td>"
            f"<td>{_pct(me['acc'])}</td>"
            f"<td>{_pct(me['f1'])}</td>"
            f"<td>{_pct(me['auc'])}</td>"
            f"<td>{bold_open}{_pct(me['fpr'])}{bold_close}</td>"
            f"<td>{_pct(mh['acc'])}</td>"
            f"</tr>"
        )

    # Table 5: Real hybrid operating points
    hyb_order = [
        ("lgbm_thresh_test_id", "LightGBM+Fizik (Ham Eşik)", "test_id"),
        ("lgbm_thresh_test_extrap", "LightGBM+Fizik (Ham Eşik)", "test_extrap"),
        ("lgbm_calibrated_test_id", "LightGBM+Fizik (Platt Kalibre)", "test_id"),
        ("lgbm_calibrated_test_extrap", "LightGBM+Fizik (Platt Kalibre)", "test_extrap"),
        ("gnn_thresh_test_id", "GNN+Fizik (Ham Eşik)", "test_id"),
        ("gnn_thresh_test_extrap", "GNN+Fizik (Ham Eşik)", "test_extrap"),
        ("gnn_calibrated_test_id", "GNN+Fizik (Platt Kalibre)", "test_id"),
        ("gnn_calibrated_test_extrap", "GNN+Fizik (Platt Kalibre)", "test_extrap"),
    ]
    hyb_rows = []
    for k, disp, sp_lbl in hyb_order:
        op = ops[k]
        tm = op["timings_ms"]
        mt = op["metrics"]
        sp = op["end_to_end_speedup"]
        ai_ms = tm["feature_time_ms"]["mean"] + tm["model_time_ms"]["mean"] + tm["uncertainty_time_ms"]["mean"] + tm["routing_time_ms"]["mean"]
        hyb_rows.append(
            f"<tr>"
            f"<td>{disp}</td>"
            f"<td>{sp_lbl}</td>"
            f"<td>{_pct(mt['acc'], 2)}</td>"
            f"<td>{_pct(mt['fpr'], 2)}</td>"
            f"<td>{_pct(op['physics_saved_pct'], 1)}</td>"
            f"<td>{_num(ai_ms, 1)} ms</td>"
            f"<td>{_num(tm['physics_time_ms']['mean'], 0)} ms</td>"
            f"<td>{_num(tm['total_time_ms']['mean'], 0)} ms</td>"
            f"<td>{_num(sp['mean'], 2)}±{_num(sp['std'], 2)}×</td>"
            f"</tr>"
        )

    # Table 6: Per-stone-count extrapolation (14..19)
    extrap_rows = []
    for r in gen["per_stone_count"]:
        if r["n_stones"] < 14:
            continue
        extrap_rows.append(
            f"<tr>"
            f"<td>{r['n_stones']} taş</td>"
            f"<td>{r['n_samples']}</td>"
            f"<td>{_pct(r['exploded_pct'], 1)}</td>"
            f"<td>{_pct(r['Baseline-t0']['acc'], 1)} ({_pct(r['Baseline-t0']['fpr'], 1)})</td>"
            f"<td>{_pct(r['LightGBM']['acc'], 1)} ({_pct(r['LightGBM']['fpr'], 1)})</td>"
            f"<td>{_pct(r['PyTorch GNN']['acc'], 1)} ({_pct(r['PyTorch GNN']['fpr'], 1)})</td>"
            f"</tr>"
        )

    # Table 7: OOD physical stress tests
    ood_labels = [
        ("ood_stronger_magnets", "Güçlü Mıknatıs (d_crit = 5,0 cm)"),
        ("ood_low_friction", "Düşük Sürtünme (μ_s = 0,22; μ_k = 0,14)"),
        ("ood_extreme_sizes", "Geniş Boyut Aralığı (r ∈ [0,60; 1,50] cm)"),
    ]
    ood_rows = []
    for rk, rlabel in ood_labels:
        rr = ood[rk]
        c = rr["calibrated_cfg"]
        ms = rr["nominal_miscalibrated_cfg"]
        ood_rows.append(
            f"<tr>"
            f"<td>{rlabel}</td>"
            f"<td>{rr['n_samples']}</td>"
            f"<td>{_pct(c['Baseline-t0']['acc'], 1)} ({_pct(c['Baseline-t0']['fpr'], 1)})</td>"
            f"<td>{_pct(c['LightGBM']['acc'], 1)} ({_pct(c['LightGBM']['fpr'], 1)})</td>"
            f"<td>{_pct(c['PyTorch GNN']['acc'], 1)} ({_pct(c['PyTorch GNN']['fpr'], 1)})</td>"
            f"<td>{_pct(ms['LightGBM']['acc'], 1)} / {_pct(ms['PyTorch GNN']['acc'], 1)}</td>"
            f"</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>{PROJECT_TITLE}</title>
<style>
  @page {{
    size: A4;
    margin: 25mm 25mm 25mm 25mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 11pt;
      color: #000000;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 12pt;
    line-height: 1.15;
    color: #000000;
    text-align: justify;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }}
  .meta-block {{
    margin: 0 0 14pt 0;
    text-align: left;
    line-height: 1.35;
    color: #000000;
  }}
  .meta-block p {{
    margin: 0 0 4pt 0;
    text-align: left;
  }}
  .ai-block {{
    margin: 12pt 0 14pt 0;
    text-align: justify;
    color: #000000;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .ai-block p {{
    margin: 0 0 5pt 0;
  }}
  h1.sec {{
    font-size: 12pt;
    font-weight: bold;
    color: #000000;
    margin: 13pt 0 5pt 0;
    text-align: left;
    page-break-after: avoid;
    break-after: avoid;
  }}
  h2.sub {{
    font-size: 12pt;
    font-weight: bold;
    color: #000000;
    margin: 9pt 0 4pt 0;
    text-align: left;
    page-break-after: avoid;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
    color: #000000;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 18pt;
    color: #000000;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}
  .abstract-block {{
    margin-top: 12pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .keywords {{
    margin-top: 6pt;
    text-align: left;
    color: #000000;
  }}
  .eq {{
    text-align: center;
    font-style: italic;
    margin: 5pt 0 6pt 0;
    padding: 3pt 0;
    color: #000000;
    background: #f9fafb;
    border: 0.6pt solid #9ca3af;
  }}
  .tbl-wrap {{
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .tbl-title {{
    font-size: 10.5pt;
    font-weight: bold;
    color: #000000;
    margin-bottom: 3pt;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    line-height: 1.15;
    text-align: center;
    color: #000000;
  }}
  table.wide {{ font-size: 7.9pt; }}
  th {{
    background: #e5e7eb;
    color: #000000;
    font-weight: bold;
    padding: 3.5pt 3pt;
    border: 0.7pt solid #000000;
  }}
  th:first-child {{ text-align: left; padding-left: 5pt; }}
  td {{
    padding: 3pt 3pt;
    border: 0.6pt solid #4b5563;
    color: #000000;
  }}
  td:first-child {{ text-align: left; padding-left: 5pt; }}
  tr:nth-child(even) td {{ background: #f9fafb; }}
  /* Official Gantt Schedule Matrix */
  table.gantt {{
    table-layout: fixed;
    width: 100%;
    border-collapse: collapse;
    font-size: 9pt;
    line-height: 1.15;
    color: #000000;
  }}
  table.gantt th {{
    background: #e5e7eb;
    color: #000000;
    border: 0.7pt solid #000000;
    padding: 3pt 2pt;
    text-align: center;
    vertical-align: middle;
  }}
  table.gantt th.task-col {{
    width: 46%;
    text-align: left;
    padding-left: 6pt;
  }}
  table.gantt th.m-col {{
    width: 5.4%;
    height: 62pt;
    vertical-align: bottom;
    padding: 4pt 1pt;
  }}
  .vmonth {{
    writing-mode: vertical-rl;
    transform: rotate(180deg);
    display: inline-block;
    white-space: nowrap;
    font-size: 8.2pt;
    font-weight: bold;
    letter-spacing: 0.2pt;
    line-height: 1;
    color: #000000;
  }}
  table.gantt td {{
    border: 0.6pt solid #000000;
    padding: 5pt 3pt;
    height: 22pt;
    background: #ffffff;
    color: #000000;
    text-align: center;
  }}
  table.gantt td:first-child {{
    text-align: left;
    padding-left: 6pt;
    font-size: 9.2pt;
    background: #ffffff;
  }}
  table.gantt td.gantt-on {{
    background: #6b7280 !important;
    color: #ffffff;
    font-weight: bold;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  figure {{
    margin: 8pt 0 10pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
    border: 0.6pt solid #4b5563;
    padding: 5pt;
    background: #ffffff;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figure img.tall {{ max-height: 98mm; width: auto; }}
  figcaption {{
    font-size: 9.5pt;
    line-height: 1.15;
    color: #000000;
    margin-top: 4pt;
    text-align: justify;
  }}
  .page-break {{
    page-break-before: always;
    break-before: page;
  }}
  .ref-list p {{
    padding-left: 20pt;
    text-indent: -20pt;
    margin-bottom: 5pt;
    font-size: 12pt;
    line-height: 1.15;
    color: #000000;
  }}
  .small-tbl td, .small-tbl th {{
    padding: 2.8pt 4pt;
    font-size: 8.8pt;
  }}
  code {{
    font-family: "Times New Roman", Times, serif;
    font-size: inherit;
    color: #000000;
  }}
</style>
</head>
<body>

  <!-- BAŞLIK & ÖZET SAYFASI -->
  <div class="meta-block">
    <p><strong>Proje Ana Alanı:</strong> Yazılım</p>
    <p><strong>Proje Tematik Alanı:</strong> Yapay Zeka</p>
    <p><strong>Proje Adı (Başlığı):</strong> {PROJECT_TITLE}</p>
  </div>

  <div class="ai-block">
    <h1 class="sec">Yapay Zeka Araçları Kullanım Beyanı:</h1>
    <p><strong>Kullanılan araçlar:</strong> Google Antigravity (Gemini), Aralık 2026.</p>
    <p><strong>Kullanım amacı:</strong> Python fizik simülatörü ve makine öğrenmesi kodlarının yazımında yardımcı destek, hata ayıklama, otomatik test iskelesi oluşturma, literatür taraması desteği ve akademik Türkçe dil/biçim düzenlemesi.</p>
    <p><strong>Kullanım kapsamı:</strong> Yöntem ve yazılım geliştirme aşamalarında yardımcı araç olarak; doğrulama testlerinin yapılandırılmasında ve proje raporunun dil ile biçim kontrolünde sınırlı destek alınmıştır.</p>
    <p><strong>İnsan müdahalesi:</strong> Proje fikri, fiziksel modelleme kararları, deney tasarımı ve tüm nihai kararlar araştırmacı kontrolünde yürütülmüştür. Yardımcı araç desteğiyle oluşturulan tüm kodlar insan kontrolünde satır satır incelenmiş, yerel bilgisayarda çalıştırılmış ve 34 otomatik testle doğrulanmıştır. Harici kod denetiminde tespit edilen hibrit etiket sızıntısı ve yansıma değişmezliği hataları bizzat giderilmiş; tüm deneysel bulgular yerel koşulardan alınmış ve kaynakçadaki tüm eserler bağımsız olarak doğrulanmıştır.</p>
  </div>

  <div class="abstract-block">
    <h1 class="sec">Özet</h1>
    <p>{ABSTRACT_TEXT}</p>
    <p class="keywords"><strong>Anahtar Kelimeler:</strong> {', '.join(KEYWORDS)}.</p>
  </div>

  <div class="page-break"></div>

  <!-- AMAÇ & GİRİŞ -->
  <h1 class="sec">Amaç</h1>
  <p>Bu araştırmanın temel amacı, doğrusal olmayan kuvvetler, dönme torku ve sürtünmenin birlikte belirlediği kaotik çok-cisimli manyetik sistemlerde, maliyetli zaman adımlı fizik simülasyonlarının hızını ve kararlılığını koruyabilen <strong>vekil (surrogate) makine öğrenmesi modellerini</strong> ve <strong>sızıntısız hibrit (yapay zeka + fizik) yönlendirme mimarisini</strong> geliştirmek ve nesnel ölçütlerle karşılaştırmaktır.</p>
  <p>Endüstriyel ortamda elektrikli araç motorlarına veya rüzgâr türbinlerine kalıcı neodyum mıknatısların robot kollarla yerleştirilmesi, sürü robotların çarpışmasız rota planlaması ve büyük tasarım uzaylarının taranması gibi problemlerde her aday yerleşimin tam fizik çözücüyle değerlendirilmesi yüksek işlem maliyeti doğurmaktadır. Bu çalışmada farklı boyutlu taşlardan oluşan <strong>MAGLY</strong> düzeneği, hem kolay anlaşılır hem de kontrol edilebilir bir bilimsel test ortamı olarak seçilmiştir. Araştırma kapsamında şu dört test edilebilir hipotez kurulmuştur:</p>
  <ul>
    <li><strong>H1 (Doğruluk):</strong> Fizik bilgili özniteliklerle eğitilen vekil modeller (Random Forest, XGBoost, LightGBM ve GNN), yalnızca mesafeye veya başlangıç kuvvetine (<em>t</em> = 0) bakan basit kurallara kıyasla hem doğruluğu artıracak hem de yanlış alarm oranını (FPR) belirgin biçimde düşürecektir.</li>
    <li><strong>H2 (Boyut Genellemesi):</strong> Düğüm permütasyonuna ve dönmeye değişmez Graf Sinir Ağı (GNN), eğitimde hiç görmediği daha kalabalık tahtalarda (14–19 taş) kural tabanlı yöntemlere göre daha düşük yanlış alarm oranı sergileyecektir.</li>
    <li><strong>H3 (Hızlanma):</strong> Eğitilmiş bir vekil model, yüksek çözünürlüklü bir risk ısı haritasını tam fizik simülatöründen anlamlı ölçüde daha kısa sürede ve düşük ortalama mutlak hatayla (MAE) üretebilecektir.</li>
    <li><strong>H4 (Hibrit Sistem ve Amdahl Etkisi):</strong> Yalnızca karar sınırına yakın belirsiz örneklerin gerçek fizik motoruna devredilmesi doğruluğu %99'un üzerine çıkaracaktır; ancak sınır vakaların uzun simülasyon süresi nedeniyle uçtan uca hızlanma oranı, atlanan çağrı oranından belirgin şekilde düşük kalacaktır.</li>
  </ul>

  <h1 class="sec">Giriş</h1>
  <p>Kalıcı mıknatıslar arasındaki etkileşimler klasik elektromanyetizmada dipol-dipol potansiyeliyle tanımlanır; çekme ve itme kuvvetleri mesafenin dördüncü kuvvetiyle (∝ 1/<em>r</em>⁴), hizalama torku ise üçüncü kuvvetiyle (∝ 1/<em>r</em>³) ters orantılıdır (Griffiths, 2017). Çok sayıda dipolün birbirleriyle aynı anda etkileştiği kümelerde geometrik kısıtlar ve rekabet eden yönelimler karmaşık denge yapıları doğurur (Schönke vd., 2015). Buna kuru sürtünme ve yapışma-kayma (<em>stick-slip</em>) geçişleri eklendiğinde sistem doğrusal olmayan, süreksiz bir dinamiğe dönüşür; dolayısıyla bir yerleşimin güvenli mi yoksa zincirleme yapışmayla mı sonuçlanacağını başlangıç anındaki (<em>t</em> = 0) kuvvete bakarak kesin olarak söylemek mümkün değildir (Magiera vd., 2012).</p>
  <p>Mühendislikte hesaplama açısından pahalı simülatörlerin yerine, bu simülatörlerden üretilen verilerle eğitilmiş hızlı tahmin modellerinin kullanılmasına <strong>vekil modelleme (surrogate modeling)</strong> adı verilir (Forrester vd., 2008). Son yıllarda özellikle parçacık ve çok-cisimli fizik problemlerinde Graf Sinir Ağları (GNN) bu alanda güçlü sonuçlar üretmiştir. Sanchez-Gonzalez vd. (2020), GNS (<em>Graph Network-based Simulators</em>) yaklaşımıyla akışkan ve katı parçacık sistemlerini mesaj geçişli ağlarla modelleyip eğitimden daha büyük sistemlere genelleme yapılabildiğini göstermiştir. Benzer biçimde Lam vd. (2023), GraphCast modeliyle küresel orta vadeli hava tahmininde çok ölçekli graf ağlarını başarıyla kullanmıştır.</p>
  <p>Bununla birlikte küçük ve orta ölçekli yapılandırılmış mühendislik verilerinde gradyan artırımlı karar ağaçları — XGBoost (Chen &amp; Guestrin, 2016) ve LightGBM (Ke vd., 2017) — ile Random Forest (Breiman, 2001) hâlen çok düşük çıkarım gecikmesi ve yüksek doğruluk sunabilmektedir. Hibrit sistemlerde olasılık tahminlerinin gerçek güven düzeyini yansıtması ise Platt (1999) tarafından önerilen lojistik kalibrasyon gibi yöntemlerle sağlanır.</p>
  <p><strong>Çalışmanın Özgün Katkısı:</strong> Bu projede literatürde daha önce yapılmamış bir algoritma iddiasında bulunulmamaktadır. Çalışmanın özgün değeri; (i) farklı taş boyutlarını hacimsel ölçeklemeyle modelleyen doğrulanmış bir 2D MAGLY fizik motorunun sıfırdan kurulması, (ii) karar ağaçları ile <em>SO(2)</em>-değişmez GNN'in hem normal hem görülmemiş kalabalık tahtalarda ve OOD fizik koşullarında adil biçimde kıyaslanması ve (iii) etiket sızıntısı içermeyen gerçek hibrit fallback ölçümleriyle doğruluk, yanlış alarm ve Amdahl hızlanma sınırlarının şeffafça ortaya konmasıdır.</p>

  <!-- YÖNTEM -->
  <h1 class="sec">Yöntem</h1>
  <h2 class="sub">Heterojen 2D Manyetik Dipol Fizik Motoru</h2>
  <p>Her mıknatıs taşı <em>i</em>, düzlemsel konumu <strong>p</strong><sub><em>i</em></sub> = (<em>x<sub>i</sub></em>, <em>y<sub>i</sub></em>), kutup yönelim açısı <em>θ<sub>i</sub></em> ve kendi yarıçapı <em>r<sub>i</sub></em> ile temsil edilmiştir. Referans yarıçap <em>r</em><sub>0</sub> = 1,0 cm olmak üzere <em>λ<sub>i</sub></em> = <em>r<sub>i</sub></em> / <em>r</em><sub>0</sub> hacimsel ölçekleme faktörüyle taş kütlesi <em>m<sub>i</sub></em> = <em>m</em><sub>0</sub><em>λ<sub>i</sub></em>³, atalet momenti <em>I<sub>i</sub></em> = ½<em>m<sub>i</sub>r<sub>i</sub></em>² ve göreli dipol momenti <em>q<sub>i</sub></em> = <em>λ<sub>i</sub></em>³ olarak tanımlanmıştır. İki taş arasındaki vektör <strong>r</strong> = <strong>p</strong><sub><em>j</em></sub> − <strong>p</strong><sub><em>i</em></sub>, uzaklık <em>r</em> = ‖<strong>r</strong>‖ ve birim yönelimler <strong>û</strong><sub><em>i</em></sub> = (cos<em>θ<sub>i</sub></em>, sin<em>θ<sub>i</sub></em>) olmak üzere çiftler arası potansiyel enerji, kuvvet ve tork denklemleri şunlardır:</p>
  <div class="eq">U<sub>ij</sub> = (K<sub>ij</sub> / r³) · [d<sub>ij</sub> − 3 d<sub>i</sub> d<sub>j</sub>], &nbsp;&nbsp; K<sub>ij</sub> = K<sub>m</sub> · q<sub>i</sub> · q<sub>j</sub></div>
  <div class="eq"><strong>F</strong><sub>i→j</sub> = (3 K<sub>ij</sub> / r⁴) · [d<sub>i</sub><strong>û</strong><sub>j</sub> + d<sub>j</sub><strong>û</strong><sub>i</sub> + (d<sub>ij</sub> − 5 d<sub>i</sub> d<sub>j</sub>)<strong>r̂</strong>], &nbsp;&nbsp; <strong>F</strong><sub>j→i</sub> = −<strong>F</strong><sub>i→j</sub></div>
  <div class="eq">τ<sub>i→j</sub> = (K<sub>ij</sub> / r³) · [3 d<sub>i</sub>(<strong>û</strong><sub>j</sub> × <strong>r̂</strong>)<sub>z</sub> − (<strong>û</strong><sub>j</sub> × <strong>û</strong><sub>i</sub>)<sub>z</sub>]</div>
  <p>Burada <em>d<sub>i</sub></em> = <strong>û</strong><sub><em>i</em></sub>·<strong>r̂</strong>, <em>d<sub>j</sub></em> = <strong>û</strong><sub><em>j</em></sub>·<strong>r̂</strong> ve <em>d<sub>ij</sub></em> = <strong>û</strong><sub><em>i</em></sub>·<strong>û</strong><sub><em>j</em></sub> ifadeleridir. Kritik yapışma mesafesi <em>d</em><sub>crit</sub> için manyetik sabit <em>K<sub>m</sub></em> = (<em>F<sub>s,0</sub> d</em><sub>crit</sub>⁴)/6 olarak kalibre edilmiştir. Masa sürtünmesi titreşimsiz <em>stick-slip</em> Coulomb modeliyle (statik eşik <em>F<sub>s,i</sub></em> = <em>μ<sub>s</sub>m<sub>i</sub>g</em>, kinetik <em>F<sub>k,i</sub></em> = <em>μ<sub>k</sub>m<sub>i</sub>g</em> ve dönme sürtünmesi kolu <em>r</em><sub>eff,<em>i</em></sub> = <em>s</em><sub>rot</sub><em>r<sub>i</sub></em>) yarı-örtük Euler integratörü kullanılarak Numba (<code>@njit</code>) ile derlenmiştir. Herhangi iki taşın yüzey açıklığı sıfıra indiğinde sistem <strong>patladı (<code>exploded = 1</code>)</strong>, tüm hızlar ardışık 5 adımda sıfırlandığında <strong>güvenli denge (<code>exploded = 0</code>)</strong> kararı verilir.</p>

  <h2 class="sub">Fiziksel Parametreler ve Kalibrasyon Şeffaflığı</h2>
  <p>Tablo 1'de simülatörde kullanılan tüm parametrelerin niteliği açıkça ayrılmıştır. Ölçüm bekleyen değerler hiçbir bölümde deneysel ölçüm gibi sunulmamıştır; ölçüm rehberi <code>configs/calibration_protocol.md</code> dosyasında ve Ek 1'de yer almaktadır.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 1. Simülatör Fiziksel ve Sayısal Parametrelerinin Kaynak Durumu</div>
    <table class="small-tbl">
      <thead>
        <tr><th>Parametre</th><th>Değer</th><th>Kategori / Durum</th><th>Açıklama</th></tr>
      </thead>
      <tbody>
        <tr><td>Yerçekimi ivmesi (<em>g</em>)</td><td>9,81 m/s²</td><td>Fiziksel Sabit</td><td>Standart yeryüzü ivmesi</td></tr>
        <tr><td>Referans yarıçap (<em>r</em><sub>0</sub>) ve aralık</td><td>1,0 [0,75–1,25] cm</td><td>Varsayım (Ölçüm Bekliyor)</td><td>MAGLY taş fotoğrafından kestirim</td></tr>
        <tr><td>Referans kütle (<em>m</em><sub>0</sub>)</td><td>12 g</td><td>Varsayım (Ölçüm Bekliyor)</td><td>Hacimsel ölçekleme (<em>m<sub>i</sub></em> ∝ <em>r<sub>i</sub></em>³)</td></tr>
        <tr><td>Çember yarıçapı (<em>R</em><sub>arena</sub>)</td><td>15,0 cm</td><td>Varsayım (Ölçüm Bekliyor)</td><td>30 cm çaplı dairesel ip sınırı</td></tr>
        <tr><td>Sürtünme katsayıları (<em>μ<sub>s</sub></em>, <em>μ<sub>k</sub></em>)</td><td>0,30 / 0,20</td><td>Varsayım (Ölçüm Bekliyor)</td><td>Tipik masa yüzeyi kestirimi</td></tr>
        <tr><td>Dönme sürtünme ölçeği (<em>s</em><sub>rot</sub>)</td><td>1,20</td><td>Varsayım (Ölçüm Bekliyor)</td><td>Yassı çakıl taşı temas geometrisi</td></tr>
        <tr><td>Kritik yapışma mesafesi (<em>d</em><sub>crit</sub>)</td><td>4,2 cm</td><td>Varsayım (Ölçüm Bekliyor)</td><td>Uç uca referans iki taş eşiği</td></tr>
        <tr><td>Zaman adımı (<em>dt</em>) / Maks. süre</td><td>0,0005 s / 2,5 s</td><td>Sayısal Parametre</td><td>Tablo 3'te yakınsama doğrulandı</td></tr>
        <tr><td>Çarpışma faktörü / Durma adımı</td><td>1,02 / 5 adım</td><td>Sayısal Parametre</td><td>Yüzey açıklığı ve denge eşiği</td></tr>
      </tbody>
    </table>
  </div>

  <h2 class="sub">Sızıntısız Veri Seti Tasarımı</h2>
  <p>Aynı tahtaya ait farklı aday yerleşimlerin hem eğitim hem test bölümüne düşerek yapay yüksek skor üretmesini önlemek amacıyla veri seti <strong>tahta kimliği (<code>board_id</code>) bazında</strong> kesin olarak ayrılmıştır. Her dengeli tahta, taşlar tek tek eklenip simüle edilerek patlamayan kararlı hâllere ulaştırılmış ve ardından 3 düzgün dağılımlı + 5 yakın-alan (<code>[1,08(r_i+r_c), 1,65 d_crit]</code>) olmak üzere 8 aday yerleşim değerlendirilmiştir. Eğitim (<em>train</em>), doğrulama (<em>val</em>) ve normal test (<em>test_id</em>) 4–13 taşlı tahtalardan; ekstrapolasyon testi (<em>test_extrap</em>) ise eğitimde hiç görülmemiş 14–19 taşlı kalabalık tahtalardan üretilmiştir. Kayıt edilen <code>float32</code> diziler yeniden simüle edilerek etiketlerle uyum ayrıca denetlenmiştir.</p>

  <h2 class="sub">Vekil Modelleme Mimarileri</h2>
  <ul>
    <li><strong>Kural Tabanlı Temel Yöntemler:</strong> (1) <em>Mesafe Eşiği</em> (<code>val</code>'de ayarlanmış en yakın taş mesafesi), (2) <em>Başlangıç Kuvveti (t=0)</em> (<code>max(F/F_s, τ/τ_s) &gt; 1</code>).</li>
    <li><strong>Fizik Bilgili Tablosal Modeller (Random Forest, XGBoost, LightGBM):</strong> Tamamen <em>t</em> = 0 anında hesaplanan, tahta sırasına ve <em>O(2)</em> dönme/yansımaya değişmez <strong>43 öznitelik</strong> (en yakın 3 komşu mesafesi, açıklık, itme/çekme kuvvet toplamları, net kuvvet yönü önündeki 45° koni engel mesafesi, toplam potansiyel enerji ve en yüksek gerilimli taşın yerel durumu). Hiperparametre/eşik seçimi yalnızca <code>val</code> üzerinde yapılmıştır.</li>
    <li><strong>Graf Sinir Ağı (PyTorch <code>MaglyGNN</code>):</strong> Her taşı 9 boyutlu düğüm, her yönlü taş çiftini 17 boyutlu kenar vektörüyle (<code>log_signed</code> ölçekli kuvvet ve tork bileşenleri) temsil eden, 3 katmanlı, gizli boyutu 96, toplam <strong>387.137 parametreli</strong> yoğun maskeli mesaj geçişli ağ (RTX 3050 Laptop GPU, CUDA 12.4, AdamW, kosinüs öğrenme hızı, 35 epoch; en iyi kontrol noktası 6. epoch <code>val</code> AUC ile seçildi). İşaretli çapraz çarpımlar nedeniyle ham model <strong>SO(2)</strong>-değişmezdir; çıkarım aşamasında isteğe bağlı <code>symmetrize_reflection=True</code> seçeneği orijinal ve yansıtılmış logitleri ortalayarak tam <strong>O(2)</strong> değişmezlik sağlar.</li>
  </ul>

  <h2 class="sub">Olasılık Kalibrasyonu ve Sızıntısız Gerçek Hibrit Yönlendirme</h2>
  <p>Eski tasarım hatalarını gidermek üzere geliştirilen <code>src/eval/hybrid.py</code> modülü, tahmin üretim fonksiyonunun imzasında <strong>hiçbir test etiketi parametresi kabul etmez</strong>. Model olasılıkları önce yalnızca <code>val</code> verisi üzerinde Platt (1999) lojistik kalibrasyonuyla düzeltilir ve optimal F1 karar eşiği <em>t</em>* yine yalnızca <code>val</code> üzerinde bulunur. Belirsizlik kontrolü sabit 0,50 yerine doğrudan aktif karar eşiğine göre (<code>|p − t*| &lt; δ</code>) yapılır; <code>val</code>'de yaklaşık %20 fallback oranına karşılık gelen <em>δ</em> seçildikten sonra belirsiz kalan her örnek gerçekten <code>simulate_system()</code> fonksiyonuna gönderilir. Özellik çıkarma, model tahmini, belirsizlik hesabı, yönlendirme ve fizik simülasyonu süreleri ısınma sonrası <strong>5 tekrar</strong> boyunca ayrı ayrı ölçülerek ortalama ± standart sapma raporlanmıştır.</p>

  <h2 class="sub">Yazılım Doğrulama ve Tekrarlanabilirlik</h2>
  <p>Proje deposu 5 test modülünde toplam <strong>34 otomatik <code>pytest</code> testi</strong> içermektedir (fizik motoru, veri sızıntısı, gerçek hibrit yönlendirme, değişmezlik, öznitelik/graf çıkarımı, model yükleme, JSON bütünlüğü ve taşınabilir PDF üretimi; bkz. Ek 2.). Bağımlılıklar PyTorch gerektirmeyen çekirdek (<code>requirements-core.txt</code>) ve tam/CUDA ortamı (<code>requirements.txt</code>) olarak ayrılmıştır.</p>

  <!-- PROJE İŞ-ZAMAN ÇİZELGESİ -->
  <h1 class="sec">Proje İş-Zaman Çizelgesi</h1>
  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 2. Proje İş-Zaman Çizelgesi</div>
    <table class="gantt">
      <thead>
        <tr>
          <th class="task-col" rowspan="2">İşin Adı</th>
          <th colspan="10">AYLAR</th>
        </tr>
        <tr>
          <th class="m-col"><div class="vmonth">NİSAN</div></th>
          <th class="m-col"><div class="vmonth">MAYIS</div></th>
          <th class="m-col"><div class="vmonth">HAZİRAN</div></th>
          <th class="m-col"><div class="vmonth">TEMMUZ</div></th>
          <th class="m-col"><div class="vmonth">AĞUSTOS</div></th>
          <th class="m-col"><div class="vmonth">EYLÜL</div></th>
          <th class="m-col"><div class="vmonth">EKİM</div></th>
          <th class="m-col"><div class="vmonth">KASIM</div></th>
          <th class="m-col"><div class="vmonth">ARALIK</div></th>
          <th class="m-col"><div class="vmonth">OCAK</div></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Literatür Taraması ve Problem Tanımı</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td class="gantt-on">X</td><td class="gantt-on">X</td><td></td><td></td>
        </tr>
        <tr>
          <td>2D Dipol Fizik Motoru Tasarımı ve Doğrulama</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td></td><td class="gantt-on">X</td><td class="gantt-on">X</td><td></td>
        </tr>
        <tr>
          <td>Sentetik Veri Seti Üretimi ve Kalite Kontrolü</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td></td><td></td><td class="gantt-on">X</td><td></td>
        </tr>
        <tr>
          <td>Vekil Modellerin (ML / GNN) Eğitimi ve Hibrit Analiz</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td></td><td></td><td class="gantt-on">X</td><td></td>
        </tr>
        <tr>
          <td>Kod Denetimi, Otomatik Testler ve Hata Giderme</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td></td><td></td><td class="gantt-on">X</td><td></td>
        </tr>
        <tr>
          <td>Proje Raporu Yazımı ve Son Başvuru Kontrolleri</td>
          <td></td><td></td><td></td><td></td><td></td><td></td>
          <td></td><td></td><td class="gantt-on">X</td><td class="gantt-on">X</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="page-break"></div>

  <!-- BULGULAR -->
  <h1 class="sec">Bulgular</h1>

  <h2 class="sub">Fizik Motoru Doğrulaması ve Zaman Adımı (dt) Yakınsaması</h2>
  <p>Analitik kuvvet ve tork formülleri, potansiyel enerjinin sonlu fark türevleriyle 10⁻⁵ bağıl hata altında eşleşmiş; Newton’un 3. yasası (∑<strong>F</strong><sub><em>i</em></sub> = 0), permütasyon değişmezliği, dönme/yansıma eşdeğerliği, <em>stick-slip</em> eşik geçişi, zincirleme reaksiyon ve zaman aşımı etiketlemesi tüm otomatik testlerden geçmiştir (Şekil 1). Rastgele seçilen 200 test senaryosunda (100 <code>test_id</code> + 100 <code>test_extrap</code>) dört farklı zaman adımının en ince referansla (<code>0,000125 s</code>) karşılaştırması Tablo 3'te verilmiştir.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 3. Zaman Adımı (<em>dt</em>) Duyarlılık ve Yakınsama Analizi (200 Senaryo, Referans: 0,000125 s)</div>
    <table>
      <thead>
        <tr><th>Zaman Adımı</th><th>Genel Uyum</th><th>ID Uyum</th><th>Extrap Uyum</th><th>Ort. Δx</th><th>p95 Δx</th><th>Zaman Aşımı</th><th>Ort. Süre</th></tr>
      </thead>
      <tbody>{''.join(dt_rows)}</tbody>
    </table>
  </div>
  <p>Tüm zaman adımlarında patlama/güvenli kararı <strong>%100,0 oranında uyumludur</strong> ve zaman aşımı %0,0'dır. Zaman adımı yarıya indirildiğinde ortalama yer değiştirme hatası yaklaşık yarılanarak birinci dereceden yakınsama davranışı göstermiştir (<code>0,172 → 0,071 → 0,033 mm</code>). Varsayılan <code>dt = 0,0005 s</code> değeri, yalnızca <strong>0,071 mm</strong> ortalama hata ile doğruluk ve hız arasında dengeli bir seçimdir.</p>

  <figure>
    <img class="tall" src="{img_scenarios}" alt="Dört Kanonik MAGLY Doğrulama Senaryosu">
    <figcaption><strong>Şekil 1.</strong> Heterojen 2D dipol fizik motorunun dört temel senaryosu: (1) büyük ve küçük taş arasında asimetrik çekim, (2) kafa kafaya itme ve güvenli kayma, (3) T-diziliminde torkla dönme ardından yapışma, (4) farklı boyutlu üç taşta zincirleme reaksiyon (#2 → #1 → #0). Kırmızı yarım daire N, mavi yarım daire S kutbunu göstermektedir.</figcaption>
  </figure>

  <h2 class="sub">Veri Seti Özellikleri ve Hesaplama Ölçeklenmesi</h2>
  <p>Toplam 5.000 bağımsız tahtadan 40.000 senaryo <strong>{_num(ds['wall_time_s'], 2)} saniyede</strong> üretilmiştir (Tablo 4). Normal bölümlerde patlama oranı %53,5–54,5 ile dengeli iken kalabalık ekstrapolasyon testinde sıkışma nedeniyle %83,3'e çıkmıştır. Tüm bölümlerde zaman aşımı oranı %0,15 veya altındadır. Kaydedilmiş <code>float32</code> veriler yeniden simüle edildiğinde etiket uyumu <code>test_id</code>'de <strong>{_pct(resim['test_id_match_pct'], 3)} ({resim['test_id_mismatches']} fark)</strong> ve <code>test_extrap</code>'ta <strong>{_pct(resim['test_extrap_match_pct'], 3)} ({resim['test_extrap_mismatches']} fark)</strong> olmuştur.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 4. Tahta Bazında Sızıntısız Veri Seti Bölümleri ve Başlangıç Kuvveti (t=0) Yanlış Alarmı</div>
    <table class="wide">
      <thead>
        <tr><th>Bölüm</th><th>Tahta</th><th>Örnek</th><th>Taş Sayısı</th><th>Patladı</th><th>Güvenli (Kaydı)</th><th>Statik</th><th>TO%</th><th>Ort. Süre</th><th>t=0 FPR</th></tr>
      </thead>
      <tbody>{''.join(ds_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_dataset}" alt="Veri Seti Özeti">
    <figcaption><strong>Şekil 2.</strong> (1) Bölümlere göre sonuç dağılımı, (2) taş sayısı 4'ten 19'a çıktıkça patlama oranı ve ortalama simülasyon süresinin <em>O(N²)</em> ölçeklenmesi (~20 kat artış), (3) başlangıç kuvvet oranının güvenli ve patlayan hamlelerde çakıştığı bölge.</figcaption>
  </figure>

  <h2 class="sub">Tek Başına Vekil Modellerin Başarımı</h2>
  <p>Aynı test bölümlerinde altı yaklaşımın sonuçları Tablo 5'te sunulmuştur. <strong>H1 hipotezi doğrulanmıştır:</strong> tüm öğrenen modeller iki kural tabanlı yöntemi açık ara geride bırakmıştır. Normal testte (<code>test_id</code>) LightGBM %96,95 doğruluk ve %99,63 AUC ile en yüksek skoru almış; yanlış alarm oranını basit <em>t</em> = 0 kuralına göre <strong>%17,71'den %3,88'e (4,6 kat)</strong> indirmiştir. <strong>H2 hipotezi de doğrulanmıştır:</strong> eğitimde hiç görülmemiş 14–19 taşlı tahtalarda (<code>test_extrap</code>) ham PyTorch GNN doğruluğunu neredeyse kayıpsız koruyarak (%95,80 → %95,78) en düşük yanlış alarm oranına (<strong>%8,53</strong>; <em>t</em> = 0 kuralına göre <strong>4,1 kat düşüş</strong>) ulaşmıştır.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 5. Tek Başına Modellerin Doğruluk, F1, AUC ve Yanlış Alarm Oranı (FPR) Karşılaştırması</div>
    <table class="wide">
      <thead>
        <tr><th>Model</th><th>ID Acc</th><th>ID F1</th><th>ID AUC</th><th>ID FPR</th><th>Extrap Acc</th><th>Extrap F1</th><th>Extrap AUC</th><th>Extrap FPR</th><th>Zor Küme Acc</th></tr>
      </thead>
      <tbody>{''.join(model_rows)}</tbody>
    </table>
  </div>

  <h2 class="sub">Olasılık Kalibrasyonu ve Gerçek Hibrit Sistem Performansı</h2>
  <p>Platt kalibrasyonu yalnızca <code>val</code> verisi üzerinde eğitilmiştir. <code>test_id</code> üzerinde beklenen kalibrasyon hatası (ECE) LightGBM için <code>{cal['LightGBM']['test_id_raw']['ece']:.4f} → {cal['LightGBM']['test_id_cal']['ece']:.4f}</code>, GNN için <code>{cal['PyTorch GNN']['test_id_raw']['ece']:.4f} → {cal['PyTorch GNN']['test_id_cal']['ece']:.4f}</code> olarak iyileşmiştir (eşik değerleri LightGBM: <code>{cal['LightGBM']['raw_threshold_val']:.3f} → {cal['LightGBM']['cal_threshold_val']:.3f}</code>; GNN: <code>{cal['PyTorch GNN']['raw_threshold_val']:.3f} → {cal['PyTorch GNN']['cal_threshold_val']:.3f}</code>). <code>test_extrap</code> dağılım kayması nedeniyle kalibrasyon sonrası ECE her iki modelde hafif yükselmiştir (LightGBM: <code>{cal['LightGBM']['test_extrap_raw']['ece']:.4f} → {cal['LightGBM']['test_extrap_cal']['ece']:.4f}</code>; GNN: <code>{cal['PyTorch GNN']['test_extrap_raw']['ece']:.4f} → {cal['PyTorch GNN']['test_extrap_cal']['ece']:.4f}</code>).</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 6. Gerçek Fizik Fallback'li Hibrit Sistem Ölçümleri (<em>val</em>-seçili ~%20 marj, 5 tekrar, sıfır etiket sızıntısı)</div>
    <table class="wide">
      <thead>
        <tr><th>Yapılandırma</th><th>Bölüm</th><th>Acc</th><th>FPR</th><th>Atlanan%</th><th>YZ+Yönl.</th><th>Fizik</th><th>Toplam</th><th>Hızlanma</th></tr>
      </thead>
      <tbody>{''.join(hyb_rows)}</tbody>
    </table>
  </div>

  <p><strong>H4 hipotezi tam olarak doğrulanmıştır:</strong> gerçek <code>simulate_system()</code> çağrılarıyla <code>LightGBM+Fizik (Platt Kalibre)</code> sistemi <code>test_id</code>'de <strong>%99,88</strong> (%80,8 çağrı atlama) ve <code>test_extrap</code>'ta <strong>%99,92</strong> (%77,2 çağrı atlama) doğruluğa ulaşmıştır. Buna karşın gerçek uçtan uca hızlanma <strong>1,56±0,02×</strong> ve <strong>1,69±0,10×</strong> düzeyinde kalmıştır. Bunun nedeni <em>Amdahl Yasası</em>dır: kararsız sınır vakalar (yavaş kayma ve dönme) ortalama bir simülasyondan yaklaşık <strong>üç kat daha fazla entegrasyon adımı</strong> gerektirdiğinden toplam hesaplama süresinin büyük bölümünü oluşturur. Yoğun GNN ileri beslemesi tek başına ~1.033 ms sürdüğü için <code>test_id</code>'de hibrit sistemin toplam süresi tam fiziğin gerisinde kalabilmektedir (<code>0,98±0,07×</code>).</p>

  <figure>
    <img src="{img_models}" alt="Model Kıyaslama ve Gerçek Hibrit Eğrisi">
    <figcaption><strong>Şekil 3.</strong> (1) Normal, ekstrapolasyon ve kayan taşlardan oluşan zor alt kümede model başarımları, (2) <code>test_extrap</code> ROC eğrileri, (3) gerçek <code>simulate_system()</code> fallback çağrıları ile ölçülen Platt-kalibre hibrit doğruluk eğrileri.</figcaption>
  </figure>

  <h2 class="sub">Kalabalık Tahta Kırılımı, Çoklu Seed, Değişmezlik ve OOD Fizik Analizi</h2>
  <p>Eğitimde görülmeyen her taş sayısı için ayrı performans Tablo 7'de verilmiştir. 3 bağımsız test seed'i (2026, 9001, 9002) üzerinde <code>test_id</code> doğruluğu LightGBM'de <strong>{_num(seed_id['LightGBM']['acc']['mean'], 2)}±{_num(seed_id['LightGBM']['acc']['std'], 2)}%</strong>, GNN'de <strong>{_num(seed_id['PyTorch GNN']['acc']['mean'], 2)}±{_num(seed_id['PyTorch GNN']['acc']['std'], 2)}%</strong>; <code>test_extrap</code>'ta LightGBM'de <strong>{_num(seed_ex['LightGBM']['acc']['mean'], 2)}±{_num(seed_ex['LightGBM']['acc']['std'], 2)}%</strong> (FPR {_num(seed_ex['LightGBM']['fpr']['mean'], 2)}±{_num(seed_ex['LightGBM']['fpr']['std'], 2)}%), GNN'de <strong>{_num(seed_ex['PyTorch GNN']['acc']['mean'], 2)}±{_num(seed_ex['PyTorch GNN']['acc']['std'], 2)}%</strong> (FPR <strong>{_num(seed_ex['PyTorch GNN']['fpr']['mean'], 2)}±{_num(seed_ex['PyTorch GNN']['fpr']['std'], 2)}%</strong>) olarak ölçülmüştür. GNN'in varyansı ve yanlış alarm oranı kalabalık tahtalarda daha kararlıdır.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 7. Eğitimde Görülmemiş Taş Sayıları (N = 14–19) İçin Doğruluk ve (FPR) Kırılımı</div>
    <table>
      <thead>
        <tr><th>Taş Sayısı</th><th>Örnek</th><th>Patlama%</th><th>t=0 Acc (FPR)</th><th>LightGBM Acc (FPR)</th><th>PyTorch GNN Acc (FPR)</th></tr>
      </thead>
      <tbody>{''.join(extrap_rows)}</tbody>
    </table>
  </div>

  <p><strong>Değişmezlik Denetimi:</strong> Otomatik testlerde LightGBM öznitelikleri tahta sırası, dönme ve yansımaya karşı tam <strong>O(2)</strong> değişmez çıkmıştır (&lt; 10⁻³). Ham PyTorch GNN ise dönmeye (SO(2)) ve tam düğüm permütasyonuna karşı değişmez (&lt; 10⁻⁴), ancak işaretli çapraz çarpım/tork öznitelikleri nedeniyle aynada yansımaya karşı duyarlı çıkmıştır (maks. sapma <strong>0,1280</strong>). Eklenen <code>symmetrize_reflection=True</code> çıkarım modu bu farkı <strong>1,19×10⁻⁷</strong> düzeyine indirerek tam O(2) değişmezlik sağlamaktadır.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 8. Eğitim Dışı (OOD) Fizik Koşullarında Stres Testleri — Doğruluk ve (FPR)</div>
    <table class="wide">
      <thead>
        <tr><th>OOD Fizik Rejimi</th><th>n</th><th>t=0 (kal.)</th><th>LightGBM (kal.)</th><th>GNN (kal.)</th><th>Yanlış Kalibre (LGBM / GNN)</th></tr>
      </thead>
      <tbody>{''.join(ood_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_gen}" alt="Genelleme, Çoklu Seed ve OOD Fizik Analizi">
    <figcaption><strong>Şekil 4.</strong> (1) Taş sayısına göre doğruluk (N = 4–19), (2) 3 bağımsız seed'de kalabalık tahta doğruluğu ve FPR (ort. ± std), (3) kalibre parametrelerle eğitim dışı fizik koşullarındaki başarı.</figcaption>
  </figure>

  <p>Tablo 8'deki en kritik pratik bulgu, mıknatıs gücü (<code>d_crit = 5,0 cm</code>) değiştiğinde modellerin kalibre edilmiş parametreyle <strong>%96,4</strong> doğruluğu korurken yanlış kalibre edilmiş nominal parametreyle <strong>%82,1–82,7</strong> bandına düşmesidir. Bu sonuç, gerçek fiziksel taş ölçümlerinin yapılmasının zorunluluğunu nicel olarak kanıtlamaktadır.</p>

  <h2 class="sub">Yüksek Çözünürlüklü Risk Isı Haritası Kıyaslaması</h2>
  <p>12 farklı boyutlu taştan oluşan tek bir tahtada <strong>{hm['grid_size']}×{hm['grid_size']} ızgara × {hm['n_orientations']} yönelim (toplam {_num(hm['n_total_evals'], 0)} değerlendirme)</strong> için öznitelik/graf çıkarımı dahil uçtan uca tek koşu süreleri Tablo 9 ve Şekil 5'te sunulmuştur. <strong>H3 hipotezi doğrulanmıştır:</strong> LightGBM aynı haritayı tam fizik çözücüsünden <strong>{_num(hm['lgbm_speedup'], 1)} kat hızlı</strong> ve yalnızca <strong>0,0401</strong> ortalama mutlak hatayla üretmiştir.</p>

  <div class="tbl-wrap">
    <div class="tbl-title">Tablo 9. 12 Taşlı Yüksek Çözünürlüklü Risk Isı Haritası Süre ve Hata Kıyaslaması (Tek Koşu)</div>
    <table>
      <thead>
        <tr><th>Yöntem</th><th>Toplam Süre</th><th>Hızlanma</th><th>MAE</th><th>Uygulama Rolü</th></tr>
      </thead>
      <tbody>
        <tr><td>Gerçek Fizik Motoru (Numba)</td><td>{_num(hm['physics_ms'], 1)} ms</td><td>1,0×</td><td>0,0000</td><td>Referans çözücü / kesin kontrol</td></tr>
        <tr><td><strong>LightGBM Vekil Model (CPU)</strong></td><td><strong>{_num(hm['lgbm_total_ms'], 1)} ms</strong></td><td><strong>{_num(hm['lgbm_speedup'], 1)}×</strong></td><td><strong>{_num(hm['lgbm_mae'], 4)}</strong></td><td>Anlık harita ve canlı arayüz</td></tr>
        <tr><td>PyTorch GNN (RTX 3050 CUDA)</td><td>{_num(hm['gnn_total_ms'], 1)} ms</td><td>{_num(hm['gnn_speedup'], 1)}×</td><td>{_num(hm['gnn_mae'], 4)}</td><td>Kalabalık tahtada en düşük FPR</td></tr>
      </tbody>
    </table>
  </div>

  <figure>
    <img src="{img_heatmaps}" alt="Fizik vs LightGBM vs PyTorch GNN Isı Haritası">
    <figcaption><strong>Şekil 5.</strong> 12 taşlı tahtada (1) gerçek fizik simülatörü, (2) LightGBM vekil model, (3) PyTorch GNN ve (4) mutlak hata |GNN − Fizik| haritası. Hata değerleri neredeyse yalnızca keskin güvenli/tehlikeli faz sınırında yoğunlaşmaktadır.</figcaption>
  </figure>

  <!-- SONUÇ VE TARTIŞMA -->
  <h1 class="sec">Sonuç ve Tartışma</h1>
  <p>Bu çalışmada geliştirilen heterojen 2D MAGLY simülatörü ve vekil modelleme hattı dört hipotezin tamamını sayısal verilerle desteklemiştir:</p>
  <ol>
    <li>Fizik bilgili LightGBM modeli, <em>t</em> = 0 statik kuvvet kuralının yanlış alarm oranını normal tahtalarda 4,6 kat azaltarak %96,95 doğruluğa ve %99,63 AUC'ye ulaşmıştır (H1).</li>
    <li>Eğitimde görülmemiş 14–19 taşlı kalabalık tahtalarda PyTorch GNN, hem 3 bağımsız seed'de en düşük varyansı hem de en düşük yanlış alarm oranını (%6,63±1,75; orijinal testte %8,53) sağlamıştır (H2).</li>
    <li>Tek başına yüksek çözünürlüklü risk haritasında (55×55×4, tek koşu) LightGBM, öznitelik çıkarımı dahil 74,8 kat hızlanma ve 0,0401 MAE vermiştir (H3).</li>
    <li>Gerçek fizik fallback ile çalışan Platt-kalibre hibrit sistem %99,88–%99,92 doğruluğa ulaşmış; ancak sınır vakaların yüksek simülasyon süresi nedeniyle uçtan uca hızlanma 1,56–1,69 kat ölçülmüştür. Bu sonuç, hibrit mimari tasarımında yalnızca çağrı sayısını değil <em>örnek başına fizik süresini</em> de hesaba katmanın önemini göstermektedir (H4).</li>
  </ol>
  <p><strong>Sınırlılıklar:</strong> (a) Fiziksel parametreler henüz gerçek MAGLY taşlarıyla ölçülmemiş varsayımlardır ve OOD testi yanlış <code>d_crit</code> değerinin doğruluğu ~14 puan düşürebileceğini göstermiştir; (b) model yalnızca ikili sınıflandırma (<em>patladı / güvenli</em>) üretmektedir, tam yörünge tahmini yapmamaktadır; (c) ısı haritası hız kıyaslaması tek tahta üzerinde tek koşu olarak ölçülmüştür; (d) 2D düzlem ve sabit dairesel ip sınırı gerçek esnek ipi basitleştirmektedir.</p>

  <!-- ÖNERİLER -->
  <h1 class="sec">Öneriler</h1>
  <ul>
    <li><strong>Deneysel Kalibrasyon:</strong> Ek 1'deki ölçüm protokolünün gerçek MAGLY taşlarıyla tamamlanması ve 10–15 gerçek çok-taşlı masaüstü dizilimin simülatör tahminleriyle karşılaştırılması.</li>
    <li><strong>İstatistiksel Tekrar ve Aktif Öğrenme:</strong> Yüksek çözünürlüklü ısı haritası hız testinin birden fazla tahtada tekrarlanması; aynı simülasyon bütçesinde Rastgele Örnekleme, Belirsizlik Örneklemesi ve Aktif Öğrenmenin (<em>Active Learning</em>) kıyaslanması.</li>
    <li><strong>Derin Topluluk (Deep Ensemble) ve OOD Algılama:</strong> Birden çok GNN/LightGBM modelinin anlaşmazlığını belirsizlik göstergesi olarak kullanarak yanlış kalibrasyon durumlarının otomatik tespit edilmesi.</li>
    <li><strong>Canlı Kamera Entegrasyonu:</strong> Mevcut masaüstü arayüzüne (<code>run_demo.bat</code>) üstten kamera görüntüsü eklenerek sergi standında gerçek taşlarla anlık risk haritasının gösterilmesi.</li>
  </ul>

  <!-- KAYNAKLAR -->
  <h1 class="sec">Kaynaklar</h1>
  <div class="ref-list">
    <p>Breiman, L. (2001). Random forests. <em>Machine Learning</em>, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324</p>
    <p>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <em>Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</em> (ss. 785–794). https://doi.org/10.1145/2939672.2939785</p>
    <p>Forrester, A., Sóbester, A., &amp; Keane, A. (2008). <em>Engineering design via surrogate modelling: A practical guide</em>. John Wiley &amp; Sons.</p>
    <p>Griffiths, D. J. (2017). <em>Introduction to electrodynamics</em> (4. bs.). Cambridge University Press.</p>
    <p>Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 30, 3146–3154.</p>
    <p>Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., ... &amp; Battaglia, P. (2023). Learning skillful medium-range global weather forecasting. <em>Science</em>, 382(6677), 1416–1421. https://doi.org/10.1126/science.adi2336</p>
    <p>Magiera, M. P., Brendel, L., Wolf, D. E., &amp; Nowak, U. (2012). Magnetic friction: From Stokes to Coulomb behavior. <em>Physical Review B</em>, 85(17), 174415. https://doi.org/10.1103/PhysRevB.85.174415</p>
    <p>Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. <em>Advances in Large Margin Classifiers</em> (ss. 61–74). MIT Press.</p>
    <p>Sanchez-Gonzalez, A., Godwin, J., Pfaff, T., Ying, R., Leskovec, J., &amp; Battaglia, P. (2020). Learning to simulate complex physics with graph networks. <em>Proceedings of the 37th International Conference on Machine Learning (ICML)</em>, 119, 8459–8468.</p>
    <p>Schönke, J., Schneider, T. M., &amp; Rehberg, I. (2015). Infinite geometric frustration in a cubic dipole cluster. <em>Physical Review B</em>, 91(2), 020410. https://doi.org/10.1103/PhysRevB.91.020410</p>
  </div>

  <div class="page-break"></div>

  <!-- EKLER -->
  <h1 class="sec">Ekler</h1>
  <h2 class="sub">Ek 1. Gerçek MAGLY Taşları Deneysel Ölçüm Formu (Doldurulacak)</h2>
  <div class="tbl-wrap">
    <table class="small-tbl">
      <thead>
        <tr><th>Ölçüm</th><th>Yöntem</th><th>Ölçülen Değer (Ort ± Std)</th><th>Tekrar Sayısı</th></tr>
      </thead>
      <tbody>
        <tr><td>Taş yarıçapı aralığı (<code>r_min</code>, <code>r_max</code>)</td><td>Cetvel / kumpas</td><td>__________________ cm</td><td>Her taş</td></tr>
        <tr><td>Ortalama taş kütlesi (<code>m_0</code>)</td><td>Hassas terazi</td><td>__________________ g</td><td>Tüm set</td></tr>
        <tr><td>Statik sürtünme (<code>μ_s = tan α</code>)</td><td>Eğik düzlem deneyi</td><td>__________________</td><td>5 tekrar</td></tr>
        <tr><td>Kritik yapışma mesafesi (<code>d_crit</code>)</td><td>Uç uca cetvel ölçümü</td><td>__________________ cm</td><td>10 tekrar</td></tr>
        <tr><td>Çember yarıçapı (<code>R_arena</code>)</td><td>İp çemberi çapı / 2</td><td>__________________ cm</td><td>3 tekrar</td></tr>
        <tr><td>Çok-taşlı gerçek doğrulama uyumu</td><td>Masaüstü 2–4 taş dizilimi</td><td>______ / 10 doğru</td><td>10 senaryo</td></tr>
      </tbody>
    </table>
  </div>

  <div class="page-break"></div>

  <h2 class="sub">Ek 2. Otomatik Test Suite Özeti (34/34 Geçti)</h2>
  <div class="tbl-wrap">
    <table class="small-tbl">
      <thead>
        <tr><th>Test Modülü</th><th>Test Sayısı</th><th>Kapsam</th></tr>
      </thead>
      <tbody>
        <tr><td><code>tests/test_physics.py</code></td><td>15</td><td>Sonlu fark kuvvet/tork, Newton 3. yasa, kanonik geometriler, heterojen asimetri, zincirleme reaksiyon, permütasyon/O(2) eşdeğerlik, stick-slip, timeout, <em>dt</em> yakınsaması</td></tr>
        <tr><td><code>tests/test_dataset.py</code></td><td>4</td><td>Örnek sayıları, sıfır <code>board_id</code> sızıntısı, NaN/Inf/padding ve sınır kontrolleri</td></tr>
        <tr><td><code>tests/test_hybrid.py</code></td><td>6</td><td>Etiket parametresi yasağı, gerçek <code>simulate_system()</code> çağrı doğrulaması, <code>0.715</code> merkezli belirsizlik, sınır marjları, Platt kalibrasyonu</td></tr>
        <tr><td><code>tests/test_invariance.py</code></td><td>3</td><td>LightGBM O(2), GNN SO(2) + tam düğüm permütasyonu ve <code>symmetrize_reflection</code> denetimi</td></tr>
        <tr><td><code>tests/test_models_and_report.py</code></td><td>6</td><td>Öznitelik/graf şekilleri, kayıtlı model yükleme, JSON bütünlüğü, taşınabilir tarayıcı ve PDF doğrulaması</td></tr>
      </tbody>
    </table>
  </div>

</body>
</html>
"""
    return html


def build_tubitak_html_file() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = build_tubitak_html()
    HTML_PATH.write_text(html, encoding="utf-8")
    limits = _check_tubitak_constraints()
    print(
        f"Saved HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB) | "
        f"Title={limits['title_words']} words | Abstract={limits['abstract_words']} words | "
        f"Keywords={limits['keywords_count']}"
    )
    return HTML_PATH


def export_tubitak_pdf() -> None:
    html_path = build_tubitak_html_file()
    print_html_to_pdf(html_path, PDF_PATH)


if __name__ == "__main__":
    export_tubitak_pdf()
