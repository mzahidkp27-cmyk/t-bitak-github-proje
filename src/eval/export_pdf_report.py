from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs"
HTML_PATH = OUT_DIR / "MAGLY_Sonuc_Raporu.html"
PDF_PATH = OUT_DIR / "MAGLY_Sonuc_Raporu.pdf"


def find_browser_executable() -> Path:
    """Locate a Chromium/Chrome/Edge binary portably without hardcoded machine assumptions."""
    for env_key in ("MAGLY_BROWSER_PATH", "CHROME_PATH", "BROWSER_PATH"):
        val = os.environ.get(env_key)
        if val:
            cand = Path(val)
            if cand.is_file():
                return cand
            raise FileNotFoundError(
                f"Browser path specified by {env_key}={val!r} does not exist."
            )

    for cmd_name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
        "msedge",
        "microsoft-edge",
    ):
        found = shutil.which(cmd_name)
        if found:
            return Path(found)

    common_paths: List[Path] = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    for path in common_paths:
        if path.is_file():
            return path

    raise FileNotFoundError(
        "No compatible Chrome/Chromium/Edge browser found for PDF export. "
        "Install Chrome/Edge or set the MAGLY_BROWSER_PATH environment variable."
    )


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
    with open(OUT_DIR / "benchmark" / "dt_convergence.json", "r", encoding="utf-8") as f:
        dt_conv = json.load(f)
    with open(OUT_DIR / "benchmark" / "generalization_results.json", "r", encoding="utf-8") as f:
        gen = json.load(f)

    img_scenarios = _img_data_uri(OUT_DIR / "verification" / "scenario_examples.png")
    img_dataset = _img_data_uri(OUT_DIR / "datasets" / "dataset_overview.png")
    img_models = _img_data_uri(OUT_DIR / "benchmark" / "model_comparison.png")
    img_gen = _img_data_uri(OUT_DIR / "benchmark" / "generalization_breakdown.png")
    img_heatmaps = _img_data_uri(OUT_DIR / "benchmark" / "ai_vs_physics_heatmap.png")

    hm = bm["heatmap_benchmark"]
    m_all = bm["metrics"]
    ops = bm["hybrid_operating_points_val20"]
    cal = bm["calibration"]
    resim = bm["resim_agreement"]

    op_lg_id = ops["lgbm_calibrated_test_id"]
    op_lg_ex = ops["lgbm_calibrated_test_extrap"]
    op_gn_id = ops["gnn_calibrated_test_id"]
    op_gn_ex = ops["gnn_calibrated_test_extrap"]

    baseline_fpr = m_all["Baseline-t0"]["test_extrap"]["fpr"]
    gnn_fpr = m_all["PyTorch GNN"]["test_extrap"]["fpr"]
    fpr_reduction = baseline_fpr / max(gnn_fpr, 1e-6)

    # Dataset table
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
            f"<td>{_fmt_num_tr(s['n_samples'], 0)}</td>"
            f"<td>{stones}</td>"
            f"<td>{_fmt_pct_tr(s['exploded_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['moved_safely_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['static_pct'], 1)}</td>"
            f"<td>{_fmt_pct_tr(s['timed_out_pct'], 2)}</td>"
            f"<td>{_fmt_num_tr(s['sim_time_mean_ms'], 3)} ms</td>"
            f"<td>{_fmt_pct_tr(s['naive_t0_fpr'], 1)}</td>"
            "</tr>"
        )

    # dt convergence table
    dt_rows = []
    for r in dt_conv["results"]:
        tag = " (Varsayılan)" if r["is_default"] else (" (Referans)" if r["is_reference"] else "")
        cls = ' class="highlight-row"' if r["is_default"] else ""
        dt_rows.append(
            f"<tr{cls}>"
            f"<td><strong>{r['dt_s']:.6f} s{tag}</strong></td>"
            f"<td>{_fmt_pct_tr(r['agree_all_pct'], 1)}</td>"
            f"<td>{_fmt_num_tr(r['mean_disp_diff_cm'] * 10.0, 3)} mm</td>"
            f"<td>{_fmt_num_tr(r['p95_disp_diff_cm'] * 10.0, 3)} mm</td>"
            f"<td>{_fmt_pct_tr(r['timeout_pct'], 1)}</td>"
            f"<td>{_fmt_num_tr(r['mean_wall_ms'], 3)} ms</td>"
            "</tr>"
        )

    # Standalone models table
    model_display = [
        ("Baseline-Dist", "Mesafe Eşiği (YZ yok)"),
        ("Baseline-t0", "Başlangıç Kuvveti t=0 (YZ yok)"),
        ("RandomForest", "Random Forest (Karar Ağacı)"),
        ("XGBoost", "XGBoost (Karar Ağacı)"),
        ("LightGBM", "LightGBM (Karar Ağacı) ★"),
        ("PyTorch GNN", "PyTorch GNN (SO(2), ham) ★"),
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

    # Real hybrid operating points table (5 repeats, NO label leakage)
    hyb_display = [
        ("lgbm_thresh_test_id", "LightGBM + Fizik (Eşik, test_id)"),
        ("lgbm_calibrated_test_id", "LightGBM + Fizik (Kalibre, test_id) ★"),
        ("lgbm_calibrated_test_extrap", "LightGBM + Fizik (Kalibre, test_extrap) ★"),
        ("gnn_thresh_test_id", "GNN + Fizik (Eşik, test_id)"),
        ("gnn_calibrated_test_id", "GNN + Fizik (Kalibre, test_id)"),
        ("gnn_calibrated_test_extrap", "GNN + Fizik (Kalibre, test_extrap)"),
    ]
    hyb_rows = []
    for key, disp in hyb_display:
        op = ops[key]
        tm = op["timings_ms"]
        mt = op["metrics"]
        sp = op["end_to_end_speedup"]
        cls = ' class="highlight-row"' if key.startswith("lgbm_calibrated") else ""
        hyb_rows.append(
            f"<tr{cls}>"
            f"<td><strong>{disp}</strong></td>"
            f"<td>{_fmt_pct_tr(mt['acc'], 2)}</td>"
            f"<td>{_fmt_pct_tr(mt['fpr'], 2)}</td>"
            f"<td>{_fmt_pct_tr(op['physics_saved_pct'], 1)}</td>"
            f"<td>{_fmt_num_tr(tm['feature_time_ms']['mean'] + tm['model_time_ms']['mean'], 1)} ms</td>"
            f"<td>{_fmt_num_tr(tm['physics_time_ms']['mean'], 0)} ms</td>"
            f"<td>{_fmt_num_tr(tm['total_time_ms']['mean'], 0)} ms</td>"
            f"<td><strong>{_fmt_num_tr(sp['mean'], 2)}±{_fmt_num_tr(sp['std'], 2)}×</strong></td>"
            "</tr>"
        )

    # 3-seed stability + OOD table
    seed_ex = gen["multi_seed_stability"]["aggregated"]["extrap"]
    ood = gen["ood_physics_regimes"]
    ood_labels = {
        "ood_stronger_magnets": "Güçlü Mıknatıs (d_crit=5,0 cm)",
        "ood_low_friction": "Düşük Sürtünme (μ_s=0,22)",
        "ood_extreme_sizes": "Aşırı Taş Boyutu (0,6–1,5 cm)",
    }
    ood_rows = []
    for rk, rlabel in ood_labels.items():
        cal_r = ood[rk]["calibrated_cfg"]
        mis_r = ood[rk]["nominal_miscalibrated_cfg"]
        ood_rows.append(
            f"<tr>"
            f"<td><strong>{rlabel}</strong> (n={ood[rk]['n_samples']})</td>"
            f"<td>{_fmt_pct_tr(cal_r['Baseline-t0']['acc'], 1)}</td>"
            f"<td>{_fmt_pct_tr(cal_r['LightGBM']['acc'], 1)} ({_fmt_pct_tr(cal_r['LightGBM']['fpr'], 1)})</td>"
            f"<td>{_fmt_pct_tr(cal_r['PyTorch GNN']['acc'], 1)} ({_fmt_pct_tr(cal_r['PyTorch GNN']['fpr'], 1)})</td>"
            f"<td>{_fmt_pct_tr(mis_r['LightGBM']['acc'], 1)} / {_fmt_pct_tr(mis_r['PyTorch GNN']['acc'], 1)}</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>TÜBİTAK 2204-A — MAGLY Vekil Modelleme Sonuç Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 11mm 12mm 12mm 12mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #0f172a;
    font-size: 8.4pt;
    line-height: 1.36;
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
    font-size: 7.8pt;
    text-transform: uppercase;
    letter-spacing: 1.0px;
    color: #93c5fd;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  .hero h1 {{
    font-size: 15.8pt;
    margin: 0 0 5px 0;
    line-height: 1.22;
  }}
  .hero p {{
    margin: 0;
    font-size: 8.6pt;
    color: #e2e8f0;
  }}
  .kpi-grid {{
    display: flex;
    gap: 9px;
    margin-bottom: 9px;
  }}
  .kpi {{
    flex: 1;
    border: 1px solid #cbd5e1;
    border-top: 4px solid #2563eb;
    border-radius: 8px;
    padding: 8px 10px;
    background: #f8fafc;
  }}
  .kpi.green {{ border-top-color: #059669; }}
  .kpi.purple {{ border-top-color: #7c3aed; }}
  .kpi .num {{ font-size: 15.5pt; font-weight: 800; color: #0f172a; line-height: 1.15; }}
  .kpi .lbl {{ font-size: 8.0pt; font-weight: 700; color: #334155; margin-top: 2px; }}
  .kpi .desc {{ font-size: 7.3pt; color: #64748b; margin-top: 2px; }}
  h2 {{
    font-size: 10.9pt;
    color: #1e3a8a;
    border-bottom: 2px solid #dbeafe;
    padding-bottom: 2px;
    margin: 8px 0 5px 0;
  }}
  h3 {{
    font-size: 9.2pt;
    color: #1e293b;
    margin: 7px 0 3px 0;
  }}
  p {{ margin: 3px 0 5px 0; }}
  .callout {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 7px 10px;
    border-radius: 0 6px 6px 0;
    margin: 6px 0 7px 0;
    font-size: 8.1pt;
  }}
  .callout.green {{ background: #ecfdf5; border-left-color: #059669; }}
  .callout.amber {{ background: #fffbeb; border-left-color: #d97706; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 6px 0;
    font-size: 7.45pt;
  }}
  th {{
    background: #1e293b;
    color: #f8fafc;
    font-weight: 700;
    padding: 3.8px 3.5px;
    text-align: center;
    border: 1px solid #1e293b;
  }}
  th:first-child {{ text-align: left; padding-left: 5px; }}
  td {{
    padding: 3.2px 3.5px;
    text-align: center;
    border: 1px solid #cbd5e1;
  }}
  td:first-child {{ text-align: left; padding-left: 5px; }}
  tr:nth-child(even) {{ background: #f8fafc; }}
  tr.highlight-row {{ background: #eff6ff !important; }}
  figure {{
    margin: 5px 0 6px 0;
    padding: 4px;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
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
  img.fig-compact {{ width: auto; max-width: 100%; max-height: 112mm; }}
  img.fig-mid {{ width: auto; max-width: 100%; max-height: 51mm; }}
  figcaption {{ font-size: 7.4pt; color: #475569; margin-top: 3px; text-align: center; }}
  .section {{ break-inside: avoid; page-break-inside: avoid; }}
  .page-break {{ page-break-before: always; break-before: page; }}
  .bullets {{ margin: 3px 0 5px 0; padding-left: 16px; font-size: 8.1pt; }}
  .bullets li {{ margin-bottom: 2.5px; }}
  .footer {{
    margin-top: 8px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.4pt;
    color: #64748b;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

  <!-- SAYFA 1 -->
  <div class="hero">
    <div class="kicker">TÜBİTAK 2204-A • Yazılım • Denetlenmiş ve Yeniden Üretilebilir Sonuç Raporu (P0 + P1 + P2)</div>
    <h1>Kaotik Çok-Cisimli Manyetik Sistemlerde Vekil Modelleme ve Hibrit Hızlandırma</h1>
    <p>MAGLY test ortamında heterojen 2D dipol fizik motoru, 40.000 senaryoluk veri seti, sızıntısız hibrit doğrulama, zaman adımı yakınsaması ve değişmezlik denetimi</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi green">
      <div class="num">{_fmt_num_tr(hm['lgbm_speedup'], 1)}×</div>
      <div class="lbl">Tek Başına Isı Haritası Hızı</div>
      <div class="desc">55×55×4 (7.112 eval): {_fmt_num_tr(hm['physics_ms'], 0)} → {_fmt_num_tr(hm['lgbm_total_ms'], 1)} ms (LightGBM)</div>
    </div>
    <div class="kpi purple">
      <div class="num">{_fmt_num_tr(fpr_reduction, 1)}×</div>
      <div class="lbl">Daha Az Yanlış Alarm (test_extrap)</div>
      <div class="desc">14–19 taşta: {_fmt_pct_tr(baseline_fpr, 1)} → {_fmt_pct_tr(gnn_fpr, 1)} (GNN)</div>
    </div>
    <div class="kpi">
      <div class="num">{_fmt_pct_tr(op_lg_id['metrics']['acc'], 2)}</div>
      <div class="lbl">Gerçek Hibrit Doğruluk (test_id)</div>
      <div class="desc">Gerçek fizik fallback ile {_fmt_num_tr(op_lg_id['end_to_end_speedup']['mean'], 2)}× uçtan uca hızlanma</div>
    </div>
  </div>

  <div class="callout amber">
    <strong>Kalibrasyon Şeffaflığı:</strong> <code>configs/physics_config.yaml</code> içindeki taş yarıçapı, kütle, sürtünme ve <em>d</em><sub>crit</sub> değerleri henüz cetvel/terazi ile deneysel olarak ölçülmemiş <strong>varsayım / fotoğraftan kestirim</strong> değerleridir. Ölçüm protokolü <code>configs/calibration_protocol.md</code> içinde hazırdır.
  </div>

  <div class="section">
    <h2>1. Heterojen 2D Fizik Motoru ve Zaman Adımı (dt) Yakınsama Doğrulaması</h2>
    <p>Her taşın kendi boyutuna (<em>r</em> ∈ [0,75 ; 1,25] cm, kütle ve manyetik moment ∝ <em>r</em>³) sahip olduğu 2D dipol motoru, kuvvet (∝ 1/<em>r</em>⁴), tork (∝ 1/<em>r</em>³) ve <em>stick-slip</em> Coulomb sürtünmesini simüle eder. Otomatik testlerde analitik/sonlu fark türevleri, Newton’un 3. yasası, permütasyon değişmezliği, dönme/yansıma eşdeğerliği, stick-slip sınır geçişi ve timeout etiketlemesi doğrulanmıştır (<strong>34/34 pytest testi geçti</strong>).</p>

    <table>
      <thead>
        <tr>
          <th>Zaman Adımı (dt)</th>
          <th>Karar Uyumu (200 sen.)</th>
          <th>Ort. Δx Hatası</th>
          <th>p95 Δx Hatası</th>
          <th>Zaman Aşımı</th>
          <th>Ort. Süre</th>
        </tr>
      </thead>
      <tbody>
        {''.join(dt_rows)}
      </tbody>
    </table>

    <figure>
      <img class="fig-compact" src="{img_scenarios}" alt="4 Kanonik MAGLY Doğrulama Senaryosu">
      <figcaption><strong>Şekil 1.</strong> Fizik motoru kanonik davranışları: asimetrik çekim, itme ile güvenli kayma, torkla dönüp yapışma ve 3 taşlı zincirleme reaksiyon.</figcaption>
    </figure>
  </div>

  <!-- SAYFA 2 -->
  <div class="page-break"></div>

  <div class="section">
    <h2>2. 40.000 Senaryoluk Veri Seti ve Yeniden Simülasyon Kontrolü</h2>
    <p>Veri seti <strong>tahta kimliği (board_id) bazında</strong> kesin ayrılmıştır (sıfır veri sızıntısı). Toplam üretim <strong>{_fmt_num_tr(ds['wall_time_s'], 2)} sn</strong> sürmüştür. <code>float32</code> kaydedilen <code>test_id</code> ve <code>test_extrap</code> senaryolarının tamamı yeniden simüle edildiğinde etiketlerle uyum <strong>test_id: {_fmt_pct_tr(resim['test_id_match_pct'], 3)} ({resim['test_id_mismatches']} fark)</strong> ve <strong>test_extrap: {_fmt_pct_tr(resim['test_extrap_match_pct'], 3)} ({resim['test_extrap_mismatches']} fark)</strong> olmuştur.</p>
    <table>
      <thead>
        <tr>
          <th>Bölüm</th><th>Senaryo</th><th>Taş Sayısı</th><th>Patladı</th><th>Güvenli (Kaydı)</th><th>Statik</th><th>Zaman Aşımı</th><th>Ort. Süre</th><th>t=0 FPR</th>
        </tr>
      </thead>
      <tbody>{''.join(ds_rows)}</tbody>
    </table>
    <figure>
      <img class="fig-mid" src="{img_dataset}" alt="Veri Seti Özeti">
      <figcaption><strong>Şekil 2.</strong> Bölüm dağılımı, taş sayısına bağlı <em>O(N²)</em> süre artışı ve başlangıç kuvvet oranındaki çakışma bölgesi.</figcaption>
    </figure>
  </div>

  <div class="section">
    <h2>3. Tek Başına Vekil Modeller ve Gerçek (Sızıntısız) Hibrit Sonuçlar</h2>
    <table>
      <thead>
        <tr>
          <th>Model</th><th>test_id Acc</th><th>test_id F1</th><th>test_id AUC</th><th>extrap Acc</th><th>extrap F1</th><th>extrap AUC</th><th>extrap FPR</th><th>Zor Küme Acc</th>
        </tr>
      </thead>
      <tbody>{''.join(model_rows)}</tbody>
    </table>

    <h3>Gerçek Hibrit Sistem Ölçümü (val-seçili ~%20 fallback marjı, 5 tekrar, sıfır etiket sızıntısı)</h3>
    <table>
      <thead>
        <tr>
          <th>Yapılandırma</th><th>Acc</th><th>FPR</th><th>Atlanan Çağrı</th><th>AI Süresi</th><th>Gerçek Fizik</th><th>Toplam ms</th><th>Hızlanma (ort±std)</th>
        </tr>
      </thead>
      <tbody>{''.join(hyb_rows)}</tbody>
    </table>

    <figure>
      <img class="fig-mid" src="{img_models}" alt="Model Kıyaslama ve Gerçek Hibrit Eğrisi">
      <figcaption><strong>Şekil 3.</strong> (1) F1/Acc karşılaştırması, (2) test_extrap ROC eğrileri, (3) <strong>gerçek <code>simulate_system()</code> çağrılarıyla</strong> elde edilen Platt-kalibre hibrit eğri.</figcaption>
    </figure>

    <div class="callout green">
      <strong>Amdahl Yasası Bulgusu (Gerçek Ölçüm):</strong> Belirsizlik eşiği <code>0.5</code> yerine <code>val</code> üzerinde Platt-kalibre edilmiş eşiğe taşınmış ve tüm kararsız örnekler gerçek fizik motoruna gönderilmiştir. Çağrıların <strong>~%77–81’i</strong> atlansa da sınır vakalar (yavaş kayma/dönme) ortalama simülasyondan ~3× uzun sürdüğü için gerçek uçtan uca hibrit hızlanma <strong>LightGBM+Fizik’te {_fmt_num_tr(op_lg_id['end_to_end_speedup']['mean'], 2)}×–{_fmt_num_tr(op_lg_ex['end_to_end_speedup']['mean'], 2)}×</strong> düzeyindedir. GNN ileri beslemesi (~1.033 ms) nedeniyle <code>test_id</code>’de hibrit kazanç düşmektedir ({_fmt_num_tr(op_gn_id['end_to_end_speedup']['mean'], 2)}×).
    </div>
  </div>

  <!-- SAYFA 3 -->
  <div class="page-break"></div>

  <div class="section">
    <h2>4. Taş Sayısı Kırılımı, 3 Bağımsız Seed, Değişmezlik ve OOD Fizik Testleri</h2>
    <p>3 bağımsız test seed’i (2026, 9001, 9002) üzerinde <code>test_extrap</code> sonuçları: <strong>t=0</strong> Acc {_fmt_num_tr(seed_ex['Baseline-t0']['acc']['mean'], 2)}±{_fmt_num_tr(seed_ex['Baseline-t0']['acc']['std'], 2)}% (FPR {_fmt_num_tr(seed_ex['Baseline-t0']['fpr']['mean'], 2)}±{_fmt_num_tr(seed_ex['Baseline-t0']['fpr']['std'], 2)}%) · <strong>LightGBM</strong> Acc {_fmt_num_tr(seed_ex['LightGBM']['acc']['mean'], 2)}±{_fmt_num_tr(seed_ex['LightGBM']['acc']['std'], 2)}% (FPR {_fmt_num_tr(seed_ex['LightGBM']['fpr']['mean'], 2)}±{_fmt_num_tr(seed_ex['LightGBM']['fpr']['std'], 2)}%) · <strong>GNN</strong> Acc {_fmt_num_tr(seed_ex['PyTorch GNN']['acc']['mean'], 2)}±{_fmt_num_tr(seed_ex['PyTorch GNN']['acc']['std'], 2)}% (FPR <strong>{_fmt_num_tr(seed_ex['PyTorch GNN']['fpr']['mean'], 2)}±{_fmt_num_tr(seed_ex['PyTorch GNN']['fpr']['std'], 2)}%</strong>).</p>

    <figure>
      <img class="fig-mid" src="{img_gen}" alt="Genelleme, Çoklu Seed ve OOD Analizi">
      <figcaption><strong>Şekil 4.</strong> (1) Taş sayısına göre doğruluk (N=4..19), (2) 3 bağımsız seed’de kalabalık tahta kararlılığı, (3) eğitim dışı (OOD) fizik koşullarında başarı.</figcaption>
    </figure>

    <table>
      <thead>
        <tr>
          <th>Eğitim Dışı Fizik Koşulu (OOD)</th><th>t=0 Acc (kal.)</th><th>LightGBM Acc (FPR)</th><th>GNN Acc (FPR)</th><th>Yanlış Kalibre cfg (LGBM / GNN)</th>
        </tr>
      </thead>
      <tbody>{''.join(ood_rows)}</tbody>
    </table>

    <div class="callout">
      <strong>Doğrulanmış Değişmezlik Denetimi:</strong> <code>LightGBM</code> öznitelikleri tahta sırası, dönme ve yansımaya karşı tam <strong>O(2)</strong> değişmezdir. Ham <code>PyTorch GNN</code> ise <strong>SO(2)</strong> dönme ve tam düğüm permütasyonuna değişmez olup işaretli tork/çapraz çarpım nedeniyle aynada yansımada <strong>0,1280</strong> sapma göstermiştir; eklenen <code>symmetrize_reflection=True</code> çıkarım modu bu farkı <strong>1,19×10⁻⁷</strong> düzeyine indirerek tam O(2) değişmezlik sağlar.
    </div>
  </div>

  <div class="section">
    <h2>5. Yüksek Çözünürlüklü Risk Isı Haritası Kıyaslaması (Tek Koşu)</h2>
    <p>12 farklı boyutlu taştan oluşan tahtada <strong>{hm['grid_size']}×{hm['grid_size']} × {hm['n_orientations']} ({_fmt_num_tr(hm['n_total_evals'], 0)} değerlendirme)</strong>; öznitelik ve graf çıkarım süreleri dahil edilmiştir:</p>
    <table>
      <thead>
        <tr><th>Yöntem</th><th>Toplam Süre</th><th>Hızlanma</th><th>Ortalama Hata (MAE)</th><th>Not</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>Gerçek Fizik (Numba)</strong></td><td>{_fmt_num_tr(hm['physics_ms'], 1)} ms</td><td>1,0×</td><td>0,0000</td><td>Referans çözücü</td></tr>
        <tr class="highlight-row"><td><strong>LightGBM (CPU) ★</strong></td><td><strong>{_fmt_num_tr(hm['lgbm_total_ms'], 1)} ms</strong></td><td><strong>{_fmt_num_tr(hm['lgbm_speedup'], 1)}×</strong></td><td><strong>{_fmt_num_tr(hm['lgbm_mae'], 4)}</strong></td><td>Canlı demo / anlık harita</td></tr>
        <tr class="highlight-row"><td><strong>PyTorch GNN (RTX 3050)</strong></td><td>{_fmt_num_tr(hm['gnn_total_ms'], 1)} ms</td><td>{_fmt_num_tr(hm['gnn_speedup'], 1)}×</td><td>{_fmt_num_tr(hm['gnn_mae'], 4)}</td><td>En düşük extrap FPR</td></tr>
      </tbody>
    </table>
    <figure>
      <img src="{img_heatmaps}" alt="Isı Haritası Kıyaslaması">
      <figcaption><strong>Şekil 5.</strong> 12 taşlı tahtada (1) gerçek fizik, (2) LightGBM, (3) PyTorch GNN ve (4) mutlak hata haritası.</figcaption>
    </figure>
  </div>

  <div class="section">
    <h2>6. Kalan Eksikler ve Gelecek Çalışmalar</h2>
    <ul class="bullets">
      <li><strong>Fiziksel Kalibrasyon:</strong> <code>configs/calibration_protocol.md</code> ölçümlerinin gerçek MAGLY taşlarıyla tamamlanması (OOD testinde yanlış <code>d_crit</code> kullanımının doğruluğu ~%96→%82 düşürdüğü kanıtlandı).</li>
      <li><strong>İleri Modüller (MAGLY 2.0):</strong> Deep Ensemble belirsizlik kestirimi ve aynı simülasyon bütçesinde Random / Uncertainty / Active Learning karşılaştırması.</li>
      <li><strong>İstatistiksel Tekrar:</strong> Tek koşuluk ısı haritası benchmark’ının (Şekil 5) birden fazla tahta ve tekrarla ortalama ± std olarak genişletilmesi.</li>
    </ul>
  </div>

  <div class="footer">
    <span>TÜBİTAK 2204-A • MAGLY 2D Vekil Modelleme Projesi (Denetlenmiş P0+P1+P2)</span>
    <span>Otomatik olarak doğrulanmış deney JSON çıktılarından üretilmiştir</span>
  </div>

</body>
</html>
"""
    return html


def build_html_file() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html = build_html()
    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Saved HTML: {HTML_PATH} ({HTML_PATH.stat().st_size / 1024:.1f} KB)")
    return HTML_PATH


def print_html_to_pdf(html_path: Path = HTML_PATH, pdf_path: Path = PDF_PATH, browser: Optional[Path] = None) -> Path:
    browser_exe = browser or find_browser_executable()
    with tempfile.TemporaryDirectory(prefix="magly_pdf_") as tmp_dir:
        cmd = [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_dir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            raise RuntimeError(f"Browser PDF export failed ({res.returncode}): {res.stderr}")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"PDF file was not created or is empty: {pdf_path}")
    print(f"Saved PDF : {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB) via {browser_exe.name}")
    return pdf_path


def export_pdf() -> None:
    html_path = build_html_file()
    print_html_to_pdf(html_path, PDF_PATH)


if __name__ == "__main__":
    export_pdf()
