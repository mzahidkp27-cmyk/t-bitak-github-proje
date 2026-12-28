from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.eval.export_pdf_report import PDF_PATH, build_html, find_browser_executable
from src.models.features import (
    EDGE_FEAT_DIM,
    MAX_N,
    NODE_FEAT_DIM,
    TABULAR_FEATURE_NAMES,
    extract_graph_tensors,
    extract_tabular_features,
)
from src.models.gnn_model import load_trained_gnn, predict_gnn_probs
from src.physics.config import load_config


def _load_sample_slice(n: int = 12):
    d = np.load(Path("outputs/datasets/test_id.npz"))
    return d["pos"][:n], d["theta"][:n], d["radii"][:n], d["n_stones"][:n]


def test_tabular_feature_extraction_shapes_finiteness_and_physics_signs():
    cfg = load_config()
    pos, th, rd, ns = _load_sample_slice(12)
    X, names = extract_tabular_features(pos, th, rd, ns, cfg)

    assert X.shape == (12, len(TABULAR_FEATURE_NAMES))
    assert names == TABULAR_FEATURE_NAMES
    assert np.all(np.isfinite(X))
    assert np.all(X[:, names.index("n_stones")] == ns.astype(np.float32))
    assert np.all(X[:, names.index("cand_min_dist_norm")] > 0.0)
    assert np.all(X[:, names.index("max_combined_ratio")] >= 0.0)


def test_graph_tensor_extraction_shapes_masks_and_zero_self_loops():
    cfg = load_config()
    pos, th, rd, ns = _load_sample_slice(10)
    nf, ef, nm = extract_graph_tensors(pos, th, rd, ns, cfg)

    assert nf.shape == (10, MAX_N, NODE_FEAT_DIM)
    assert ef.shape == (10, MAX_N, MAX_N, EDGE_FEAT_DIM)
    assert nm.shape == (10, MAX_N)
    assert np.all(np.isfinite(nf))
    assert np.all(np.isfinite(ef))

    for i in range(10):
        k = int(ns[i])
        assert int(np.sum(nm[i])) == k
        # Exactly one candidate node flagged in feature slot 2
        assert int(np.sum(nf[i, :k, 2] > 0.5)) == 1
        # Zero self-loops on diagonal
        for j in range(MAX_N):
            assert np.all(ef[i, j, j] == 0.0)
        # Zero padded nodes
        assert np.all(nf[i, k:] == 0.0)


def test_saved_models_load_and_predict_valid_probabilities():
    cfg = load_config()
    pos, th, rd, ns = _load_sample_slice(8)
    X, _ = extract_tabular_features(pos, th, rd, ns, cfg)

    for model_file in ("lightgbm.joblib", "xgboost.joblib"):
        m = joblib.load(Path("outputs/models") / model_file)
        p = m.predict_proba(X)[:, 1]
        assert p.shape == (8,)
        assert np.all(np.isfinite(p))
        assert np.all((p >= 0.0) & (p <= 1.0))

    gnn, device, thresh = load_trained_gnn()
    assert 0.0 < thresh < 1.0
    p_g = predict_gnn_probs(pos, th, rd, ns, gnn, cfg, device)
    assert p_g.shape == (8,)
    assert np.all(np.isfinite(p_g))
    assert np.all((p_g >= 0.0) & (p_g <= 1.0))


def test_benchmark_and_p1_json_outputs_integrity():
    bm_path = Path("outputs/benchmark/benchmark_results.json")
    dt_path = Path("outputs/benchmark/dt_convergence.json")
    gen_path = Path("outputs/benchmark/generalization_results.json")
    assert bm_path.exists() and dt_path.exists() and gen_path.exists()

    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    assert "hybrid_operating_points_val20" in bm
    assert "calibration" in bm
    assert bm["resim_agreement"]["test_id_match_pct"] >= 99.0
    assert bm["resim_agreement"]["test_extrap_match_pct"] >= 99.0
    for op in bm["hybrid_operating_points_val20"].values():
        assert op["n_repeats"] >= 3
        assert op["end_to_end_speedup"]["mean"] > 0.0

    dt = json.loads(dt_path.read_text(encoding="utf-8"))
    assert len(dt["results"]) == 4

    gen = json.loads(gen_path.read_text(encoding="utf-8"))
    extrap_ns = {r["n_stones"] for r in gen["per_stone_count"] if r["n_stones"] >= 14}
    assert extrap_ns == {14, 15, 16, 17, 18, 19}
    assert len(gen["multi_seed_stability"]["seeds"]) == 3


def test_portable_browser_discovery_env_var_and_error(monkeypatch, tmp_path):
    fake_browser = tmp_path / "fake_chrome.exe"
    fake_browser.write_bytes(b"")
    monkeypatch.setenv("MAGLY_BROWSER_PATH", str(fake_browser))
    assert find_browser_executable() == fake_browser

    monkeypatch.setenv("MAGLY_BROWSER_PATH", str(tmp_path / "nonexistent_browser.exe"))
    with pytest.raises(FileNotFoundError):
        find_browser_executable()


def test_pdf_html_builder_and_generated_pdf_integrity():
    html = build_html()
    assert html.count("data:image/png;base64,") == 5
    assert "SO(2)" in html
    assert "O(2)" in html
    assert "E(2)-değişmez" not in html
    assert "simulate_system()" in html
    assert "Amdahl" in html

    assert PDF_PATH.exists(), f"Missing generated PDF: {PDF_PATH}"
    data = PDF_PATH.read_bytes()
    assert len(data) > 100_000
    assert data.startswith(b"%PDF-")
