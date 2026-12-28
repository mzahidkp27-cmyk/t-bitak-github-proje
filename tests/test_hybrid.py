from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.eval.hybrid as hybrid_mod
from src.eval.hybrid import (
    PlattCalibrator,
    calibration_metrics,
    compute_uncertain_mask,
    run_hybrid_inference,
)
from src.physics.config import load_config


class _DummyProbModel:
    """Minimal scikit-learn-like stub returning fixed probabilities."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float32)

    def predict_proba(self, _X: np.ndarray) -> np.ndarray:
        return np.column_stack([1.0 - self._probs, self._probs])


def _make_sample_batch(cfg):
    # Sample 0: well-separated safe pair; Sample 1: close attracting pair (explodes)
    pos = np.zeros((4, 20, 2), dtype=np.float32)
    theta = np.zeros((4, 20), dtype=np.float32)
    radii = np.zeros((4, 20), dtype=np.float32)
    n_stones = np.array([2, 2, 2, 2], dtype=np.int16)

    # Sample 0: safe (distance 0.08 > d_crit=0.042)
    pos[0, 0] = [-0.04, 0.0]
    pos[0, 1] = [0.04, 0.0]
    radii[0, :2] = cfg.magnet_radius

    # Sample 1: explodes (head-to-tail at 0.032 < d_crit)
    pos[1, 0] = [-0.016, 0.0]
    pos[1, 1] = [0.016, 0.0]
    radii[1, :2] = cfg.magnet_radius

    # Sample 2: safe
    pos[2, 0] = [-0.05, 0.0]
    pos[2, 1] = [0.05, 0.0]
    radii[2, :2] = cfg.magnet_radius

    # Sample 3: explodes
    pos[3, 0] = [-0.015, 0.0]
    pos[3, 1] = [0.015, 0.0]
    radii[3, :2] = cfg.magnet_radius

    return pos, theta, radii, n_stones


def test_hybrid_inference_signature_cannot_accept_labels():
    sig = inspect.signature(run_hybrid_inference)
    forbidden = {"y", "y_true", "labels", "exploded", "targets"}
    overlap = forbidden & set(sig.parameters.keys())
    assert len(overlap) == 0, f"Forbidden label parameters found: {overlap}"


def test_hybrid_actually_calls_simulate_system_on_uncertain_samples(monkeypatch):
    cfg = load_config()
    pos, theta, radii, n_stones = _make_sample_batch(cfg)
    # Threshold=0.70, margin=0.08 -> indices 1 (0.68) and 3 (0.72) are uncertain!
    # Intentionally set wrong base predictions on uncertain indices to verify physics overrides them.
    model = _DummyProbModel([0.05, 0.68, 0.95, 0.72])

    call_log = []
    real_sim = hybrid_mod.simulate_system

    def spy_sim(*args, **kwargs):
        res = real_sim(*args, **kwargs)
        call_log.append(bool(res.exploded))
        return res

    monkeypatch.setattr(hybrid_mod, "simulate_system", spy_sim)

    res = run_hybrid_inference(
        pos=pos,
        theta=theta,
        radii=radii,
        n_stones=n_stones,
        cfg=cfg,
        model_kind="lgbm",
        model=model,
        threshold=0.70,
        margin=0.08,
        uncertainty_mode="threshold_distance",
    )

    assert res.n_physics == 2
    assert len(call_log) == 2
    assert np.array_equal(res.uncertain_mask, np.array([False, True, False, True]))
    # Sample 0 stays model pred (0), Sample 1 overridden by real physics (1),
    # Sample 2 stays model pred (1), Sample 3 overridden by real physics (1)
    assert res.preds.tolist() == [0, 1, 1, 1]
    assert call_log == [True, True]
    assert res.physics_saved_pct == 50.0
    assert res.total_time_ms >= res.physics_time_ms >= 0.0


def test_uncertainty_centers_on_tuned_threshold_not_half():
    probs = np.array([0.50, 0.68, 0.715, 0.74, 0.90], dtype=np.float32)
    uncertain, preds, _ = compute_uncertain_mask(
        raw_probs=probs,
        threshold=0.715,
        margin=0.05,
        uncertainty_mode="threshold_distance",
    )
    # 0.50 must NOT be flagged uncertain when threshold is 0.715!
    assert uncertain.tolist() == [False, True, True, True, False]
    assert preds.tolist() == [0, 0, 1, 1, 1]


def test_zero_and_full_margin_boundary_behavior(monkeypatch):
    cfg = load_config()
    pos, theta, radii, n_stones = _make_sample_batch(cfg)
    model = _DummyProbModel([0.1, 0.4, 0.7, 0.9])

    calls = 0

    def fake_sim(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(exploded=False, timed_out=False)

    monkeypatch.setattr(hybrid_mod, "simulate_system", fake_sim)

    res0 = run_hybrid_inference(
        pos, theta, radii, n_stones, cfg, "lgbm", model, threshold=0.5, margin=0.0
    )
    assert res0.n_physics == 0
    assert calls == 0
    assert res0.physics_saved_pct == 100.0

    res1 = run_hybrid_inference(
        pos, theta, radii, n_stones, cfg, "lgbm", model, threshold=0.5, margin=1.0
    )
    assert res1.n_physics == 4
    assert calls == 4
    assert res1.physics_saved_pct == 0.0
    assert res1.preds.tolist() == [0, 0, 0, 0]


def test_platt_calibrator_fits_cleanly_and_outputs_valid_probs():
    rng = np.random.default_rng(123)
    raw = np.clip(rng.uniform(0.01, 0.99, size=400), 1e-4, 1 - 1e-4)
    y = (rng.random(400) < (raw ** 1.8)).astype(np.uint8)

    cal = PlattCalibrator().fit(raw, y)
    p_cal = cal.predict_proba(raw)
    assert p_cal.shape == raw.shape
    assert np.all(np.isfinite(p_cal))
    assert np.all((p_cal > 0.0) & (p_cal < 1.0))

    m_raw = calibration_metrics(y, raw)
    m_cal = calibration_metrics(y, p_cal)
    assert 0.0 <= m_raw["brier"] <= 1.0
    assert 0.0 <= m_cal["ece"] <= 1.0


def test_benchmark_file_has_no_label_leakage_assignment():
    eval_dir = Path(__file__).resolve().parents[1] / "src" / "eval"
    for py_file in eval_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "preds[uncertain] = y[uncertain]" not in src, f"Oracle leak found in {py_file}"
        assert "abs(probs - 0.5)" not in src, f"Hardcoded 0.5 uncertainty found in {py_file}"
