from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score

from src.models.features import extract_graph_tensors, extract_tabular_features
from src.physics.config import PhysicsConfig
from src.physics.engine import simulate_system


def _safe_logit(probs: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


class PlattCalibrator:
    """Logistic (Platt) probability calibrator fit strictly on validation predictions."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0e4, solver="lbfgs")
        self._is_fit = False

    def fit(self, val_probs: np.ndarray, y_val: np.ndarray) -> "PlattCalibrator":
        x = _safe_logit(val_probs).reshape(-1, 1)
        y = np.asarray(y_val, dtype=np.uint8)
        self._lr.fit(x, y)
        self._is_fit = True
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        if not self._is_fit:
            raise RuntimeError("PlattCalibrator must be fit on validation data before calling predict_proba.")
        x = _safe_logit(probs).reshape(-1, 1)
        return self._lr.predict_proba(x)[:, 1].astype(np.float32)


def calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    """Compute Brier score and Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(brier_score_loss(y, p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))

    return {
        "brier": round(brier, 5),
        "ece": round(float(ece), 5),
    }


def tune_f1_threshold(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Select binary classification threshold strictly on validation predictions."""
    y = np.asarray(y_val, dtype=np.uint8)
    best_t = 0.5
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 181):
        score = f1_score(y, (probs_val >= t).astype(np.uint8), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return best_t


def compute_uncertain_mask(
    raw_probs: np.ndarray,
    threshold: float,
    margin: float,
    uncertainty_mode: str = "threshold_distance",
    calibrator: Optional[PlattCalibrator] = None,
    cal_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (uncertain_mask, base_preds, used_probs) centered on the active decision threshold.

    Modes:
        - "threshold_distance": uncertainty = |raw_probs - threshold| < margin
        - "calibrated_prob":    uses Platt-calibrated probabilities and |p_cal - cal_threshold| < margin
    """
    p_raw = np.asarray(raw_probs, dtype=np.float32)

    if uncertainty_mode == "threshold_distance":
        used_probs = p_raw
        active_thresh = float(threshold)
    elif uncertainty_mode == "calibrated_prob":
        if calibrator is None:
            raise ValueError("uncertainty_mode='calibrated_prob' requires a fit PlattCalibrator.")
        used_probs = calibrator.predict_proba(p_raw)
        active_thresh = float(cal_threshold)
    else:
        raise ValueError(f"Unknown uncertainty_mode: {uncertainty_mode!r}")

    base_preds = (used_probs >= active_thresh).astype(np.uint8)
    if margin <= 0.0:
        uncertain = np.zeros(p_raw.shape[0], dtype=bool)
    else:
        uncertain = np.abs(used_probs - active_thresh) < float(margin)
    return uncertain, base_preds, used_probs


def select_margin_for_target_physics_rate(
    val_probs: np.ndarray,
    threshold: float,
    target_physics_frac: float,
    uncertainty_mode: str = "threshold_distance",
    calibrator: Optional[PlattCalibrator] = None,
    cal_threshold: float = 0.5,
) -> float:
    """Choose uncertainty margin strictly on validation predictions for a target physics fraction."""
    if target_physics_frac <= 0.0:
        return 0.0
    if target_physics_frac >= 1.0:
        return 1.0

    if uncertainty_mode == "calibrated_prob":
        if calibrator is None:
            raise ValueError("uncertainty_mode='calibrated_prob' requires a fit PlattCalibrator.")
        used = calibrator.predict_proba(val_probs)
        active_t = float(cal_threshold)
    elif uncertainty_mode == "threshold_distance":
        used = np.asarray(val_probs, dtype=np.float32)
        active_t = float(threshold)
    else:
        raise ValueError(f"Unknown uncertainty_mode: {uncertainty_mode!r}")

    dists = np.abs(used - active_t)
    return float(np.quantile(dists, target_physics_frac))


@dataclass
class HybridRunResult:
    """Outputs and exact stage-by-stage timings for one real hybrid inference pass."""

    preds: np.ndarray
    raw_probs: np.ndarray
    used_probs: np.ndarray
    uncertain_mask: np.ndarray
    n_total: int
    n_physics: int
    physics_saved_pct: float
    physics_timed_out: int
    feature_time_ms: float
    model_time_ms: float
    uncertainty_time_ms: float
    routing_time_ms: float
    physics_time_ms: float
    total_time_ms: float


def _sync_if_cuda(device: Optional[torch.device]) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize()


def run_hybrid_inference(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    cfg: PhysicsConfig,
    model_kind: str,
    model,
    threshold: float,
    margin: float,
    uncertainty_mode: str = "threshold_distance",
    calibrator: Optional[PlattCalibrator] = None,
    cal_threshold: float = 0.5,
    device: Optional[torch.device] = None,
    gnn_batch_size: int = 512,
) -> HybridRunResult:
    """Run leak-free end-to-end hybrid inference calling real simulate_system() on uncertain samples.

    Ground-truth test labels are strictly excluded from this function signature.
    """
    n_total = int(pos.shape[0])

    # Stage 1 & 2: Feature extraction + Model prediction
    if model_kind == "lgbm":
        t0 = time.perf_counter()
        X, _ = extract_tabular_features(pos, theta, radii, n_stones, cfg)
        feature_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        raw_probs = model.predict_proba(X)[:, 1].astype(np.float32)
        model_ms = (time.perf_counter() - t0) * 1000.0

    elif model_kind == "gnn":
        dev = device or next(model.parameters()).device
        model.eval()

        t0 = time.perf_counter()
        nf, ef, nm = extract_graph_tensors(pos, theta, radii, n_stones, cfg)
        feature_ms = (time.perf_counter() - t0) * 1000.0

        _sync_if_cuda(dev)
        t0 = time.perf_counter()
        raw_probs = np.zeros(n_total, dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n_total, gnn_batch_size):
                end = min(start + gnn_batch_size, n_total)
                t_nf = torch.from_numpy(nf[start:end]).to(dev, non_blocking=True)
                t_ef = torch.from_numpy(ef[start:end]).to(dev, non_blocking=True)
                t_nm = torch.from_numpy(nm[start:end]).to(dev, non_blocking=True)
                logits = model(t_nf, t_ef, t_nm)
                raw_probs[start:end] = torch.sigmoid(logits).cpu().numpy()
        _sync_if_cuda(dev)
        model_ms = (time.perf_counter() - t0) * 1000.0
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind!r}")

    # Stage 3: Uncertainty computation (calibration optional)
    t0 = time.perf_counter()
    uncertain_mask, preds, used_probs = compute_uncertain_mask(
        raw_probs=raw_probs,
        threshold=threshold,
        margin=margin,
        uncertainty_mode=uncertainty_mode,
        calibrator=calibrator,
        cal_threshold=cal_threshold,
    )
    uncertainty_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 4: Routing setup
    t0 = time.perf_counter()
    uncertain_indices = np.flatnonzero(uncertain_mask)
    n_physics = int(uncertain_indices.shape[0])
    # Copy active slices into contiguous float64 buffers outside the inner loop
    routed_items: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx in uncertain_indices:
        k = int(n_stones[idx])
        routed_items.append(
            (
                int(idx),
                np.ascontiguousarray(pos[idx, :k], dtype=np.float64),
                np.ascontiguousarray(theta[idx, :k], dtype=np.float64),
                np.ascontiguousarray(radii[idx, :k], dtype=np.float64),
            )
        )
    routing_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 5: Real physics fallback simulations
    physics_timed_out = 0
    t0 = time.perf_counter()
    for idx, p_i, th_i, r_i in routed_items:
        sim_res = simulate_system(p_i, th_i, cfg, radii=r_i, record_trajectory=False)
        preds[idx] = np.uint8(sim_res.exploded)
        if sim_res.timed_out:
            physics_timed_out += 1
    physics_ms = (time.perf_counter() - t0) * 1000.0

    total_ms = feature_ms + model_ms + uncertainty_ms + routing_ms + physics_ms
    saved_pct = 100.0 * (1.0 - (n_physics / max(n_total, 1)))

    return HybridRunResult(
        preds=preds,
        raw_probs=raw_probs,
        used_probs=used_probs,
        uncertain_mask=uncertain_mask,
        n_total=n_total,
        n_physics=n_physics,
        physics_saved_pct=float(saved_pct),
        physics_timed_out=physics_timed_out,
        feature_time_ms=float(feature_ms),
        model_time_ms=float(model_ms),
        uncertainty_time_ms=float(uncertainty_ms),
        routing_time_ms=float(routing_ms),
        physics_time_ms=float(physics_ms),
        total_time_ms=float(total_ms),
    )


def run_full_physics_split(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    cfg: PhysicsConfig,
) -> Tuple[np.ndarray, float, int]:
    """Run real simulate_system() on every sample of a split and return (preds, total_ms, timed_out)."""
    n_total = int(pos.shape[0])
    preds = np.zeros(n_total, dtype=np.uint8)
    timed_out = 0

    t0 = time.perf_counter()
    for i in range(n_total):
        k = int(n_stones[i])
        res = simulate_system(
            pos[i, :k],
            theta[i, :k],
            cfg,
            radii=radii[i, :k],
            record_trajectory=False,
        )
        preds[i] = np.uint8(res.exploded)
        if res.timed_out:
            timed_out += 1
    total_ms = (time.perf_counter() - t0) * 1000.0
    return preds, float(total_ms), timed_out


def classification_metrics_from_preds(y_true: np.ndarray, preds: np.ndarray) -> dict:
    y = np.asarray(y_true, dtype=np.uint8)
    p = np.asarray(preds, dtype=np.uint8)
    fp = int(np.sum((p == 1) & (y == 0)))
    tn = int(np.sum((p == 0) & (y == 0)))
    fn = int(np.sum((p == 0) & (y == 1)))
    tp = int(np.sum((p == 1) & (y == 1)))
    return {
        "acc": round(100.0 * float(accuracy_score(y, p)), 3),
        "f1": round(100.0 * float(f1_score(y, p, zero_division=0)), 3),
        "fpr": round(100.0 * fp / max(fp + tn, 1), 3),
        "fnr": round(100.0 * fn / max(fn + tp, 1), 3),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_hybrid_curve_real(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    y_true: np.ndarray,
    cfg: PhysicsConfig,
    model_kind: str,
    model,
    threshold: float,
    margins: np.ndarray,
    full_physics_mean_ms: float,
    uncertainty_mode: str = "threshold_distance",
    calibrator: Optional[PlattCalibrator] = None,
    cal_threshold: float = 0.5,
    device: Optional[torch.device] = None,
) -> List[dict]:
    """Sweep uncertainty margins calling real simulate_system() at every point (zero label leakage)."""
    curve: List[dict] = []
    for m in margins:
        res = run_hybrid_inference(
            pos=pos,
            theta=theta,
            radii=radii,
            n_stones=n_stones,
            cfg=cfg,
            model_kind=model_kind,
            model=model,
            threshold=threshold,
            margin=float(m),
            uncertainty_mode=uncertainty_mode,
            calibrator=calibrator,
            cal_threshold=cal_threshold,
            device=device,
        )
        metrics = classification_metrics_from_preds(y_true, res.preds)
        speedup = full_physics_mean_ms / max(res.total_time_ms, 1.0e-9)
        curve.append(
            {
                "margin": round(float(m), 5),
                "acc": metrics["acc"],
                "f1": metrics["f1"],
                "fpr": metrics["fpr"],
                "fnr": metrics["fnr"],
                "n_physics": res.n_physics,
                "n_total": res.n_total,
                "physics_saved_pct": round(res.physics_saved_pct, 2),
                "physics_timed_out": res.physics_timed_out,
                "feature_time_ms": round(res.feature_time_ms, 2),
                "model_time_ms": round(res.model_time_ms, 2),
                "uncertainty_time_ms": round(res.uncertainty_time_ms, 3),
                "routing_time_ms": round(res.routing_time_ms, 2),
                "physics_time_ms": round(res.physics_time_ms, 2),
                "total_time_ms": round(res.total_time_ms, 2),
                "end_to_end_speedup": round(float(speedup), 3),
            }
        )
    return curve


def _mean_std(vals: List[float], digits: int = 2) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), digits),
    }


def benchmark_hybrid_operating_point(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    y_true: np.ndarray,
    cfg: PhysicsConfig,
    model_kind: str,
    model,
    threshold: float,
    margin: float,
    full_physics_times_ms: List[float],
    uncertainty_mode: str = "threshold_distance",
    calibrator: Optional[PlattCalibrator] = None,
    cal_threshold: float = 0.5,
    device: Optional[torch.device] = None,
    n_repeats: int = 5,
) -> dict:
    """Measure repeated end-to-end stage timings (mean ± std) for a real hybrid operating point."""
    full_phys_mean = float(np.mean(full_physics_times_ms))

    # One un-timed warmup call to stabilize CPU caches / CUDA kernels
    _ = run_hybrid_inference(
        pos=pos[:64],
        theta=theta[:64],
        radii=radii[:64],
        n_stones=n_stones[:64],
        cfg=cfg,
        model_kind=model_kind,
        model=model,
        threshold=threshold,
        margin=margin,
        uncertainty_mode=uncertainty_mode,
        calibrator=calibrator,
        cal_threshold=cal_threshold,
        device=device,
    )

    feat_t, mod_t, unc_t, rte_t, phys_t, tot_t, speedups = [], [], [], [], [], [], []
    last_res: Optional[HybridRunResult] = None

    for _ in range(n_repeats):
        res = run_hybrid_inference(
            pos=pos,
            theta=theta,
            radii=radii,
            n_stones=n_stones,
            cfg=cfg,
            model_kind=model_kind,
            model=model,
            threshold=threshold,
            margin=margin,
            uncertainty_mode=uncertainty_mode,
            calibrator=calibrator,
            cal_threshold=cal_threshold,
            device=device,
        )
        feat_t.append(res.feature_time_ms)
        mod_t.append(res.model_time_ms)
        unc_t.append(res.uncertainty_time_ms)
        rte_t.append(res.routing_time_ms)
        phys_t.append(res.physics_time_ms)
        tot_t.append(res.total_time_ms)
        speedups.append(full_phys_mean / max(res.total_time_ms, 1.0e-9))
        last_res = res

    assert last_res is not None
    metrics = classification_metrics_from_preds(y_true, last_res.preds)

    return {
        "model_kind": model_kind,
        "uncertainty_mode": uncertainty_mode,
        "margin": round(float(margin), 5),
        "active_threshold": round(float(cal_threshold if uncertainty_mode == "calibrated_prob" else threshold), 4),
        "n_repeats": n_repeats,
        "n_total": last_res.n_total,
        "n_physics": last_res.n_physics,
        "physics_timed_out": last_res.physics_timed_out,
        "physics_saved_pct": round(last_res.physics_saved_pct, 2),
        "metrics": metrics,
        "timings_ms": {
            "feature_time_ms": _mean_std(feat_t, 2),
            "model_time_ms": _mean_std(mod_t, 2),
            "uncertainty_time_ms": _mean_std(unc_t, 3),
            "routing_time_ms": _mean_std(rte_t, 2),
            "physics_time_ms": _mean_std(phys_t, 2),
            "total_time_ms": _mean_std(tot_t, 2),
            "full_physics_time_ms": _mean_std(full_physics_times_ms, 2),
        },
        "end_to_end_speedup": _mean_std(speedups, 3),
    }
