from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
import numpy as np
try:
    import torch
except ImportError as exc:  # pragma: no cover - actionable install message
    raise ImportError(
        "src.eval.benchmark requires PyTorch for GNN evaluation.\n"
        "Install CPU build: pip install -r requirements.txt\n"
        "Install CUDA 12.4 build: pip install -r requirements-core.txt && "
        "pip install torch --index-url https://download.pytorch.org/whl/cu124"
    ) from exc
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

from src.eval.hybrid import (
    PlattCalibrator,
    benchmark_hybrid_operating_point,
    calibration_metrics,
    evaluate_hybrid_curve_real,
    run_full_physics_split,
    select_margin_for_target_physics_rate,
    tune_f1_threshold,
)
from src.models.features import MAX_N, extract_tabular_features, warmup_feature_kernels
from src.models.gnn_model import load_trained_gnn, predict_gnn_probs
from src.physics.config import PhysicsConfig, load_config
from src.physics.engine import generate_stable_board, simulate_system, warmup_engine

DATA_DIR = Path("outputs/datasets")
MODELS_DIR = Path("outputs/models")
OUT_DIR = Path("outputs/benchmark")


def _compute_metrics(y: np.ndarray, scores: np.ndarray, thresh: float) -> dict:
    preds = (scores >= thresh).astype(np.uint8)
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tp = int(np.sum((preds == 1) & (y == 1)))
    return {
        "acc": round(100.0 * float(accuracy_score(y, preds)), 2),
        "f1": round(100.0 * float(f1_score(y, preds, zero_division=0)), 2),
        "auc": round(100.0 * float(roc_auc_score(y, scores)), 2),
        "fpr": round(100.0 * fp / max(fp + tn, 1), 2),
        "fnr": round(100.0 * fn / max(fn + tp, 1), 2),
    }


def _draw_magnet(ax: plt.Axes, x: float, y: float, theta: float, r_cm: float) -> None:
    deg = math.degrees(theta)
    ax.add_patch(Wedge((x, y), r_cm, deg - 90.0, deg + 90.0, facecolor="#e11d48", edgecolor="none", zorder=4))
    ax.add_patch(Wedge((x, y), r_cm, deg + 90.0, deg + 270.0, facecolor="#2563eb", edgecolor="none", zorder=4))
    ax.add_patch(Circle((x, y), r_cm, facecolor="none", edgecolor="#0f172a", linewidth=1.2, zorder=5))


def _run_heatmap_benchmark(
    cfg: PhysicsConfig,
    lgbm_model,
    gnn_model,
    device: torch.device,
    n_stones: int = 12,
    grid_size: int = 55,
    n_orientations: int = 4,
    seed: int = 777,
) -> Tuple[dict, dict]:
    """Compare full physics vs LightGBM vs PyTorch GNN on a high-res 12-stone MAGLY risk map."""
    rng = np.random.default_rng(seed)
    board_pos, board_theta, board_radii = generate_stable_board(
        n_stones, cfg, rng, heterogeneous=True
    )
    cand_r = cfg.magnet_radius
    r_eff = (cfg.arena_radius - cand_r) * 0.99
    xs = np.linspace(-r_eff, r_eff, grid_size)
    ys = np.linspace(-r_eff, r_eff, grid_size)
    angles = np.linspace(0.0, 2.0 * math.pi, n_orientations, endpoint=False)
    min_seps2 = (1.03 * (board_radii + cand_r)) ** 2

    valid_cells: List[Tuple[int, int, float, float]] = []
    overlap_cells: List[Tuple[int, int]] = []
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            if x * x + y * y > r_eff * r_eff:
                continue
            dx = board_pos[:, 0] - x
            dy = board_pos[:, 1] - y
            if np.any(dx * dx + dy * dy <= min_seps2):
                overlap_cells.append((iy, ix))
            else:
                valid_cells.append((iy, ix, float(x), float(y)))

    n_valid_cells = len(valid_cells)
    n_tot_eval = n_valid_cells * n_orientations
    n_tot_stones = n_stones + 1

    # 1) Ground-truth Numba Physics Simulator
    gt_map = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
    for iy, ix in overlap_cells:
        gt_map[iy, ix] = 1.0

    cand_pos_1 = np.zeros((n_tot_stones, 2), dtype=np.float64)
    cand_th_1 = np.zeros(n_tot_stones, dtype=np.float64)
    cand_rd_1 = np.zeros(n_tot_stones, dtype=np.float64)
    cand_pos_1[:n_stones] = board_pos
    cand_th_1[:n_stones] = board_theta
    cand_rd_1[:n_stones] = board_radii
    cand_rd_1[n_stones] = cand_r

    t0 = time.perf_counter()
    for iy, ix, x, y in valid_cells:
        cand_pos_1[n_stones, 0] = x
        cand_pos_1[n_stones, 1] = y
        hits = 0
        for ang in angles:
            cand_th_1[n_stones] = ang
            res = simulate_system(
                cand_pos_1, cand_th_1, cfg, radii=cand_rd_1, record_trajectory=False
            )
            hits += int(res.exploded)
        gt_map[iy, ix] = hits / float(n_orientations)
    phys_ms = (time.perf_counter() - t0) * 1000.0

    batch_pos = np.zeros((n_tot_eval, MAX_N, 2), dtype=np.float32)
    batch_th = np.zeros((n_tot_eval, MAX_N), dtype=np.float32)
    batch_rd = np.zeros((n_tot_eval, MAX_N), dtype=np.float32)
    batch_ns = np.full(n_tot_eval, n_tot_stones, dtype=np.int16)

    batch_pos[:, :n_stones, :] = board_pos.astype(np.float32)
    batch_th[:, :n_stones] = board_theta.astype(np.float32)
    batch_rd[:, :n_stones] = board_radii.astype(np.float32)
    batch_rd[:, n_stones] = cand_r

    xy_arr = np.array([[c[2], c[3]] for c in valid_cells], dtype=np.float32)
    batch_pos[:, n_stones, :] = np.repeat(xy_arr, n_orientations, axis=0)
    batch_th[:, n_stones] = np.tile(angles.astype(np.float32), n_valid_cells)

    # 2) LightGBM end-to-end timing (feature extraction + predict_proba)
    t0 = time.perf_counter()
    X_grid, _ = extract_tabular_features(batch_pos, batch_th, batch_rd, batch_ns, cfg)
    p_lgbm = lgbm_model.predict_proba(X_grid)[:, 1].astype(np.float32)
    lgbm_ms = (time.perf_counter() - t0) * 1000.0

    lgbm_map = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
    for iy, ix in overlap_cells:
        lgbm_map[iy, ix] = 1.0
    p_lgbm_cell = p_lgbm.reshape(n_valid_cells, n_orientations).mean(axis=1)
    for k, (iy, ix, _x, _y) in enumerate(valid_cells):
        lgbm_map[iy, ix] = p_lgbm_cell[k]

    # 3) PyTorch GNN end-to-end timing (warm up GPU once, then measure graph build + GPU forward)
    _ = predict_gnn_probs(batch_pos[:64], batch_th[:64], batch_rd[:64], batch_ns[:64], gnn_model, cfg, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    p_gnn = predict_gnn_probs(batch_pos, batch_th, batch_rd, batch_ns, gnn_model, cfg, device, batch_size=512)
    if device.type == "cuda":
        torch.cuda.synchronize()
    gnn_ms = (time.perf_counter() - t0) * 1000.0

    gnn_map = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
    for iy, ix in overlap_cells:
        gnn_map[iy, ix] = 1.0
    p_gnn_cell = p_gnn.reshape(n_valid_cells, n_orientations).mean(axis=1)
    for k, (iy, ix, _x, _y) in enumerate(valid_cells):
        gnn_map[iy, ix] = p_gnn_cell[k]

    gt_cells = np.array([gt_map[iy, ix] for iy, ix, _, _ in valid_cells], dtype=np.float32)
    lgbm_mae = float(np.mean(np.abs(p_lgbm_cell - gt_cells)))
    gnn_mae = float(np.mean(np.abs(p_gnn_cell - gt_cells)))

    stats = {
        "n_stones": n_stones,
        "grid_size": grid_size,
        "n_orientations": n_orientations,
        "n_valid_cells": n_valid_cells,
        "n_total_evals": n_tot_eval,
        "physics_ms": round(phys_ms, 2),
        "lgbm_total_ms": round(lgbm_ms, 2),
        "lgbm_speedup": round(phys_ms / max(lgbm_ms, 1.0e-6), 2),
        "lgbm_mae": round(lgbm_mae, 4),
        "gnn_total_ms": round(gnn_ms, 2),
        "gnn_speedup": round(phys_ms / max(gnn_ms, 1.0e-6), 2),
        "gnn_mae": round(gnn_mae, 4),
    }
    maps = {
        "board_pos": board_pos,
        "board_theta": board_theta,
        "board_radii": board_radii,
        "r_eff": r_eff,
        "gt_map": gt_map,
        "lgbm_map": lgbm_map,
        "gnn_map": gnn_map,
        "err_map": np.abs(gnn_map - gt_map),
    }
    return stats, maps


def _plot_model_comparison(
    all_metrics: dict,
    y_ex: np.ndarray,
    ex_scores: Dict[str, np.ndarray],
    hyb_curves: dict,
    out_path: Path,
) -> None:
    models_order = ["Baseline-Dist", "Baseline-t0", "RandomForest", "XGBoost", "LightGBM", "PyTorch GNN"]
    short_labels = ["Mesafe\nEşiği", "Statik\nt=0", "Random\nForest", "XGBoost", "LightGBM", "PyTorch\nGNN"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3), dpi=140)

    # Panel 1: F1 Score across test_id, test_extrap, hard_moved
    ax = axes[0]
    x = np.arange(len(models_order))
    w = 0.26
    f1_id = [all_metrics[m]["test_id"]["f1"] for m in models_order]
    f1_ex = [all_metrics[m]["test_extrap"]["f1"] for m in models_order]
    acc_hd = [all_metrics[m]["hard_moved"]["acc"] for m in models_order]

    ax.bar(x - w, f1_id, width=w, color="#2563eb", label="test_id F1 (4-13 taş)")
    ax.bar(x, f1_ex, width=w, color="#7c3aed", label="test_extrap F1 (14-19 taş)")
    ax.bar(x + w, acc_hd, width=w, color="#dc2626", label="Zor Alt Küme Acc (Kayan)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.3)
    ax.set_ylim(50, 102)
    ax.set_ylabel("Skor (%)")
    ax.set_title("1) Model Başarımı (ID, Ekstrapolasyon & Zor Küme)", fontweight="bold", fontsize=10.0)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 2: ROC Curves on unseen crowded boards (test_extrap)
    ax2 = axes[1]
    palette = {
        "Baseline-Dist": ("#64748b", ":"),
        "Baseline-t0": ("#ef4444", "--"),
        "RandomForest": ("#f59e0b", "-."),
        "XGBoost": ("#10b981", "-"),
        "LightGBM": ("#0ea5e9", "-"),
        "PyTorch GNN": ("#7c3aed", "-"),
    }
    for m in models_order:
        fpr, tpr, _ = roc_curve(y_ex, ex_scores[m])
        auc = all_metrics[m]["test_extrap"]["auc"]
        col, ls = palette[m]
        lw = 2.4 if m == "PyTorch GNN" else 1.7
        ax2.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{m} (AUC={auc:.1f}%)")
    ax2.plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.0)
    ax2.set_xlim(0.0, 0.45)
    ax2.set_ylim(0.55, 1.01)
    ax2.set_xlabel("Yanlış Alarm Oranı (FPR)")
    ax2.set_ylabel("Doğru Tespit Oranı (TPR)")
    ax2.set_title("2) ROC Eğrisi — Kalabalık Tahtalar (14-19 Taş)", fontweight="bold", fontsize=10.0)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax2.grid(True, linestyle=":", alpha=0.4)

    # Panel 3: REAL Hybrid Curves (simulated via actual simulate_system(), Platt-calibrated threshold)
    ax3 = axes[2]
    ax3.plot(
        [p["physics_saved_pct"] for p in hyb_curves["lgbm_calibrated_test_id"]],
        [p["acc"] for p in hyb_curves["lgbm_calibrated_test_id"]],
        color="#059669", linewidth=2.2, label="LightGBM+Fizik (ID, kalibre)",
    )
    ax3.plot(
        [p["physics_saved_pct"] for p in hyb_curves["lgbm_calibrated_test_extrap"]],
        [p["acc"] for p in hyb_curves["lgbm_calibrated_test_extrap"]],
        color="#059669", linewidth=2.0, linestyle="--", label="LightGBM+Fizik (Extrap, kalibre)",
    )
    ax3.plot(
        [p["physics_saved_pct"] for p in hyb_curves["gnn_calibrated_test_id"]],
        [p["acc"] for p in hyb_curves["gnn_calibrated_test_id"]],
        color="#7c3aed", linewidth=2.2, label="GNN+Fizik (ID, kalibre)",
    )
    ax3.plot(
        [p["physics_saved_pct"] for p in hyb_curves["gnn_calibrated_test_extrap"]],
        [p["acc"] for p in hyb_curves["gnn_calibrated_test_extrap"]],
        color="#7c3aed", linewidth=2.0, linestyle="--", label="GNN+Fizik (Extrap, kalibre)",
    )
    ax3.set_xlabel("Atlanan Gerçek Fizik Simülasyonu (%)  →  Daha Hızlı")
    ax3.set_ylabel("Gerçek Hibrit Doğruluk (%)")
    ax3.set_ylim(95.0, 100.2)
    ax3.set_title("3) Gerçek Hibrit (Fizik Fallback) Eğrisi", fontweight="bold", fontsize=10.0)
    ax3.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    ax3.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        "TÜBİTAK 2204-A — MAGLY Vekil Model Kıyaslama ve Gerçek Hibrit Analiz (P0 Doğrulandı)",
        fontsize=12.2, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_heatmap_comparison(
    cfg: PhysicsConfig,
    hm_stats: dict,
    maps: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.9), dpi=140)
    r_eff_cm = maps["r_eff"] * 100.0
    extent = [-r_eff_cm, r_eff_cm, -r_eff_cm, r_eff_cm]

    panels = [
        (
            f"1) Gerçek Fizik (Numba)\n{hm_stats['physics_ms']:.0f} ms  ({hm_stats['n_total_evals']:,} sim)",
            maps["gt_map"], "RdYlGn_r", 0.0, 1.0,
        ),
        (
            f"2) LightGBM Vekil Model\n{hm_stats['lgbm_total_ms']:.0f} ms ({hm_stats['lgbm_speedup']:.1f}×) | MAE={hm_stats['lgbm_mae']:.3f}",
            maps["lgbm_map"], "RdYlGn_r", 0.0, 1.0,
        ),
        (
            f"3) PyTorch GNN (RTX 3050)\n{hm_stats['gnn_total_ms']:.0f} ms ({hm_stats['gnn_speedup']:.1f}×) | MAE={hm_stats['gnn_mae']:.3f}",
            maps["gnn_map"], "RdYlGn_r", 0.0, 1.0,
        ),
        (
            f"4) Mutlak Hata |GNN - Fizik|\nOrtalama Hata: {hm_stats['gnn_mae']*100:.1f}%",
            maps["err_map"], "magma", 0.0, 0.5,
        ),
    ]

    board_pos = maps["board_pos"]
    board_theta = maps["board_theta"]
    board_radii = maps["board_radii"]

    for ax, (title, mat, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(
            mat, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest"
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.025)
        cbar.ax.tick_params(labelsize=7.5)
        ax.add_patch(
            Circle((0.0, 0.0), cfg.arena_radius * 100.0, facecolor="none", edgecolor="#0f172a", lw=1.4, ls="--")
        )
        for i in range(board_pos.shape[0]):
            _draw_magnet(
                ax,
                float(board_pos[i, 0] * 100.0),
                float(board_pos[i, 1] * 100.0),
                float(board_theta[i]),
                float(board_radii[i] * 100.0),
            )
        ax.set_xlim(-cfg.arena_radius * 104.0, cfg.arena_radius * 104.0)
        ax.set_ylim(-cfg.arena_radius * 104.0, cfg.arena_radius * 104.0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (cm)", fontsize=8.5)
        ax.set_ylabel("y (cm)", fontsize=8.5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")

    fig.suptitle(
        f"Yüksek Çözünürlüklü Risk Isı Haritası Kıyaslaması ({hm_stats['n_stones']} Farklı Boyutlu Taş, "
        f"{hm_stats['grid_size']}×{hm_stats['grid_size']} Izgara × {hm_stats['n_orientations']} Yönelim)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    warmup_engine(cfg)
    warmup_feature_kernels(cfg)

    d_val = np.load(DATA_DIR / "val.npz")
    d_id = np.load(DATA_DIR / "test_id.npz")
    d_ex = np.load(DATA_DIR / "test_extrap.npz")

    y_val = d_val["exploded"].astype(np.uint8)
    y_id = d_id["exploded"].astype(np.uint8)
    y_ex = d_ex["exploded"].astype(np.uint8)
    moved_id = d_id["any_moved"].astype(bool)
    moved_ex = d_ex["any_moved"].astype(bool)
    y_hard = np.concatenate([y_id[moved_id], y_ex[moved_ex]])

    tab_preds = np.load(MODELS_DIR / "tabular_preds.npz")
    gnn_preds = np.load(MODELS_DIR / "gnn_preds.npz")
    with open(MODELS_DIR / "tabular_results.json", "r", encoding="utf-8") as f:
        tab_meta = json.load(f)
    with open(MODELS_DIR / "gnn_results.json", "r", encoding="utf-8") as f:
        gnn_meta = json.load(f)

    thresholds = dict(tab_meta["thresholds"])
    thresholds["PyTorch GNN"] = float(gnn_meta["threshold"])

    model_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in ("Baseline-Dist", "Baseline-t0", "RandomForest", "XGBoost", "LightGBM"):
        model_scores[name] = (tab_preds[f"{name}_test_id"], tab_preds[f"{name}_test_extrap"])
    model_scores["PyTorch GNN"] = (gnn_preds["test_id"], gnn_preds["test_extrap"])

    all_metrics: Dict[str, dict] = {}
    for name, (sc_id, sc_ex) in model_scores.items():
        th = thresholds[name]
        sc_hard = np.concatenate([sc_id[moved_id], sc_ex[moved_ex]])
        all_metrics[name] = {
            "threshold": round(th, 4),
            "test_id": _compute_metrics(y_id, sc_id, th),
            "test_extrap": _compute_metrics(y_ex, sc_ex, th),
            "hard_moved": _compute_metrics(y_hard, sc_hard, th),
        }

    # --- P0 #2: Fit Platt calibrators STRICTLY on validation predictions ---
    lgbm_val_p = tab_preds["LightGBM_val"]
    gnn_val_p = gnn_preds["val"]

    lgbm_cal = PlattCalibrator().fit(lgbm_val_p, y_val)
    lgbm_cal_th = tune_f1_threshold(y_val, lgbm_cal.predict_proba(lgbm_val_p))

    gnn_cal = PlattCalibrator().fit(gnn_val_p, y_val)
    gnn_cal_th = tune_f1_threshold(y_val, gnn_cal.predict_proba(gnn_val_p))

    calibration_summary = {
        "LightGBM": {
            "raw_threshold_val": round(float(thresholds["LightGBM"]), 4),
            "cal_threshold_val": round(float(lgbm_cal_th), 4),
            "val_raw": calibration_metrics(y_val, lgbm_val_p),
            "val_cal": calibration_metrics(y_val, lgbm_cal.predict_proba(lgbm_val_p)),
            "test_id_raw": calibration_metrics(y_id, model_scores["LightGBM"][0]),
            "test_id_cal": calibration_metrics(y_id, lgbm_cal.predict_proba(model_scores["LightGBM"][0])),
            "test_extrap_raw": calibration_metrics(y_ex, model_scores["LightGBM"][1]),
            "test_extrap_cal": calibration_metrics(y_ex, lgbm_cal.predict_proba(model_scores["LightGBM"][1])),
        },
        "PyTorch GNN": {
            "raw_threshold_val": round(float(thresholds["PyTorch GNN"]), 4),
            "cal_threshold_val": round(float(gnn_cal_th), 4),
            "val_raw": calibration_metrics(y_val, gnn_val_p),
            "val_cal": calibration_metrics(y_val, gnn_cal.predict_proba(gnn_val_p)),
            "test_id_raw": calibration_metrics(y_id, model_scores["PyTorch GNN"][0]),
            "test_id_cal": calibration_metrics(y_id, gnn_cal.predict_proba(model_scores["PyTorch GNN"][0])),
            "test_extrap_raw": calibration_metrics(y_ex, model_scores["PyTorch GNN"][1]),
            "test_extrap_cal": calibration_metrics(y_ex, gnn_cal.predict_proba(model_scores["PyTorch GNN"][1])),
        },
    }

    # --- P0 #1 & #3: Real Full-Physics Baseline Timing + float32 Re-Simulation Agreement ---
    print("Measuring full real physics baseline (3 repeats per split)...")
    full_phys_id_times: List[float] = []
    full_phys_ex_times: List[float] = []
    phys_preds_id = None
    phys_preds_ex = None
    to_id = 0
    to_ex = 0

    for _ in range(3):
        phys_preds_id, t_id_ms, to_id = run_full_physics_split(
            d_id["pos"], d_id["theta"], d_id["radii"], d_id["n_stones"], cfg
        )
        full_phys_id_times.append(t_id_ms)
        phys_preds_ex, t_ex_ms, to_ex = run_full_physics_split(
            d_ex["pos"], d_ex["theta"], d_ex["radii"], d_ex["n_stones"], cfg
        )
        full_phys_ex_times.append(t_ex_ms)

    assert phys_preds_id is not None and phys_preds_ex is not None
    resim_agreement = {
        "test_id_match_pct": round(100.0 * float(np.mean(phys_preds_id == y_id)), 4),
        "test_id_mismatches": int(np.sum(phys_preds_id != y_id)),
        "test_id_timed_out": int(to_id),
        "test_extrap_match_pct": round(100.0 * float(np.mean(phys_preds_ex == y_ex)), 4),
        "test_extrap_mismatches": int(np.sum(phys_preds_ex != y_ex)),
        "test_extrap_timed_out": int(to_ex),
    }
    print(
        f"float32 re-sim agreement vs stored labels: "
        f"test_id={resim_agreement['test_id_match_pct']:.3f}% ({resim_agreement['test_id_mismatches']} diff), "
        f"test_extrap={resim_agreement['test_extrap_match_pct']:.3f}% ({resim_agreement['test_extrap_mismatches']} diff)"
    )

    # Load actual models for real end-to-end inference timing
    lgbm_model = joblib.load(MODELS_DIR / "lightgbm.joblib")
    gnn_model, device, _gnn_th = load_trained_gnn()

    # Warm up GNN CUDA once
    _ = predict_gnn_probs(d_id["pos"][:64], d_id["theta"][:64], d_id["radii"][:64], d_id["n_stones"][:64], gnn_model, cfg, device)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- Real Hybrid Curves (margin sweep using validation quantiles from 0% to 100% fallback) ---
    target_fracs = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.70, 1.0]
    print("Running REAL hybrid fallback sweeps (calling simulate_system() on uncertain samples)...")

    hyb_curves: Dict[str, List[dict]] = {}
    configs_sweep = [
        ("lgbm_thresh", "lgbm", lgbm_model, thresholds["LightGBM"], None, 0.5, "threshold_distance", lgbm_val_p),
        ("lgbm_calibrated", "lgbm", lgbm_model, thresholds["LightGBM"], lgbm_cal, lgbm_cal_th, "calibrated_prob", lgbm_val_p),
        ("gnn_thresh", "gnn", gnn_model, thresholds["PyTorch GNN"], None, 0.5, "threshold_distance", gnn_val_p),
        ("gnn_calibrated", "gnn", gnn_model, thresholds["PyTorch GNN"], gnn_cal, gnn_cal_th, "calibrated_prob", gnn_val_p),
    ]

    for key, m_kind, model, th, cal, cal_th, mode, val_p in configs_sweep:
        margins = np.array(
            [select_margin_for_target_physics_rate(val_p, th, f, mode, cal, cal_th) for f in target_fracs],
            dtype=np.float64,
        )
        hyb_curves[f"{key}_test_id"] = evaluate_hybrid_curve_real(
            d_id["pos"], d_id["theta"], d_id["radii"], d_id["n_stones"], y_id, cfg,
            m_kind, model, th, margins, float(np.mean(full_phys_id_times)),
            uncertainty_mode=mode, calibrator=cal, cal_threshold=cal_th, device=device,
        )
        hyb_curves[f"{key}_test_extrap"] = evaluate_hybrid_curve_real(
            d_ex["pos"], d_ex["theta"], d_ex["radii"], d_ex["n_stones"], y_ex, cfg,
            m_kind, model, th, margins, float(np.mean(full_phys_ex_times)),
            uncertainty_mode=mode, calibrator=cal, cal_threshold=cal_th, device=device,
        )

    # --- P0 #3: Repeated End-to-End Timing Breakdown at Val-Selected ~20% Fallback Operating Point ---
    print("Running 5-repeat end-to-end hybrid timing benchmark (val-selected 20% fallback margin)...")
    operating_points: Dict[str, dict] = {}
    for key, m_kind, model, th, cal, cal_th, mode, val_p in configs_sweep:
        op_margin = select_margin_for_target_physics_rate(val_p, th, 0.20, mode, cal, cal_th)
        operating_points[f"{key}_test_id"] = benchmark_hybrid_operating_point(
            d_id["pos"], d_id["theta"], d_id["radii"], d_id["n_stones"], y_id, cfg,
            m_kind, model, th, op_margin, full_phys_id_times,
            uncertainty_mode=mode, calibrator=cal, cal_threshold=cal_th, device=device, n_repeats=5,
        )
        operating_points[f"{key}_test_extrap"] = benchmark_hybrid_operating_point(
            d_ex["pos"], d_ex["theta"], d_ex["radii"], d_ex["n_stones"], y_ex, cfg,
            m_kind, model, th, op_margin, full_phys_ex_times,
            uncertainty_mode=mode, calibrator=cal, cal_threshold=cal_th, device=device, n_repeats=5,
        )

    # High-res heatmap speedup benchmark
    print(f"Running high-res 55x55x4 heatmap speedup benchmark (GNN on {device})...")
    hm_stats, maps = _run_heatmap_benchmark(cfg, lgbm_model, gnn_model, device)

    # Save updated plots
    ex_scores_map = {name: model_scores[name][1] for name in model_scores}
    _plot_model_comparison(
        all_metrics, y_ex, ex_scores_map, hyb_curves, OUT_DIR / "model_comparison.png"
    )
    _plot_heatmap_comparison(cfg, hm_stats, maps, OUT_DIR / "ai_vs_physics_heatmap.png")

    summary = {
        "metrics": all_metrics,
        "hard_subset_size": int(y_hard.shape[0]),
        "hard_subset_exploded_pct": round(100.0 * float(np.mean(y_hard)), 2),
        "calibration": calibration_summary,
        "resim_agreement": resim_agreement,
        "hybrid_curves_real": hyb_curves,
        "hybrid_operating_points_val20": operating_points,
        "heatmap_benchmark": hm_stats,
    }
    with open(OUT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Unified Model Table (Standalone Surrogates) ===")
    header = (
        f"{'Model':15s} | {'ID Acc':>6s} | {'ID F1':>6s} | {'ID AUC':>6s} | "
        f"{'EX Acc':>6s} | {'EX F1':>6s} | {'EX AUC':>6s} | {'EX FPR':>6s} | {'Hard Acc':>8s}"
    )
    print(header)
    print("-" * len(header))
    for name in ("Baseline-Dist", "Baseline-t0", "RandomForest", "XGBoost", "LightGBM", "PyTorch GNN"):
        mi = all_metrics[name]["test_id"]
        me = all_metrics[name]["test_extrap"]
        mh = all_metrics[name]["hard_moved"]
        print(
            f"{name:15s} | {mi['acc']:5.2f}% | {mi['f1']:5.2f}% | {mi['auc']:5.2f}% | "
            f"{me['acc']:5.2f}% | {me['f1']:5.2f}% | {me['auc']:5.2f}% | {me['fpr']:5.2f}% | "
            f"{mh['acc']:7.2f}%"
        )

    print("\n=== Platt Calibration (Fit Strictly on val) ===")
    for name in ("LightGBM", "PyTorch GNN"):
        c = calibration_summary[name]
        print(
            f"  {name:12s} | th: {c['raw_threshold_val']:.3f} -> {c['cal_threshold_val']:.3f} | "
            f"ID ECE: {c['test_id_raw']['ece']:.4f}->{c['test_id_cal']['ece']:.4f} | "
            f"EX ECE: {c['test_extrap_raw']['ece']:.4f}->{c['test_extrap_cal']['ece']:.4f}"
        )

    print("\n=== REAL Hybrid Operating Points (val-selected 20% fallback margin, 5 repeats) ===")
    h_hdr = (
        f"{'Config':28s} | {'Acc':>6s} | {'FPR':>5s} | {'Skip%':>6s} | "
        f"{'Feat ms':>7s} | {'Mod ms':>7s} | {'Unc ms':>6s} | {'Rte ms':>6s} | {'Phys ms':>8s} | {'Tot ms':>8s} | {'Speedup':>9s}"
    )
    print(h_hdr)
    print("-" * len(h_hdr))
    for k, op in operating_points.items():
        t = op["timings_ms"]
        m = op["metrics"]
        sp = op["end_to_end_speedup"]
        print(
            f"{k:28s} | {m['acc']:5.2f}% | {m['fpr']:4.2f}% | {op['physics_saved_pct']:5.1f}% | "
            f"{t['feature_time_ms']['mean']:7.1f} | {t['model_time_ms']['mean']:7.1f} | "
            f"{t['uncertainty_time_ms']['mean']:6.2f} | {t['routing_time_ms']['mean']:6.1f} | "
            f"{t['physics_time_ms']['mean']:8.1f} | {t['total_time_ms']['mean']:8.1f} | "
            f"{sp['mean']:5.2f}±{sp['std']:.2f}x"
        )

    print(f"\n=== High-Res Heatmap Speedup ({hm_stats['n_stones']} stones, {hm_stats['n_total_evals']:,} evals) ===")
    print(f"  Numba Physics : {hm_stats['physics_ms']:7.1f} ms")
    print(f"  LightGBM      : {hm_stats['lgbm_total_ms']:7.1f} ms  ({hm_stats['lgbm_speedup']:.2f}x) | MAE={hm_stats['lgbm_mae']:.4f}")
    print(f"  PyTorch GNN   : {hm_stats['gnn_total_ms']:7.1f} ms  ({hm_stats['gnn_speedup']:.2f}x) | MAE={hm_stats['gnn_mae']:.4f}")
    print(f"\nSaved verified P0 benchmark results to {OUT_DIR}")


if __name__ == "__main__":
    main()
