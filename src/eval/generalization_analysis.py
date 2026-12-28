from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.models.features import MAX_N, TABULAR_FEATURE_NAMES, extract_tabular_features, warmup_feature_kernels
from src.models.gnn_model import load_trained_gnn, predict_gnn_probs
from src.physics.config import PhysicsConfig, load_config
from src.physics.engine import generate_stable_board, sample_candidate_placement, simulate_system, warmup_engine

DATA_DIR = Path("outputs/datasets")
MODELS_DIR = Path("outputs/models")
OUT_DIR = Path("outputs/benchmark")


def _generate_in_memory_split(
    n_boards: int,
    n_min: int,
    n_max: int,
    cfg: PhysicsConfig,
    seed: int,
    cands_per_board: int = 8,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    total = n_boards * cands_per_board
    pos_out = np.zeros((total, MAX_N, 2), dtype=np.float32)
    theta_out = np.zeros((total, MAX_N), dtype=np.float32)
    radii_out = np.zeros((total, MAX_N), dtype=np.float32)
    n_stones_out = np.zeros(total, dtype=np.int16)
    y_out = np.zeros(total, dtype=np.uint8)
    moved_out = np.zeros(total, dtype=np.uint8)
    t0_out = np.zeros(total, dtype=np.float32)

    from src.physics.engine import static_t0_diagnostic

    idx = 0
    for _ in range(n_boards):
        n_board = int(rng.integers(n_min, n_max + 1))
        b_pos, b_th, b_rd = generate_stable_board(
            n_board, cfg, rng, heterogeneous=True, max_attempts_per_magnet=100, max_restarts=35
        )
        modes = [0.0] * 3 + [1.0] * (cands_per_board - 3)
        rng.shuffle(modes)
        n_tot = n_board + 1
        c_pos = np.zeros((n_tot, 2), dtype=np.float64)
        c_th = np.zeros(n_tot, dtype=np.float64)
        c_rd = np.zeros(n_tot, dtype=np.float64)
        c_pos[:n_board] = b_pos
        c_th[:n_board] = b_th
        c_rd[:n_board] = b_rd

        for near_p in modes:
            cand = sample_candidate_placement(
                b_pos, b_rd, cfg, rng, near_prob=near_p, max_attempts=250, near_max_scale=1.65
            )
            if cand is None:
                cand = sample_candidate_placement(b_pos, b_rd, cfg, rng, near_prob=0.0, max_attempts=600)
            if cand is None:
                cand = sample_candidate_placement(
                    b_pos, b_rd, cfg, rng, cand_radius=cfg.radius_min, near_prob=0.0, max_attempts=1000
                )
            assert cand is not None
            cx, cy, cth, cr = cand
            c_pos[n_board] = [cx, cy]
            c_th[n_board] = cth
            c_rd[n_board] = cr

            f_r, t_r, _ = static_t0_diagnostic(c_pos, c_th, cfg, radii=c_rd)
            res = simulate_system(c_pos, c_th, cfg, radii=c_rd, record_trajectory=False)

            pos_out[idx, :n_tot] = c_pos.astype(np.float32)
            theta_out[idx, :n_tot] = c_th.astype(np.float32)
            radii_out[idx, :n_tot] = c_rd.astype(np.float32)
            n_stones_out[idx] = n_tot
            y_out[idx] = int(res.exploded)
            moved_out[idx] = int(res.any_moved)
            t0_out[idx] = float(max(f_r, t_r))
            idx += 1

    return {
        "pos": pos_out,
        "theta": theta_out,
        "radii": radii_out,
        "n_stones": n_stones_out,
        "exploded": y_out,
        "any_moved": moved_out,
        "t0_score": t0_out,
    }


def _eval_scores(y: np.ndarray, scores: np.ndarray, thresh: float) -> dict:
    preds = (scores >= thresh).astype(np.uint8)
    fp = int(np.sum((preds == 1) & (y == 0)))
    tn = int(np.sum((preds == 0) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    tp = int(np.sum((preds == 1) & (y == 1)))
    auc = round(100.0 * float(roc_auc_score(y, scores)), 2) if len(np.unique(y)) == 2 else None
    return {
        "n": int(y.shape[0]),
        "exploded_pct": round(100.0 * float(np.mean(y)), 1),
        "acc": round(100.0 * float(accuracy_score(y, preds)), 2),
        "f1": round(100.0 * float(f1_score(y, preds, zero_division=0)), 2),
        "auc": auc,
        "fpr": round(100.0 * fp / max(fp + tn, 1), 2),
        "fnr": round(100.0 * fn / max(fn + tp, 1), 2),
    }


def _mean_std_dict(rows: List[dict], keys: Tuple[str, ...]) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r[k] is not None]
        out[k] = {
            "mean": round(float(np.mean(vals)), 2),
            "std": round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 2),
        }
    return out


def _plot_generalization(
    per_n: List[dict],
    seed_agg: dict,
    ood_res: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1), dpi=140)

    # Panel 1: Accuracy & FPR by stone count N=4..19
    ns = [r["n_stones"] for r in per_n]
    ax = axes[0]
    ax.plot(ns, [r["Baseline-t0"]["acc"] for r in per_n], "o--", color="#ef4444", lw=1.6, ms=4, label="t=0 Acc")
    ax.plot(ns, [r["LightGBM"]["acc"] for r in per_n], "s-", color="#059669", lw=2.0, ms=4.5, label="LightGBM Acc")
    ax.plot(ns, [r["PyTorch GNN"]["acc"] for r in per_n], "^-", color="#7c3aed", lw=2.0, ms=4.5, label="GNN Acc")
    ax.axvline(13.5, color="#475569", ls=":", lw=1.4, label="Extrap Sınırı")
    ax.set_xlabel("Toplam Taş Sayısı (N)")
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(85, 100.5)
    ax.set_xticks(ns[::2] if len(ns) > 10 else ns)
    ax.set_title("1) Taş Sayısına Göre Doğruluk (N=4..19)", fontweight="bold", fontsize=10.2)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
    ax.grid(True, ls=":", alpha=0.4)

    # Panel 2: Multi-seed stability (3 independent test seeds) on test_extrap
    ax2 = axes[1]
    models = ["Baseline-t0", "LightGBM", "PyTorch GNN"]
    labels = ["Statik t=0", "LightGBM", "PyTorch GNN"]
    x = np.arange(len(models))
    w = 0.34
    acc_m = [seed_agg["extrap"][m]["acc"]["mean"] for m in models]
    acc_s = [seed_agg["extrap"][m]["acc"]["std"] for m in models]
    fpr_m = [seed_agg["extrap"][m]["fpr"]["mean"] for m in models]
    fpr_s = [seed_agg["extrap"][m]["fpr"]["std"] for m in models]

    ax2.bar(x - w / 2, acc_m, width=w, yerr=acc_s, capsize=4, color="#2563eb", label="Doğruluk (%)")
    ax2.bar(x + w / 2, fpr_m, width=w, yerr=fpr_s, capsize=4, color="#dc2626", label="Yanlış Alarm FPR (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Oran (%)")
    ax2.set_title("2) 3 Bağımsız Seed — Kalabalık Tahta (ort ± std)", fontweight="bold", fontsize=10.0)
    ax2.legend(loc="center right", fontsize=8.0, framealpha=0.92)
    ax2.grid(axis="y", ls=":", alpha=0.4)

    # Panel 3: OOD Physical Regime Stress Tests (evaluated with nominal vs calibrated cfg)
    ax3 = axes[2]
    regimes = ["ood_stronger_magnets", "ood_low_friction", "ood_extreme_sizes"]
    reg_labels = ["Güçlü\nMıknatıs", "Düşük\nSürtünme", "Aşırı\nBoyut"]
    xr = np.arange(len(regimes))
    wr = 0.25
    for idx_m, (m, col) in enumerate((("Baseline-t0", "#ef4444"), ("LightGBM", "#059669"), ("PyTorch GNN", "#7c3aed"))):
        vals = [ood_res[reg]["calibrated_cfg"][m]["acc"] for reg in regimes]
        ax3.bar(xr + (idx_m - 1) * wr, vals, width=wr, color=col, label=m)
    ax3.set_xticks(xr)
    ax3.set_xticklabels(reg_labels, fontsize=8.8)
    ax3.set_ylim(75, 101)
    ax3.set_ylabel("Doğruluk (%)")
    ax3.set_title("3) Eğitim Dışı Fizik Koşulları (OOD, kalibre cfg)", fontweight="bold", fontsize=10.0)
    ax3.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    ax3.grid(axis="y", ls=":", alpha=0.4)

    fig.suptitle(
        "TÜBİTAK 2204-A — Genelleme, Taş Sayısı Kırılımı, Çoklu Seed ve OOD Fizik Analizi",
        fontsize=12.2, fontweight="bold", y=1.01,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    warmup_engine(cfg)
    warmup_feature_kernels(cfg)

    lgbm = joblib.load(MODELS_DIR / "lightgbm.joblib")
    gnn, device, gnn_th = load_trained_gnn()
    with open(MODELS_DIR / "tabular_results.json", "r", encoding="utf-8") as f:
        tab_meta = json.load(f)
    lgbm_th = float(tab_meta["thresholds"]["LightGBM"])

    d_train = np.load(DATA_DIR / "train.npz")
    d_val = np.load(DATA_DIR / "val.npz")
    d_id = np.load(DATA_DIR / "test_id.npz")
    d_ex = np.load(DATA_DIR / "test_extrap.npz")

    tab_preds = np.load(MODELS_DIR / "tabular_preds.npz")
    gnn_preds = np.load(MODELS_DIR / "gnn_preds.npz")

    # 1) Per-stone-count breakdown (N = 4..19) on original test_id + test_extrap
    pos_comb = np.concatenate([d_id["pos"], d_ex["pos"]], axis=0)
    ns_comb = np.concatenate([d_id["n_stones"], d_ex["n_stones"]], axis=0)
    y_comb = np.concatenate([d_id["exploded"], d_ex["exploded"]], axis=0).astype(np.uint8)
    sc_t0 = np.concatenate([tab_preds["Baseline-t0_test_id"], tab_preds["Baseline-t0_test_extrap"]])
    sc_lgbm = np.concatenate([tab_preds["LightGBM_test_id"], tab_preds["LightGBM_test_extrap"]])
    sc_gnn = np.concatenate([gnn_preds["test_id"], gnn_preds["test_extrap"]])

    per_n_rows: List[dict] = []
    for n in sorted(np.unique(ns_comb).tolist()):
        mask = ns_comb == n
        per_n_rows.append(
            {
                "n_stones": int(n),
                "split": "test_id" if n <= 13 else "test_extrap",
                "n_samples": int(np.sum(mask)),
                "exploded_pct": round(100.0 * float(np.mean(y_comb[mask])), 1),
                "Baseline-t0": _eval_scores(y_comb[mask], sc_t0[mask], 1.0),
                "LightGBM": _eval_scores(y_comb[mask], sc_lgbm[mask], lgbm_th),
                "PyTorch GNN": _eval_scores(y_comb[mask], sc_gnn[mask], gnn_th),
            }
        )

    # 2) Feature distribution shift across train, val, test_id, test_extrap
    key_feats = [
        "max_combined_ratio",
        "cand_min_gap_norm",
        "count_f_exceed",
        "cand_n_within_1_5dcrit",
        "total_potential_energy",
    ]
    dist_shift: Dict[str, dict] = {}
    for split_name, d in (("train", d_train), ("val", d_val), ("test_id", d_id), ("test_extrap", d_ex)):
        X_s, _ = extract_tabular_features(d["pos"], d["theta"], d["radii"], d["n_stones"], cfg)
        dist_shift[split_name] = {
            "exploded_pct": round(100.0 * float(np.mean(d["exploded"])), 2),
            "features": {},
        }
        for fname in key_feats:
            col = X_s[:, TABULAR_FEATURE_NAMES.index(fname)]
            dist_shift[split_name]["features"][fname] = {
                "mean": round(float(np.mean(col)), 3),
                "std": round(float(np.std(col)), 3),
                "median": round(float(np.median(col)), 3),
                "p95": round(float(np.percentile(col, 95)), 3),
            }

    # 3) Multi-seed independent test stability (original seed 2026 + 2 fresh seeds 9001, 9002)
    print("Generating 2 fresh independent multi-seed test sets (9001, 9002)...")
    seed_results: Dict[str, Dict[str, List[dict]]] = {
        "id": {"Baseline-t0": [], "LightGBM": [], "PyTorch GNN": []},
        "extrap": {"Baseline-t0": [], "LightGBM": [], "PyTorch GNN": []},
    }
    # Seed 2026 (original saved splits)
    seed_results["id"]["Baseline-t0"].append(_eval_scores(d_id["exploded"], tab_preds["Baseline-t0_test_id"], 1.0))
    seed_results["id"]["LightGBM"].append(_eval_scores(d_id["exploded"], tab_preds["LightGBM_test_id"], lgbm_th))
    seed_results["id"]["PyTorch GNN"].append(_eval_scores(d_id["exploded"], gnn_preds["test_id"], gnn_th))
    seed_results["extrap"]["Baseline-t0"].append(_eval_scores(d_ex["exploded"], tab_preds["Baseline-t0_test_extrap"], 1.0))
    seed_results["extrap"]["LightGBM"].append(_eval_scores(d_ex["exploded"], tab_preds["LightGBM_test_extrap"], lgbm_th))
    seed_results["extrap"]["PyTorch GNN"].append(_eval_scores(d_ex["exploded"], gnn_preds["test_extrap"], gnn_th))

    for sd in (9001, 9002):
        for reg_key, n_min, n_max in (("id", 3, 12), ("extrap", 13, 18)):
            ds_new = _generate_in_memory_split(
                n_boards=125, n_min=n_min, n_max=n_max, cfg=cfg, seed=sd + (100 if reg_key == "extrap" else 0)
            )
            X_new, _ = extract_tabular_features(ds_new["pos"], ds_new["theta"], ds_new["radii"], ds_new["n_stones"], cfg)
            p_lg = lgbm.predict_proba(X_new)[:, 1]
            p_gn = predict_gnn_probs(ds_new["pos"], ds_new["theta"], ds_new["radii"], ds_new["n_stones"], gnn, cfg, device)
            seed_results[reg_key]["Baseline-t0"].append(_eval_scores(ds_new["exploded"], ds_new["t0_score"], 1.0))
            seed_results[reg_key]["LightGBM"].append(_eval_scores(ds_new["exploded"], p_lg, lgbm_th))
            seed_results[reg_key]["PyTorch GNN"].append(_eval_scores(ds_new["exploded"], p_gn, gnn_th))

    seed_agg = {
        reg: {m: _mean_std_dict(seed_results[reg][m], ("acc", "f1", "auc", "fpr")) for m in ("Baseline-t0", "LightGBM", "PyTorch GNN")}
        for reg in ("id", "extrap")
    }

    # 4) OOD Physics Regime Stress Tests (504 samples = 63 boards x 8 candidates each)
    print("Running OOD physical regime stress tests...")
    ood_specs = {
        "ood_stronger_magnets": replace(cfg, d_crit=0.050),
        "ood_low_friction": replace(cfg, mu_static=0.22, mu_kinetic=0.14),
        "ood_extreme_sizes": replace(cfg, radius_min=0.006, radius_max=0.015),
    }
    ood_results: Dict[str, dict] = {}
    for idx_o, (reg_name, ood_cfg) in enumerate(ood_specs.items()):
        d_ood = _generate_in_memory_split(
            n_boards=63, n_min=3, n_max=12, cfg=ood_cfg, seed=7000 + idx_o * 17
        )
        # Evaluate both with true calibrated ood_cfg AND miscalibrated nominal cfg
        reg_out = {"n_samples": int(d_ood["exploded"].shape[0]), "exploded_pct": round(100.0 * float(np.mean(d_ood["exploded"])), 1)}
        for mode_label, feat_cfg in (("calibrated_cfg", ood_cfg), ("nominal_miscalibrated_cfg", cfg)):
            X_o, _ = extract_tabular_features(d_ood["pos"], d_ood["theta"], d_ood["radii"], d_ood["n_stones"], feat_cfg)
            p_lg = lgbm.predict_proba(X_o)[:, 1]
            p_gn = predict_gnn_probs(d_ood["pos"], d_ood["theta"], d_ood["radii"], d_ood["n_stones"], gnn, feat_cfg, device)
            t0_col = X_o[:, TABULAR_FEATURE_NAMES.index("max_combined_ratio")]
            reg_out[mode_label] = {
                "Baseline-t0": _eval_scores(d_ood["exploded"], t0_col, 1.0),
                "LightGBM": _eval_scores(d_ood["exploded"], p_lg, lgbm_th),
                "PyTorch GNN": _eval_scores(d_ood["exploded"], p_gn, gnn_th),
            }
        ood_results[reg_name] = reg_out

    summary = {
        "thresholds_from_val": {"LightGBM": round(lgbm_th, 4), "PyTorch GNN": round(gnn_th, 4)},
        "per_stone_count": per_n_rows,
        "feature_distribution_shift": dist_shift,
        "multi_seed_stability": {"seeds": [2026, 9001, 9002], "aggregated": seed_agg, "raw": seed_results},
        "ood_physics_regimes": ood_results,
    }
    json_path = OUT_DIR / "generalization_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_path = OUT_DIR / "generalization_breakdown.png"
    _plot_generalization(per_n_rows, seed_agg, ood_results, plot_path)

    print("\n=== Per-Stone-Count Breakdown (Focus: 14..19 Extrapolation) ===")
    hdr = f"{'N':>3s} | {'Cnt':>4s} | {'Exp%':>5s} | {'t0 Acc':>6s} | {'t0 FPR':>6s} | {'LGBM Acc':>8s} | {'LGBM FPR':>8s} | {'GNN Acc':>7s} | {'GNN FPR':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in per_n_rows:
        sep = "*" if r["n_stones"] >= 14 else " "
        print(
            f"{r['n_stones']:2d}{sep} | {r['n_samples']:4d} | {r['exploded_pct']:4.1f}% | "
            f"{r['Baseline-t0']['acc']:5.1f}% | {r['Baseline-t0']['fpr']:5.1f}% | "
            f"{r['LightGBM']['acc']:7.1f}% | {r['LightGBM']['fpr']:7.1f}% | "
            f"{r['PyTorch GNN']['acc']:6.1f}% | {r['PyTorch GNN']['fpr']:6.1f}%"
        )

    print("\n=== 3-Seed Stability (mean ± std across seeds 2026, 9001, 9002) ===")
    for reg in ("id", "extrap"):
        print(f"  [{reg}]")
        for m in ("Baseline-t0", "LightGBM", "PyTorch GNN"):
            a = seed_agg[reg][m]["acc"]
            f_ = seed_agg[reg][m]["f1"]
            fp = seed_agg[reg][m]["fpr"]
            print(f"    {m:12s} | Acc={a['mean']:.2f}±{a['std']:.2f}% | F1={f_['mean']:.2f}±{f_['std']:.2f}% | FPR={fp['mean']:.2f}±{fp['std']:.2f}%")

    print("\n=== OOD Physics Regime Stress Tests ===")
    for reg_name, rr in ood_results.items():
        cal = rr["calibrated_cfg"]
        mis = rr["nominal_miscalibrated_cfg"]
        print(f"  [{reg_name}] (n={rr['n_samples']}, exp={rr['exploded_pct']:.1f}%)")
        for m in ("Baseline-t0", "LightGBM", "PyTorch GNN"):
            print(
                f"    {m:12s} | calibrated cfg: Acc={cal[m]['acc']:.1f}% FPR={cal[m]['fpr']:.1f}% | "
                f"miscalibrated cfg: Acc={mis[m]['acc']:.1f}% FPR={mis[m]['fpr']:.1f}%"
            )

    print(f"\nSaved: {json_path}\nSaved: {plot_path}")


if __name__ == "__main__":
    main()
