from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.physics.config import PhysicsConfig, load_config
from src.physics.engine import (
    generate_stable_board,
    sample_candidate_placement,
    simulate_system,
    static_t0_diagnostic,
    warmup_engine,
)

MAX_N = 20
UNIFORM_CANDS = 3
NEAR_CANDS = 5
CANDS_PER_BOARD = UNIFORM_CANDS + NEAR_CANDS  # 8

FULL_SPLIT_SPECS = [
    ("train", 3500, 3, 12),
    ("val", 500, 3, 12),
    ("test_id", 500, 3, 12),
    ("test_extrap", 500, 13, 18),
]

QUICK_SPLIT_SPECS = [
    ("train", 40, 3, 12),
    ("val", 12, 3, 12),
    ("test_id", 12, 3, 12),
    ("test_extrap", 12, 13, 18),
]


def _generate_chunk(
    board_ids: List[int],
    n_min: int,
    n_max: int,
    seed_entropy: int,
    config_path: str | None,
) -> Dict[str, np.ndarray]:
    """Worker function generating a contiguous chunk of boards and candidate placements."""
    cfg = load_config(config_path)
    warmup_engine(cfg)
    rng = np.random.default_rng(seed_entropy)

    n_boards = len(board_ids)
    total_samples = n_boards * CANDS_PER_BOARD

    pos_out = np.zeros((total_samples, MAX_N, 2), dtype=np.float32)
    theta_out = np.zeros((total_samples, MAX_N), dtype=np.float32)
    radii_out = np.zeros((total_samples, MAX_N), dtype=np.float32)
    n_stones_out = np.zeros(total_samples, dtype=np.int16)
    board_id_out = np.zeros(total_samples, dtype=np.int32)
    exploded_out = np.zeros(total_samples, dtype=np.uint8)
    any_moved_out = np.zeros(total_samples, dtype=np.uint8)
    timed_out_out = np.zeros(total_samples, dtype=np.uint8)
    max_disp_out = np.zeros(total_samples, dtype=np.float32)
    max_ang_out = np.zeros(total_samples, dtype=np.float32)
    sim_time_ms_out = np.zeros(total_samples, dtype=np.float32)
    sim_steps_out = np.zeros(total_samples, dtype=np.int32)
    naive_f_out = np.zeros(total_samples, dtype=np.float32)
    naive_tau_out = np.zeros(total_samples, dtype=np.float32)
    naive_pred_out = np.zeros(total_samples, dtype=np.uint8)

    write_idx = 0
    for bid in board_ids:
        n_board = int(rng.integers(n_min, n_max + 1))
        b_pos, b_theta, b_radii = generate_stable_board(
            n_board, cfg, rng, heterogeneous=True, max_attempts_per_magnet=90, max_restarts=30
        )

        # Build candidate schedule: 3 uniform + 5 near-field (shuffled order per board)
        modes = [0.0] * UNIFORM_CANDS + [1.0] * NEAR_CANDS
        rng.shuffle(modes)

        n_tot = n_board + 1
        cand_pos = np.zeros((n_tot, 2), dtype=np.float64)
        cand_theta = np.zeros(n_tot, dtype=np.float64)
        cand_radii = np.zeros(n_tot, dtype=np.float64)
        cand_pos[:n_board] = b_pos
        cand_theta[:n_board] = b_theta
        cand_radii[:n_board] = b_radii

        for near_p in modes:
            cand = sample_candidate_placement(
                b_pos, b_radii, cfg, rng, near_prob=near_p, max_attempts=250, near_max_scale=1.65
            )
            if cand is None:
                cand = sample_candidate_placement(
                    b_pos, b_radii, cfg, rng, near_prob=0.0, max_attempts=600
                )
            if cand is None:
                # Rare extreme packing fallback: place smaller stone uniformly
                cand = sample_candidate_placement(
                    b_pos,
                    b_radii,
                    cfg,
                    rng,
                    cand_radius=cfg.radius_min,
                    near_prob=0.0,
                    max_attempts=1000,
                )
            if cand is None:
                raise RuntimeError(f"Could not place candidate on board_id={bid} (n_board={n_board})")

            cx, cy, cth, cr = cand
            cand_pos[n_board, 0] = cx
            cand_pos[n_board, 1] = cy
            cand_theta[n_board] = cth
            cand_radii[n_board] = cr

            f_ratio, tau_ratio, exceeds = static_t0_diagnostic(
                cand_pos, cand_theta, cfg, radii=cand_radii
            )
            res = simulate_system(
                cand_pos, cand_theta, cfg, radii=cand_radii, record_trajectory=False
            )

            pos_out[write_idx, :n_tot, :] = cand_pos.astype(np.float32)
            theta_out[write_idx, :n_tot] = cand_theta.astype(np.float32)
            radii_out[write_idx, :n_tot] = cand_radii.astype(np.float32)
            n_stones_out[write_idx] = n_tot
            board_id_out[write_idx] = bid
            exploded_out[write_idx] = int(res.exploded)
            any_moved_out[write_idx] = int(res.any_moved)
            timed_out_out[write_idx] = int(res.timed_out)
            max_disp_out[write_idx] = np.float32(res.max_displacement)
            max_ang_out[write_idx] = np.float32(res.max_angle_change)
            sim_time_ms_out[write_idx] = np.float32(res.wall_time_ms)
            sim_steps_out[write_idx] = np.int32(res.steps)
            naive_f_out[write_idx] = np.float32(f_ratio)
            naive_tau_out[write_idx] = np.float32(tau_ratio)
            naive_pred_out[write_idx] = int(exceeds)
            write_idx += 1

    return {
        "pos": pos_out,
        "theta": theta_out,
        "radii": radii_out,
        "n_stones": n_stones_out,
        "board_id": board_id_out,
        "exploded": exploded_out,
        "any_moved": any_moved_out,
        "timed_out": timed_out_out,
        "max_displacement": max_disp_out,
        "max_angle_change": max_ang_out,
        "sim_time_ms": sim_time_ms_out,
        "sim_steps": sim_steps_out,
        "naive_f_ratio": naive_f_out,
        "naive_tau_ratio": naive_tau_out,
        "naive_pred": naive_pred_out,
    }


def _compute_split_stats(data: Dict[str, np.ndarray], n_boards: int) -> dict:
    y = data["exploded"].astype(bool)
    moved = data["any_moved"].astype(bool)
    timed_out = data["timed_out"].astype(bool)
    pred = data["naive_pred"].astype(bool)
    sim_ms = data["sim_time_ms"]
    n_tot = int(y.shape[0])

    exploded_cnt = int(np.sum(y))
    moved_safely_cnt = int(np.sum((~y) & moved))
    static_cnt = int(np.sum((~y) & (~moved)))
    timed_out_cnt = int(np.sum(timed_out))

    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    tn = int(np.sum((~pred) & (~y)))
    fn = int(np.sum((~pred) & y))

    return {
        "n_boards": n_boards,
        "n_samples": n_tot,
        "n_stones_min": int(np.min(data["n_stones"])),
        "n_stones_max": int(np.max(data["n_stones"])),
        "exploded_pct": round(100.0 * exploded_cnt / n_tot, 2),
        "moved_safely_pct": round(100.0 * moved_safely_cnt / n_tot, 2),
        "static_pct": round(100.0 * static_cnt / n_tot, 2),
        "timed_out_pct": round(100.0 * timed_out_cnt / n_tot, 3),
        "sim_time_mean_ms": round(float(np.mean(sim_ms)), 4),
        "sim_time_p95_ms": round(float(np.percentile(sim_ms, 95)), 4),
        "naive_t0_acc": round(100.0 * (tp + tn) / n_tot, 2),
        "naive_t0_fpr": round(100.0 * fp / max(fp + tn, 1), 2),
        "naive_t0_fnr": round(100.0 * fn / max(fn + tp, 1), 2),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _plot_dataset_overview(
    splits_data: Dict[str, Dict[str, np.ndarray]],
    summary: dict,
    out_path: Path,
) -> None:
    """Create a 3-panel publication-style summary plot of the generated dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=140)

    # Panel 1: Stacked bar chart of outcome composition across splits
    split_names = [k for k in ("train", "val", "test_id", "test_extrap") if k in splits_data]
    labels = ["train\n(4-13 taş)", "val\n(4-13 taş)", "test_id\n(4-13 taş)", "test_extrap\n(14-19 taş)"]
    exp_vals = np.array([summary["splits"][k]["exploded_pct"] for k in split_names])
    mov_vals = np.array([summary["splits"][k]["moved_safely_pct"] for k in split_names])
    sta_vals = np.array([summary["splits"][k]["static_pct"] for k in split_names])

    x = np.arange(len(split_names))
    ax = axes[0]
    ax.bar(x, exp_vals, color="#dc2626", label="Patladı", width=0.62)
    ax.bar(x, mov_vals, bottom=exp_vals, color="#f59e0b", label="Güvenli (Kaydı)", width=0.62)
    ax.bar(x, sta_vals, bottom=exp_vals + mov_vals, color="#16a34a", label="Statik", width=0.62)
    for i in range(len(split_names)):
        ax.text(i, exp_vals[i] / 2.0, f"{exp_vals[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if mov_vals[i] >= 5.0:
            ax.text(i, exp_vals[i] + mov_vals[i] / 2.0, f"{mov_vals[i]:.1f}%", ha="center", va="center", color="#0f172a", fontsize=7.8, fontweight="bold")
        ax.text(i, exp_vals[i] + mov_vals[i] + sta_vals[i] / 2.0, f"{sta_vals[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels[: len(split_names)], fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Oran (%)")
    ax.set_title("1) Bölümlere Göre Sonuç Dağılımı", fontweight="bold", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel 2: Explosion rate & mean simulation time vs n_stones (4..19)
    all_n = np.concatenate([splits_data[k]["n_stones"] for k in split_names])
    all_y = np.concatenate([splits_data[k]["exploded"] for k in split_names])
    all_ms = np.concatenate([splits_data[k]["sim_time_ms"] for k in split_names])

    ns = np.sort(np.unique(all_n))
    exp_by_n = [100.0 * float(np.mean(all_y[all_n == n])) for n in ns]
    ms_by_n = [float(np.mean(all_ms[all_n == n])) for n in ns]

    ax2 = axes[1]
    l1 = ax2.plot(ns, exp_by_n, marker="o", color="#dc2626", linewidth=2.0, label="Patlama Oranı (%)")
    ax2.axvline(13.5, color="#475569", linestyle="--", linewidth=1.3, label="Ekstrapolasyon Sınırı")
    ax2.set_xlabel("Toplam Taş Sayısı (N)")
    ax2.set_ylabel("Patlama Oranı (%)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.4)

    ax2b = ax2.twinx()
    l2 = ax2b.plot(ns, ms_by_n, marker="s", color="#2563eb", linewidth=2.0, linestyle="-.", label="Ort. Sim. Süresi (ms)")
    ax2b.set_ylabel("Ort. Simülasyon Süresi (ms)", color="#2563eb")
    ax2b.tick_params(axis="y", labelcolor="#2563eb")

    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=8.3)
    ax2.set_title("2) Taş Sayısına Göre Patlama & Süre", fontweight="bold", fontsize=10.5)

    # Panel 3: Distribution of log10(max(F/F_s, tau/tau_s)) for Safe vs Exploded
    all_fr = np.concatenate([splits_data[k]["naive_f_ratio"] for k in split_names])
    all_tr = np.concatenate([splits_data[k]["naive_tau_ratio"] for k in split_names])
    ratio = np.maximum(all_fr, all_tr)
    log_ratio = np.log10(np.clip(ratio, 1.0e-3, 1.0e3))

    ax3 = axes[2]
    bins = np.linspace(-2.5, 2.5, 55)
    ax3.hist(log_ratio[all_y == 0], bins=bins, density=True, alpha=0.60, color="#16a34a", label="Güvenli (y=0)")
    ax3.hist(log_ratio[all_y == 1], bins=bins, density=True, alpha=0.55, color="#dc2626", label="Patladı (y=1)")
    ax3.axvline(0.0, color="#0f172a", linestyle="--", linewidth=1.6, label="t=0 Eşiği (oran = 1)")
    ax3.set_xlabel("log10( maks(F/F_s, τ/τ_s) )")
    ax3.set_ylabel("Yoğunluk")
    ax3.set_title("3) t=0 Statik Oran Dağılımı & Çakışma Bölgesi", fontweight="bold", fontsize=10.5)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.0)
    ax3.grid(True, linestyle=":", alpha=0.4)

    total_n = summary["total_samples"]
    fig.suptitle(
        f"MAGLY Sentetik Veri Seti Özeti ({total_n:,} Senaryo — Heterojen 2D Dipol Motoru)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_split(
    split_name: str,
    n_boards: int,
    n_min: int,
    n_max: int,
    start_board_id: int,
    split_seed: int,
    workers: int,
    config_path: str | None,
) -> Dict[str, np.ndarray]:
    """Generate all boards for one split in parallel chunks with globally unique board_ids."""
    all_ids = list(range(start_board_id, start_board_id + n_boards))
    # Partition boards into fine-grained chunks for smooth progress bar
    n_chunks = min(n_boards, max(workers * 4, 8))
    chunks = [all_ids[i::n_chunks] for i in range(n_chunks) if all_ids[i::n_chunks]]
    child_seeds = np.random.SeedSequence(split_seed).spawn(len(chunks))

    results: List[Dict[str, np.ndarray]] = []
    if workers <= 1 or len(chunks) == 1:
        for ch_ids, ss in tqdm(
            zip(chunks, child_seeds),
            total=len(chunks),
            desc=f"Generating {split_name:11s}",
            unit="chunk",
        ):
            ent = int(ss.generate_state(1)[0])
            results.append(_generate_chunk(ch_ids, n_min, n_max, ent, config_path))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {
                ex.submit(
                    _generate_chunk, ch_ids, n_min, n_max, int(ss.generate_state(1)[0]), config_path
                ): idx
                for idx, (ch_ids, ss) in enumerate(zip(chunks, child_seeds))
            }
            ordered = [None] * len(chunks)
            with tqdm(total=len(chunks), desc=f"Generating {split_name:11s}", unit="chunk") as pbar:
                for fut in as_completed(futures):
                    idx = futures[fut]
                    ordered[idx] = fut.result()
                    pbar.update(1)
            results = ordered  # type: ignore[assignment]

    # Concatenate all arrays cleanly
    keys = results[0].keys()
    merged = {k: np.concatenate([r[k] for r in results], axis=0) for k in keys}
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MAGLY 2D magnetic dipole dataset.")
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/datasets",
        help="Output directory for .npz splits, summary JSON, and overview PNG.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to custom physics_config.yaml.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast dry-run with small board counts to verify the pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    specs = QUICK_SPLIT_SPECS if args.quick else FULL_SPLIT_SPECS
    print(
        f"MAGLY Dataset Generator | mode={'QUICK' if args.quick else 'FULL'} | "
        f"workers={args.workers} | seed={args.seed} | out_dir={out_dir}"
    )
    print(
        f"Physics: arena_R={cfg.arena_radius*100:.1f} cm, d_crit={cfg.d_crit*100:.2f} cm, "
        f"r=[{cfg.radius_min*100:.2f}, {cfg.radius_max*100:.2f}] cm, rot_scale={cfg.rot_friction_scale:.2f}"
    )

    # Pre-compile Numba cache in parent process before spawning workers
    warmup_engine(cfg)

    t_start = time.perf_counter()
    master_ss = np.random.SeedSequence(args.seed)
    split_seeds = master_ss.spawn(len(specs))

    next_board_id = 0
    splits_data: Dict[str, Dict[str, np.ndarray]] = {}
    summary_splits: Dict[str, dict] = {}
    total_samples = 0

    for (name, n_boards, n_min, n_max), ss in zip(specs, split_seeds):
        split_seed = int(ss.generate_state(1)[0])
        data = generate_split(
            split_name=name,
            n_boards=n_boards,
            n_min=n_min,
            n_max=n_max,
            start_board_id=next_board_id,
            split_seed=split_seed,
            workers=args.workers,
            config_path=args.config,
        )
        next_board_id += n_boards

        npz_path = out_dir / f"{name}.npz"
        np.savez_compressed(npz_path, **data)
        splits_data[name] = data
        stats = _compute_split_stats(data, n_boards)
        summary_splits[name] = stats
        total_samples += stats["n_samples"]

    wall_s = time.perf_counter() - t_start
    summary = {
        "mode": "quick" if args.quick else "full",
        "seed": args.seed,
        "workers": args.workers,
        "max_n": MAX_N,
        "candidates_per_board": CANDS_PER_BOARD,
        "uniform_cands": UNIFORM_CANDS,
        "near_cands": NEAR_CANDS,
        "total_boards": next_board_id,
        "total_samples": total_samples,
        "wall_time_s": round(wall_s, 2),
        "splits": summary_splits,
    }

    summary_path = out_dir / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_path = out_dir / "dataset_overview.png"
    _plot_dataset_overview(splits_data, summary, plot_path)

    print(f"\n=== Dataset Generation Complete ({total_samples:,} samples in {wall_s:.2f}s) ===")
    header = f"{'Split':11s} | {'N':>6s} | {'Stones':>6s} | {'Exp%':>5s} | {'MovS%':>5s} | {'Stat%':>5s} | {'TO%':>5s} | {'ms/sim':>6s} | {'t0 Acc':>6s} | {'t0 FPR':>6s}"
    print(header)
    print("-" * len(header))
    for name in summary_splits:
        s = summary_splits[name]
        stones_rng = f"{s['n_stones_min']}-{s['n_stones_max']}"
        print(
            f"{name:11s} | {s['n_samples']:6d} | {stones_rng:>6s} | {s['exploded_pct']:5.1f} | "
            f"{s['moved_safely_pct']:5.1f} | {s['static_pct']:5.1f} | {s['timed_out_pct']:5.2f} | "
            f"{s['sim_time_mean_ms']:6.3f} | {s['naive_t0_acc']:5.1f}% | {s['naive_t0_fpr']:5.1f}%"
        )
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved plot   : {plot_path}")


if __name__ == "__main__":
    main()
