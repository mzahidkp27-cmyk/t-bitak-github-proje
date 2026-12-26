from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
import numpy as np

from src.physics.config import PhysicsConfig, load_config
from src.physics.engine import (
    SimulationResult,
    generate_stable_board,
    sample_candidate_placement,
    simulate_system,
    static_t0_diagnostic,
    warmup_engine,
)


def _draw_magnet(
    ax: plt.Axes,
    x: float,
    y: float,
    theta: float,
    radius_cm: float,
    alpha: float = 1.0,
    highlight_edge: str = "#1f2937",
    lw: float = 1.0,
) -> None:
    """Draw a magnet disk split into red (N pole) and blue (S pole) halves."""
    deg = math.degrees(theta)
    north = Wedge(
        (x, y), radius_cm, deg - 90.0, deg + 90.0,
        facecolor="#e11d48", edgecolor="none", alpha=alpha, zorder=3
    )
    south = Wedge(
        (x, y), radius_cm, deg + 90.0, deg + 270.0,
        facecolor="#2563eb", edgecolor="none", alpha=alpha, zorder=3
    )
    outline = Circle(
        (x, y), radius_cm,
        facecolor="none", edgecolor=highlight_edge, linewidth=lw, alpha=alpha, zorder=4
    )
    ax.add_patch(north)
    ax.add_patch(south)
    ax.add_patch(outline)


def _plot_scenario_panel(
    ax: plt.Axes,
    title: str,
    res: SimulationResult,
    cfg: PhysicsConfig,
    zoom_cm: float = 8.0,
) -> None:
    """Plot initial positions, trajectories, and final dipole states using per-stone radii."""
    traj = res.trajectory
    assert traj is not None
    radii_cm = res.radii * 100.0
    n = traj.shape[1]

    arena = Circle(
        (0.0, 0.0), cfg.arena_radius * 100.0,
        facecolor="#f8fafc", edgecolor="#64748b", linestyle="--", linewidth=1.2, zorder=0
    )
    ax.add_patch(arena)

    colors = ["#0f766e", "#b45309", "#7c3aed", "#be123c"]
    for i in range(n):
        xs = traj[:, i, 0] * 100.0
        ys = traj[:, i, 1] * 100.0
        r_cm = float(radii_cm[i])
        ax.plot(xs, ys, color=colors[i % len(colors)], linewidth=2.0, alpha=0.85, zorder=2)

        # Initial ghost
        _draw_magnet(ax, xs[0], ys[0], traj[0, i, 2], r_cm, alpha=0.28, highlight_edge="#475569", lw=0.8)
        ax.text(
            xs[0], ys[0] + r_cm + 0.30,
            f"#{i} (r={r_cm:.2f})", ha="center", va="bottom", fontsize=7.0, color="#334155"
        )

        # Final magnet
        is_colliding = res.exploded and (i in res.colliding_pair)
        edge = "#facc15" if is_colliding else "#0f172a"
        lw = 2.2 if is_colliding else 1.1
        _draw_magnet(ax, xs[-1], ys[-1], traj[-1, i, 2], r_cm, alpha=0.95, highlight_edge=edge, lw=lw)

        dx = math.cos(traj[-1, i, 2]) * r_cm * 0.72
        dy = math.sin(traj[-1, i, 2]) * r_cm * 0.72
        ax.annotate(
            "", xy=(xs[-1] + dx, ys[-1] + dy), xytext=(xs[-1] - 0.3 * dx, ys[-1] - 0.3 * dy),
            arrowprops=dict(arrowstyle="->", color="white", lw=1.1), zorder=5
        )

    status = "PATLADI" if res.exploded else ("GÜVENLİ (KAYDI)" if res.any_moved else "STATİK")
    badge_color = "#dc2626" if res.exploded else ("#d97706" if res.any_moved else "#16a34a")
    info = f"{status} | t={res.sim_time_s*1000:.0f} ms | maxΔx={res.max_displacement*100:.2f} cm"
    ax.set_title(f"{title}\n{info}", fontsize=9.5, fontweight="bold", color=badge_color)

    ax.set_xlim(-zoom_cm, zoom_cm)
    ax.set_ylim(-zoom_cm * 0.75, zoom_cm * 0.75)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)", fontsize=8.5)
    ax.set_ylabel("y (cm)", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.4)


def generate_scenario_examples(cfg: PhysicsConfig, out_path: Path) -> None:
    """Create a 2x2 verification figure illustrating four canonical heterogeneous dipole behaviors."""
    scenarios = [
        (
            "1) Uç Uca Çekim (Büyük vs Küçük Taş)",
            np.array([[-0.021, 0.0], [0.021, 0.0]]),
            np.array([0.0, 0.0]),
            np.array([0.0125, 0.0075]),
            7.0,
        ),
        (
            "2) Kafa Kafaya İtme ve Güvenli Kayma",
            np.array([[-0.018, 0.0], [0.018, 0.0]]),
            np.array([0.0, math.pi]),
            np.array([0.010, 0.010]),
            8.0,
        ),
        (
            "3) Tork ile Dönme, Terslenip Yapışma (T-Dizilimi)",
            np.array([[-0.019, 0.0], [0.019, 0.0]]),
            np.array([0.0, math.pi / 2.0]),
            np.array([0.010, 0.009]),
            7.0,
        ),
        (
            "4) Farklı Boyutlu Zincirleme Reaksiyon (#2 -> #1 -> #0)",
            np.array([[-0.024, 0.0], [0.024, 0.0], [0.059, 0.0]]),
            np.array([0.0, 0.0, math.pi]),
            np.array([0.012, 0.0095, 0.0115]),
            9.5,
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=140)
    for ax, (title, pos, theta, radii, zoom) in zip(axes.ravel(), scenarios):
        res = simulate_system(pos, theta, cfg, radii=radii, record_trajectory=True, record_stride=6)
        _plot_scenario_panel(ax, title, res, cfg, zoom_cm=zoom)
        print(
            f"  [Scenario] {title}: exploded={res.exploded}, any_moved={res.any_moved}, "
            f"pair={res.colliding_pair}, t={res.sim_time_s*1000:.1f}ms, steps={res.steps}, "
            f"max_disp={res.max_displacement*100:.2f}cm, max_ang={math.degrees(res.max_angle_change):.1f}deg"
        )

    fig.suptitle(
        "Farklı Boyutlu (MAGLY) 2D Manyetik Dipol Doğrulama Senaryoları (Kırmızı = N, Mavi = S)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_board_risk_preview(
    cfg: PhysicsConfig,
    out_path: Path,
    n_magnets: int = 10,
    grid_size: int = 35,
    n_orientations: int = 4,
    seed: int = 42,
) -> Tuple[float, int]:
    """Compute and plot a ground-truth explosion probability heatmap on a 10-magnet MAGLY board."""
    rng = np.random.default_rng(seed)
    board_pos, board_theta, board_radii = generate_stable_board(
        n_magnets, cfg, rng, heterogeneous=True
    )

    cand_radius = cfg.magnet_radius  # medium r0 = 1.0 cm candidate stone
    r_eff = (cfg.arena_radius - cand_radius) * 0.99
    xs = np.linspace(-r_eff, r_eff, grid_size)
    ys = np.linspace(-r_eff, r_eff, grid_size)
    angles = np.linspace(0.0, 2.0 * math.pi, n_orientations, endpoint=False)

    heatmap = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    min_seps2 = (1.03 * (board_radii + cand_radius)) ** 2
    n_sims = 0

    t0 = time.perf_counter()
    cand_pos = np.zeros((n_magnets + 1, 2), dtype=np.float64)
    cand_theta = np.zeros(n_magnets + 1, dtype=np.float64)
    cand_radii = np.zeros(n_magnets + 1, dtype=np.float64)
    cand_pos[:n_magnets] = board_pos
    cand_theta[:n_magnets] = board_theta
    cand_radii[:n_magnets] = board_radii
    cand_radii[n_magnets] = cand_radius

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            if x * x + y * y > r_eff * r_eff:
                continue
            dx = board_pos[:, 0] - x
            dy = board_pos[:, 1] - y
            if np.any(dx * dx + dy * dy <= min_seps2):
                heatmap[iy, ix] = 1.0
                continue
            cand_pos[n_magnets, 0] = x
            cand_pos[n_magnets, 1] = y
            hits = 0
            for ang in angles:
                cand_theta[n_magnets] = ang
                res = simulate_system(
                    cand_pos, cand_theta, cfg, radii=cand_radii, record_trajectory=False
                )
                hits += int(res.exploded)
                n_sims += 1
            heatmap[iy, ix] = hits / float(n_orientations)

    elapsed_s = time.perf_counter() - t0

    fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=140)
    extent = [-r_eff * 100.0, r_eff * 100.0, -r_eff * 100.0, r_eff * 100.0]
    im = ax.imshow(
        heatmap,
        origin="lower",
        extent=extent,
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        alpha=0.90,
    )
    cbar = fig.colorbar(im, ax=ax, shrink=0.84)
    cbar.set_label("Patlama Olasılığı (4 yönelim ortalaması)", fontsize=9.5)

    arena = Circle(
        (0.0, 0.0), cfg.arena_radius * 100.0,
        facecolor="none", edgecolor="#0f172a", linewidth=1.8, linestyle="--", zorder=5
    )
    ax.add_patch(arena)

    for i in range(n_magnets):
        _draw_magnet(
            ax,
            board_pos[i, 0] * 100.0,
            board_pos[i, 1] * 100.0,
            board_theta[i],
            float(board_radii[i] * 100.0),
            alpha=1.0,
            highlight_edge="#0f172a",
            lw=1.3,
        )

    ax.set_xlim(-cfg.arena_radius * 105.0, cfg.arena_radius * 105.0)
    ax.set_ylim(-cfg.arena_radius * 105.0, cfg.arena_radius * 105.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(
        f"MAGLY Risk Isı Haritası ({n_magnets} Farklı Boyutlu Taş, {grid_size}×{grid_size} Izgara)\n"
        f"Aday taş r={cand_radius*100:.1f} cm | {n_sims} simülasyon | Süre: {elapsed_s:.2f} sn ({elapsed_s*1000/max(n_sims,1):.2f} ms/sim)",
        fontsize=10.3,
        fontweight="bold",
    )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path} ({n_sims} sims in {elapsed_s:.2f}s)")
    return elapsed_s, n_sims


def run_diagnostic_summary(
    cfg: PhysicsConfig,
    n_scenarios: int = 500,
    seed: int = 123,
) -> dict:
    """Run a 500-scenario diagnostic on heterogeneous 4-14 magnet boards vs naive t=0 check."""
    rng = np.random.default_rng(seed)
    exploded_cnt = 0
    moved_safely_cnt = 0
    static_cnt = 0
    timed_out_cnt = 0
    total_wall_ms = 0.0

    tp = fp = tn = fn = 0

    for _ in range(n_scenarios):
        n_mag = int(rng.integers(4, 15))
        b_pos, b_theta, b_radii = generate_stable_board(n_mag, cfg, rng, heterogeneous=True)
        cand = sample_candidate_placement(b_pos, b_radii, cfg, rng, near_prob=0.55)
        if cand is None:
            cand = sample_candidate_placement(
                b_pos, b_radii, cfg, rng, near_prob=0.0, max_attempts=500
            )
        assert cand is not None
        cx, cy, cth, cr = cand

        pos = np.vstack([b_pos, [[cx, cy]]])
        theta = np.concatenate([b_theta, [cth]])
        radii = np.concatenate([b_radii, [cr]])

        _, _, pred_naive = static_t0_diagnostic(pos, theta, cfg, radii=radii)
        res = simulate_system(pos, theta, cfg, radii=radii, record_trajectory=False)
        total_wall_ms += res.wall_time_ms

        if res.timed_out:
            timed_out_cnt += 1
        if res.exploded:
            exploded_cnt += 1
        elif res.any_moved:
            moved_safely_cnt += 1
        else:
            static_cnt += 1

        y = res.exploded
        if pred_naive and y:
            tp += 1
        elif pred_naive and not y:
            fp += 1
        elif not pred_naive and not y:
            tn += 1
        else:
            fn += 1

    acc = (tp + tn) / n_scenarios
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    avg_ms = total_wall_ms / n_scenarios

    stats = {
        "n_scenarios": n_scenarios,
        "exploded_pct": 100.0 * exploded_cnt / n_scenarios,
        "moved_safely_pct": 100.0 * moved_safely_cnt / n_scenarios,
        "static_pct": 100.0 * static_cnt / n_scenarios,
        "timed_out_pct": 100.0 * timed_out_cnt / n_scenarios,
        "avg_wall_ms": avg_ms,
        "naive_t0_acc": 100.0 * acc,
        "naive_t0_fpr": 100.0 * fpr,
        "naive_t0_fnr": 100.0 * fnr,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }

    print("\n=== 500-Scenario Heterogeneous Diagnostic (4-14 MAGLY stones) ===")
    print(f"  Exploded       : {stats['exploded_pct']:5.1f}% ({exploded_cnt})")
    print(f"  Moved safely   : {stats['moved_safely_pct']:5.1f}% ({moved_safely_cnt})")
    print(f"  Static (no mv) : {stats['static_pct']:5.1f}% ({static_cnt})")
    print(f"  Timed out      : {stats['timed_out_pct']:5.1f}% ({timed_out_cnt})")
    print(f"  Avg sim time   : {stats['avg_wall_ms']:.3f} ms/scenario")
    print(f"  Naive t=0 Acc  : {stats['naive_t0_acc']:5.1f}% (TP={tp}, FP={fp}, TN={tn}, FN={fn})")
    print(f"  Naive t=0 FPR  : {stats['naive_t0_fpr']:5.1f}% | FNR: {stats['naive_t0_fnr']:5.1f}%")
    return stats


def main() -> None:
    cfg = load_config()
    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loaded config: arena_R={cfg.arena_radius*100:.1f} cm, d_crit={cfg.d_crit*100:.2f} cm, "
        f"r_range=[{cfg.radius_min*100:.2f}, {cfg.radius_max*100:.2f}] cm, "
        f"rot_scale={cfg.rot_friction_scale:.2f}, F_s0={cfg.f_static:.5f} N, K_m={cfg.k_mag:.6e}"
    )
    print("Warming up Numba engine...")
    warmup_engine(cfg)

    print("\nGenerating canonical heterogeneous scenario examples...")
    generate_scenario_examples(cfg, out_dir / "scenario_examples.png")

    print("\nGenerating 10-magnet heterogeneous MAGLY risk heatmap preview...")
    generate_board_risk_preview(cfg, out_dir / "board_risk_preview.png")

    run_diagnostic_summary(cfg, n_scenarios=500, seed=123)


if __name__ == "__main__":
    main()
