from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.physics.config import load_config
from src.physics.engine import simulate_system, warmup_engine

DATA_DIR = Path("outputs/datasets")
OUT_DIR = Path("outputs/benchmark")


def run_dt_convergence(n_per_split: int = 100, seed: int = 42) -> dict:
    """Measure explosion decision stability, displacement error, and runtime across dt values."""
    cfg_base = load_config()
    warmup_engine(cfg_base)

    d_id = np.load(DATA_DIR / "test_id.npz")
    d_ex = np.load(DATA_DIR / "test_extrap.npz")
    rng = np.random.default_rng(seed)

    id_idx = rng.choice(d_id["n_stones"].shape[0], size=n_per_split, replace=False)
    ex_idx = rng.choice(d_ex["n_stones"].shape[0], size=n_per_split, replace=False)

    scenarios = []
    for i in id_idx:
        k = int(d_id["n_stones"][i])
        scenarios.append((d_id["pos"][i, :k], d_id["theta"][i, :k], d_id["radii"][i, :k], "test_id"))
    for i in ex_idx:
        k = int(d_ex["n_stones"][i])
        scenarios.append((d_ex["pos"][i, :k], d_ex["theta"][i, :k], d_ex["radii"][i, :k], "test_extrap"))

    dts = [0.001, 0.0005, 0.00025, 0.000125]
    ref_dt = 0.000125
    all_runs: Dict[float, List] = {}

    for dt in dts:
        cfg_dt = replace(cfg_base, dt=dt)
        outcomes = []
        for pos, th, rd, split in scenarios:
            res = simulate_system(pos, th, cfg_dt, radii=rd, record_trajectory=False)
            outcomes.append(
                {
                    "split": split,
                    "exploded": bool(res.exploded),
                    "timed_out": bool(res.timed_out),
                    "max_disp": float(res.max_displacement),
                    "wall_ms": float(res.wall_time_ms),
                    "steps": int(res.steps),
                }
            )
        all_runs[dt] = outcomes

    ref_outcomes = all_runs[ref_dt]
    rows = []
    for dt in dts:
        outs = all_runs[dt]
        agree_all = 100.0 * sum(a["exploded"] == b["exploded"] for a, b in zip(outs, ref_outcomes)) / len(outs)
        id_pairs = [(a, b) for a, b in zip(outs, ref_outcomes) if a["split"] == "test_id"]
        ex_pairs = [(a, b) for a, b in zip(outs, ref_outcomes) if a["split"] == "test_extrap"]
        agree_id = 100.0 * sum(a["exploded"] == b["exploded"] for a, b in id_pairs) / len(id_pairs)
        agree_ex = 100.0 * sum(a["exploded"] == b["exploded"] for a, b in ex_pairs) / len(ex_pairs)

        disp_diffs_cm = np.array(
            [abs(a["max_disp"] - b["max_disp"]) * 100.0 for a, b in zip(outs, ref_outcomes)],
            dtype=np.float64,
        )
        timeout_pct = 100.0 * sum(a["timed_out"] for a in outs) / len(outs)
        mean_ms = float(np.mean([a["wall_ms"] for a in outs]))
        rows.append(
            {
                "dt_s": dt,
                "is_default": abs(dt - cfg_base.dt) < 1e-12,
                "is_reference": abs(dt - ref_dt) < 1e-12,
                "agree_all_pct": round(agree_all, 2),
                "agree_id_pct": round(agree_id, 2),
                "agree_extrap_pct": round(agree_ex, 2),
                "mean_disp_diff_cm": round(float(np.mean(disp_diffs_cm)), 4),
                "p95_disp_diff_cm": round(float(np.percentile(disp_diffs_cm, 95)), 4),
                "timeout_pct": round(timeout_pct, 2),
                "mean_wall_ms": round(mean_ms, 3),
            }
        )

    return {
        "n_scenarios": len(scenarios),
        "n_id": n_per_split,
        "n_extrap": n_per_split,
        "reference_dt_s": ref_dt,
        "default_dt_s": cfg_base.dt,
        "results": rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = run_dt_convergence(n_per_split=100, seed=42)
    out_path = OUT_DIR / "dt_convergence.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"=== Time-Step (dt) Convergence Study ({summary['n_scenarios']} scenarios, ref={summary['reference_dt_s']} s) ===")
    hdr = f"{'dt (s)':>10s} | {'Agree%':>6s} | {'ID%':>6s} | {'EX%':>6s} | {'Δx mean(cm)':>11s} | {'Δx p95(cm)':>10s} | {'TO%':>5s} | {'ms/sim':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary["results"]:
        tag = "*" if r["is_default"] else ("R" if r["is_reference"] else " ")
        print(
            f"{r['dt_s']:9.6f}{tag} | {r['agree_all_pct']:5.1f}% | {r['agree_id_pct']:5.1f}% | "
            f"{r['agree_extrap_pct']:5.1f}% | {r['mean_disp_diff_cm']:11.4f} | {r['p95_disp_diff_cm']:10.4f} | "
            f"{r['timeout_pct']:4.1f}% | {r['mean_wall_ms']:7.3f}"
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
