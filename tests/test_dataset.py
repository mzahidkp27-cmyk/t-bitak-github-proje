from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.physics.config import load_config

DATA_DIR = Path(__file__).resolve().parents[1] / "outputs" / "datasets"
EXPECTED_SPLITS = {
    "train": (28000, 4, 13),
    "val": (4000, 4, 13),
    "test_id": (4000, 4, 13),
    "test_extrap": (4000, 14, 19),
}


@pytest.fixture(scope="module")
def splits():
    loaded = {}
    for name in EXPECTED_SPLITS:
        path = DATA_DIR / f"{name}.npz"
        assert path.exists(), f"Missing dataset split: {path}"
        loaded[name] = dict(np.load(path))
    return loaded


def test_expected_sample_counts_and_keys(splits):
    required_keys = {
        "pos",
        "theta",
        "radii",
        "n_stones",
        "board_id",
        "exploded",
        "any_moved",
        "timed_out",
        "max_displacement",
        "max_angle_change",
        "sim_time_ms",
        "sim_steps",
        "naive_f_ratio",
        "naive_tau_ratio",
        "naive_pred",
    }
    for name, (expected_n, n_min, n_max) in EXPECTED_SPLITS.items():
        d = splits[name]
        assert required_keys.issubset(d.keys()), f"Missing keys in {name}"
        assert d["pos"].shape == (expected_n, 20, 2)
        assert d["theta"].shape == (expected_n, 20)
        assert d["radii"].shape == (expected_n, 20)
        assert d["exploded"].shape == (expected_n,)
        assert int(np.min(d["n_stones"])) >= n_min
        assert int(np.max(d["n_stones"])) <= n_max


def test_zero_board_id_leakage_across_splits(splits):
    names = list(EXPECTED_SPLITS.keys())
    id_sets = {name: set(np.unique(splits[name]["board_id"]).tolist()) for name in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = id_sets[a] & id_sets[b]
            assert len(overlap) == 0, f"Board leakage between {a} and {b}: {len(overlap)} shared ids"


def test_no_nans_infs_and_clean_padding(splits):
    for name, d in splits.items():
        for k, arr in d.items():
            if np.issubdtype(arr.dtype, np.floating):
                assert np.all(np.isfinite(arr)), f"Non-finite values in {name}.{k}"

        n_s = d["n_stones"]
        idx = np.arange(20)[None, :]
        pad_mask = idx >= n_s[:, None]
        assert np.all(d["pos"][pad_mask] == 0.0), f"Non-zero padded pos in {name}"
        assert np.all(d["theta"][pad_mask] == 0.0), f"Non-zero padded theta in {name}"
        assert np.all(d["radii"][pad_mask] == 0.0), f"Non-zero padded radii in {name}"


def test_active_stones_within_arena_and_low_timeout(splits):
    cfg = load_config()
    for name, d in splits.items():
        n_s = d["n_stones"]
        idx = np.arange(20)[None, :]
        active = idx < n_s[:, None]

        radii = d["radii"]
        dists = np.linalg.norm(d["pos"], axis=-1)
        assert np.all(dists[active] <= (cfg.arena_radius - radii[active]) + 1.0e-6), (
            f"Stone out of arena bounds in {name}"
        )
        assert np.all(radii[active] >= cfg.radius_min - 1.0e-6)
        assert np.all(radii[active] <= cfg.radius_max + 1.0e-6)

        timeout_pct = 100.0 * float(np.mean(d["timed_out"]))
        assert timeout_pct < 2.0, f"High timeout rate in {name}: {timeout_pct:.2f}%"
