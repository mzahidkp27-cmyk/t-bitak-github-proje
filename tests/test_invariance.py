from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.models.features import MAX_N, extract_tabular_features
from src.models.gnn_model import load_trained_gnn, predict_gnn_probs
from src.physics.config import load_config


def _make_test_samples(n_samples: int = 8):
    d = np.load(Path("outputs/datasets/test_id.npz"))
    return (
        d["pos"][:n_samples].copy(),
        d["theta"][:n_samples].copy(),
        d["radii"][:n_samples].copy(),
        d["n_stones"][:n_samples].copy(),
    )


def _rotate_samples(pos: np.ndarray, theta: np.ndarray, n_stones: np.ndarray, angle_rad: float):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pos_r = np.zeros_like(pos)
    theta_r = np.zeros_like(theta)
    for i in range(pos.shape[0]):
        k = int(n_stones[i])
        pos_r[i, :k] = pos[i, :k] @ rot.T
        theta_r[i, :k] = np.mod(theta[i, :k] + angle_rad, 2.0 * math.pi)
    return pos_r, theta_r


def _reflect_samples(pos: np.ndarray, theta: np.ndarray, n_stones: np.ndarray):
    pos_m = pos.copy()
    theta_m = theta.copy()
    for i in range(pos.shape[0]):
        k = int(n_stones[i])
        pos_m[i, :k, 0] = -pos_m[i, :k, 0]
        theta_m[i, :k] = np.mod(math.pi - theta_m[i, :k], 2.0 * math.pi)
    return pos_m, theta_m


def test_tabular_features_and_lgbm_are_o2_and_board_permutation_invariant():
    """Verify LightGBM features & predictions are invariant to board-order, rotation, and reflection."""
    cfg = load_config()
    lgbm = joblib.load(Path("outputs/models/lightgbm.joblib"))
    pos, theta, radii, n_stones = _make_test_samples(8)
    rng = np.random.default_rng(7)

    X_ref, _ = extract_tabular_features(pos, theta, radii, n_stones, cfg)
    p_ref = lgbm.predict_proba(X_ref)[:, 1]

    # 1) Permute existing board stones [0 .. k-2], keeping candidate at k-1
    pos_p, theta_p, radii_p = pos.copy(), theta.copy(), radii.copy()
    for i in range(pos.shape[0]):
        k = int(n_stones[i])
        perm = rng.permutation(k - 1)
        pos_p[i, : k - 1] = pos[i, perm]
        theta_p[i, : k - 1] = theta[i, perm]
        radii_p[i, : k - 1] = radii[i, perm]
    X_p, _ = extract_tabular_features(pos_p, theta_p, radii_p, n_stones, cfg)
    p_p = lgbm.predict_proba(X_p)[:, 1]
    np.testing.assert_allclose(X_p, X_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(p_p, p_ref, atol=1e-4)

    # 2) Arbitrary rotations around arena center
    for deg in (37.0, 143.0, 270.0):
        pos_r, theta_r = _rotate_samples(pos, theta, n_stones, math.radians(deg))
        X_r, _ = extract_tabular_features(pos_r, theta_r, radii, n_stones, cfg)
        p_r = lgbm.predict_proba(X_r)[:, 1]
        np.testing.assert_allclose(X_r, X_ref, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(p_r, p_ref, atol=1e-3)

    # 3) Mirror reflection across y-axis
    pos_m, theta_m = _reflect_samples(pos, theta, n_stones)
    X_m, _ = extract_tabular_features(pos_m, theta_m, radii, n_stones, cfg)
    p_m = lgbm.predict_proba(X_m)[:, 1]
    np.testing.assert_allclose(X_m, X_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(p_m, p_ref, atol=1e-3)


def test_gnn_is_so2_rotation_and_full_node_permutation_invariant():
    """Verify trained MaglyGNN is invariant to SO(2) rotations and FULL node permutations."""
    cfg = load_config()
    model, device, _ = load_trained_gnn()
    pos, theta, radii, n_stones = _make_test_samples(8)
    rng = np.random.default_rng(19)

    p_ref = predict_gnn_probs(pos, theta, radii, n_stones, model, cfg, device)

    # 1) Arbitrary rotations around arena center
    for deg in (37.0, 143.0, 270.0):
        pos_r, theta_r = _rotate_samples(pos, theta, n_stones, math.radians(deg))
        p_r = predict_gnn_probs(pos_r, theta_r, radii, n_stones, model, cfg, device)
        np.testing.assert_allclose(p_r, p_ref, atol=1e-4)

    # 2) FULL node permutation (note: candidate is marked inside feature slot 2, so even moving
    # candidate out of slot k-1 keeps graph identical!)
    from src.models.features import extract_graph_tensors
    import torch

    nf_ref, ef_ref, nm_ref = extract_graph_tensors(pos, theta, radii, n_stones, cfg)
    nf_p = np.zeros_like(nf_ref)
    ef_p = np.zeros_like(ef_ref)
    nm_p = np.zeros_like(nm_ref)

    for i in range(pos.shape[0]):
        k = int(n_stones[i])
        perm = rng.permutation(k)
        nf_p[i, :k] = nf_ref[i, perm]
        nm_p[i, :k] = nm_ref[i, perm]
        ef_p[i, :k, :k] = ef_ref[i, np.ix_(perm, perm)[0], np.ix_(perm, perm)[1]]

    model.eval()
    with torch.no_grad():
        logits_ref = model(
            torch.from_numpy(nf_ref).to(device),
            torch.from_numpy(ef_ref).to(device),
            torch.from_numpy(nm_ref).to(device),
        )
        logits_p = model(
            torch.from_numpy(nf_p).to(device),
            torch.from_numpy(ef_p).to(device),
            torch.from_numpy(nm_p).to(device),
        )
        probs_ref = torch.sigmoid(logits_ref).cpu().numpy()
        probs_p = torch.sigmoid(logits_p).cpu().numpy()

    np.testing.assert_allclose(probs_p, probs_ref, atol=1e-4)


def test_gnn_reflection_behavior_and_symmetrized_o2_mode():
    """Document raw GNN reflection asymmetry and verify exact O(2) invariance with symmetrization."""
    cfg = load_config()
    model, device, _ = load_trained_gnn()
    pos, theta, radii, n_stones = _make_test_samples(16)
    pos_m, theta_m = _reflect_samples(pos, theta, n_stones)

    # Raw model predictions (honest measurement of signed-cross-product sensitivity)
    p_raw = predict_gnn_probs(pos, theta, radii, n_stones, model, cfg, device, symmetrize_reflection=False)
    p_raw_m = predict_gnn_probs(pos_m, theta_m, radii, n_stones, model, cfg, device, symmetrize_reflection=False)
    raw_max_diff = float(np.max(np.abs(p_raw - p_raw_m)))
    assert np.isfinite(raw_max_diff)

    # Symmetrized O(2) inference mode must be EXACTLY mirror-invariant
    p_sym = predict_gnn_probs(pos, theta, radii, n_stones, model, cfg, device, symmetrize_reflection=True)
    p_sym_m = predict_gnn_probs(pos_m, theta_m, radii, n_stones, model, cfg, device, symmetrize_reflection=True)
    np.testing.assert_allclose(p_sym_m, p_sym, atol=1e-5)
    print(f"\n[Reflection Audit] Raw GNN max |p - p_mirror| = {raw_max_diff:.4f} | Symmetrized max diff = {float(np.max(np.abs(p_sym - p_sym_m))):.2e}")
