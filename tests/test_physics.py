from __future__ import annotations

import math
import numpy as np
import pytest

from src.physics.config import load_config
from src.physics.engine import (
    compute_forces_torques,
    compute_potential_energy,
    generate_stable_board,
    simulate_system,
    static_t0_diagnostic,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _check_finite_difference(cfg, radii_list, seed: int) -> None:
    rng = np.random.default_rng(seed)
    eps_pos = 1.0e-7
    eps_ang = 1.0e-7

    for trial in range(5):
        n = len(radii_list)
        radii = np.array(radii_list, dtype=np.float64)
        pos = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            while True:
                p = rng.uniform(-0.10, 0.10, size=2)
                if i == 0 or np.all(np.linalg.norm(pos[:i] - p, axis=1) > (radii[:i] + radii[i] + 0.015)):
                    pos[i] = p
                    break
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n)

        forces, torques, _, _ = compute_forces_torques(pos, theta, cfg, radii=radii)

        fd_forces = np.zeros_like(forces)
        fd_torques = np.zeros_like(torques)

        for i in range(n):
            for d in range(2):
                p_plus = pos.copy()
                p_minus = pos.copy()
                p_plus[i, d] += eps_pos
                p_minus[i, d] -= eps_pos
                u_plus = compute_potential_energy(p_plus, theta, cfg, radii=radii)
                u_minus = compute_potential_energy(p_minus, theta, cfg, radii=radii)
                fd_forces[i, d] = -(u_plus - u_minus) / (2.0 * eps_pos)

            t_plus = theta.copy()
            t_minus = theta.copy()
            t_plus[i] += eps_ang
            t_minus[i] -= eps_ang
            u_plus = compute_potential_energy(pos, t_plus, cfg, radii=radii)
            u_minus = compute_potential_energy(pos, t_minus, cfg, radii=radii)
            fd_torques[i] = -(u_plus - u_minus) / (2.0 * eps_ang)

        np.testing.assert_allclose(forces, fd_forces, rtol=1.0e-5, atol=1.0e-12)
        np.testing.assert_allclose(torques, fd_torques, rtol=1.0e-5, atol=1.0e-13)


def test_forces_and_torques_match_finite_difference_potential(cfg):
    """Verify analytical F = -grad_p(U) and tau = -dU/dtheta for uniform stones."""
    _check_finite_difference(cfg, [cfg.magnet_radius] * 5, seed=7)


def test_heterogeneous_forces_and_torques_finite_difference(cfg):
    """Verify analytical F and tau against finite-difference potential for varied stone sizes."""
    _check_finite_difference(cfg, [0.0075, 0.0088, 0.0100, 0.0112, 0.0125], seed=29)


def test_newtons_third_law_sum_of_forces_zero(cfg):
    """Total magnetic force on an isolated heterogeneous system must vanish."""
    rng = np.random.default_rng(19)
    n = 10
    pos = np.column_stack([
        np.linspace(-0.11, 0.11, n),
        rng.uniform(-0.04, 0.04, size=n),
    ])
    theta = rng.uniform(0.0, 2.0 * math.pi, size=n)
    radii = rng.uniform(cfg.radius_min, cfg.radius_max, size=n)

    forces, _, _, _ = compute_forces_torques(pos, theta, cfg, radii=radii)
    net_force = np.sum(forces, axis=0)
    f_scale = np.max(np.linalg.norm(forces, axis=1))
    assert np.linalg.norm(net_force) <= 1.0e-12 * max(f_scale, 1.0)


def test_calibration_head_to_tail_critical_distance(cfg):
    """Reference head-to-tail pair stays static at 1.05 * d_crit and snaps at 0.95 * d_crit."""
    d_safe = 1.05 * cfg.d_crit
    pos_safe = np.array([[-d_safe / 2.0, 0.0], [d_safe / 2.0, 0.0]])
    theta = np.array([0.0, 0.0])
    res_safe = simulate_system(pos_safe, theta, cfg)
    assert not res_safe.exploded
    assert not res_safe.any_moved
    assert not res_safe.timed_out

    d_snap = 0.95 * cfg.d_crit
    pos_snap = np.array([[-d_snap / 2.0, 0.0], [d_snap / 2.0, 0.0]])
    res_snap = simulate_system(pos_snap, theta, cfg)
    assert res_snap.exploded
    assert res_snap.any_moved
    assert res_snap.colliding_pair == (0, 1)


def test_small_stone_moves_while_big_stone_stays_stuck(cfg):
    """At r = d_crit, a small stone slides into a big stone while the big stone moves much less."""
    d = cfg.d_crit
    pos = np.array([[-d / 2.0, 0.0], [d / 2.0, 0.0]])
    theta = np.array([0.0, 0.0])
    radii = np.array([cfg.radius_max, cfg.radius_min])  # #0 big (1.25cm), #1 small (0.75cm)

    res = simulate_system(pos, theta, cfg, radii=radii)
    assert res.exploded
    disp_big = float(np.linalg.norm(res.final_pos[0] - pos[0]))
    disp_small = float(np.linalg.norm(res.final_pos[1] - pos[1]))
    assert disp_small > 2.0 * disp_big


def test_repulsion_safe_slide(cfg):
    """Head-to-head pair at 0.85 * d_crit repels and settles safely."""
    d = 0.85 * cfg.d_crit
    pos = np.array([[-d / 2.0, 0.0], [d / 2.0, 0.0]])
    theta = np.array([0.0, math.pi])
    res = simulate_system(pos, theta, cfg)
    assert not res.exploded
    assert res.any_moved
    assert not res.timed_out
    final_dist = float(np.linalg.norm(res.final_pos[1] - res.final_pos[0]))
    assert final_dist > d


def test_multi_magnet_chain_reaction(cfg):
    """Placing #2 pushes #1 into #0, even though #0-#1 alone was stable."""
    # #0 and #1 alone at distance 0.048m > d_crit (0.042m) are stable
    pos_pair = np.array([[-0.024, 0.0], [0.024, 0.0]])
    theta_pair = np.array([0.0, 0.0])
    res_pair = simulate_system(pos_pair, theta_pair, cfg)
    assert not res_pair.exploded
    assert not res_pair.any_moved

    # Add #2 head-to-head with #1 at 0.035m < d_crit -> pushes #1 into #0
    pos_chain = np.array([[-0.024, 0.0], [0.024, 0.0], [0.059, 0.0]])
    theta_chain = np.array([0.0, 0.0, math.pi])
    res_chain = simulate_system(pos_chain, theta_chain, cfg)
    assert res_chain.exploded
    assert res_chain.colliding_pair == (0, 1)


def test_arena_boundary_containment(cfg):
    """Heterogeneous stones repelled toward arena wall stay within arena_radius - r_i."""
    radii = np.array([cfg.radius_min, cfg.radius_max])
    r_eff_1 = cfg.arena_radius - radii[1]
    pos = np.array([[r_eff_1 - 0.033, 0.0], [r_eff_1 - 0.005, 0.0]])
    theta = np.array([0.0, math.pi])
    res = simulate_system(pos, theta, cfg, radii=radii)
    assert not res.exploded
    dist_from_center = np.linalg.norm(res.final_pos, axis=1)
    assert np.all(dist_from_center <= (cfg.arena_radius - radii) + 1.0e-9)


def test_generate_stable_board_is_valid_equilibrium(cfg):
    """Generated heterogeneous boards must be inside arena, non-overlapping, and stationary."""
    rng = np.random.default_rng(101)
    for n_mag in (4, 10):
        pos, theta, radii = generate_stable_board(n_mag, cfg, rng, heterogeneous=True)
        assert pos.shape == (n_mag, 2)
        assert theta.shape == (n_mag,)
        assert radii.shape == (n_mag,)
        assert np.all((radii >= cfg.radius_min) & (radii <= cfg.radius_max))

        # Inside per-stone arena bounds
        assert np.all(np.linalg.norm(pos, axis=1) <= (cfg.arena_radius - radii) + 1.0e-9)

        # Non-overlapping with per-stone collision factor
        for i in range(n_mag):
            for j in range(i + 1, n_mag):
                min_d = (radii[i] + radii[j]) * cfg.collision_factor
                assert np.linalg.norm(pos[j] - pos[i]) > min_d

        # Static equilibrium check
        _, _, exceeds = static_t0_diagnostic(pos, theta, cfg, radii=radii)
        assert not exceeds
        res = simulate_system(pos, theta, cfg, radii=radii)
        assert not res.exploded
        assert not res.any_moved
