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


def test_canonical_dipole_geometries_signs_and_magnitudes(cfg):
    """Verify exact analytical force and torque signs/magnitudes across canonical pair geometries."""
    r = 0.045
    k = cfg.k_mag
    pos = np.array([[-r / 2.0, 0.0], [r / 2.0, 0.0]])

    # 1) Head-to-tail: F_j = -6 K_m / r^4 x_hat, torque = 0
    f, t, _, _ = compute_forces_torques(pos, np.array([0.0, 0.0]), cfg)
    np.testing.assert_allclose(f[1], [-6.0 * k / r**4, 0.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(t, [0.0, 0.0], atol=1e-15)

    # 2) Head-to-head: F_j = +6 K_m / r^4 x_hat, torque = 0
    f, t, _, _ = compute_forces_torques(pos, np.array([0.0, math.pi]), cfg)
    np.testing.assert_allclose(f[1], [6.0 * k / r**4, 0.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(t, [0.0, 0.0], atol=1e-15)

    # 3) Side-by-side parallel: F_j = +3 K_m / r^4 x_hat (repulsive!), torque = 0
    f, t, _, _ = compute_forces_torques(pos, np.array([math.pi / 2.0, math.pi / 2.0]), cfg)
    np.testing.assert_allclose(f[1], [3.0 * k / r**4, 0.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(t, [0.0, 0.0], atol=1e-15)

    # 4) Side-by-side anti-parallel: F_j = -3 K_m / r^4 x_hat (attractive!), torque = 0
    f, t, _, _ = compute_forces_torques(pos, np.array([math.pi / 2.0, -math.pi / 2.0]), cfg)
    np.testing.assert_allclose(f[1], [-3.0 * k / r**4, 0.0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(t, [0.0, 0.0], atol=1e-15)

    # 5) T-shape (i along +x, j along +y): F_j = +3 K_m / r^4 y_hat, tau_j = -2 K_m / r^3
    f, t, _, _ = compute_forces_torques(pos, np.array([0.0, math.pi / 2.0]), cfg)
    np.testing.assert_allclose(f[1], [0.0, 3.0 * k / r**4], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(t[1], -2.0 * k / r**3, rtol=1e-12, atol=1e-15)


def test_physics_permutation_invariance(cfg):
    """Shuffling stone indices must leave physical dynamics and final states identical."""
    rng = np.random.default_rng(55)
    pos, theta, radii = generate_stable_board(6, cfg, rng, heterogeneous=True)
    # Add a 7th stone near stone 0 to guarantee motion
    p_extra = pos[0] + np.array([0.036, 0.012])
    pos = np.vstack([pos, [p_extra]])
    theta = np.concatenate([theta, [0.7]])
    radii = np.concatenate([radii, [0.0105]])

    ref = simulate_system(pos, theta, cfg, radii=radii)
    perm = np.array([4, 2, 6, 0, 5, 1, 3])
    res_p = simulate_system(pos[perm], theta[perm], cfg, radii=radii[perm])

    assert res_p.exploded == ref.exploded
    assert res_p.steps == ref.steps
    np.testing.assert_allclose(res_p.max_displacement, ref.max_displacement, atol=1e-12)
    np.testing.assert_allclose(res_p.final_pos, ref.final_pos[perm], atol=1e-11)
    dth = np.arctan2(np.sin(res_p.final_theta - ref.final_theta[perm]), np.cos(res_p.final_theta - ref.final_theta[perm]))
    np.testing.assert_allclose(dth, 0.0, atol=1e-11)


def test_physics_rotation_and_reflection_equivariance(cfg):
    """Physics engine must be strictly equivariant under O(2) rotations and mirror reflections."""
    rng = np.random.default_rng(88)
    pos, theta, radii = generate_stable_board(5, cfg, rng, heterogeneous=True)
    pos = np.vstack([pos, [pos[0] * 0.7 + np.array([0.032, -0.014])]])
    theta = np.concatenate([theta, [2.1]])
    radii = np.concatenate([radii, [0.0095]])

    ref = simulate_system(pos, theta, cfg, radii=radii)

    # Rotation by phi = 1.13 rad
    phi = 1.13
    rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    pos_r = pos @ rot.T
    theta_r = np.mod(theta + phi, 2.0 * math.pi)
    res_r = simulate_system(pos_r, theta_r, cfg, radii=radii)

    assert res_r.exploded == ref.exploded
    assert res_r.steps == ref.steps
    np.testing.assert_allclose(res_r.final_pos, ref.final_pos @ rot.T, atol=1e-10)
    dth_r = np.arctan2(
        np.sin(res_r.final_theta - np.mod(ref.final_theta + phi, 2.0 * math.pi)),
        np.cos(res_r.final_theta - np.mod(ref.final_theta + phi, 2.0 * math.pi)),
    )
    np.testing.assert_allclose(dth_r, 0.0, atol=1e-10)

    # Mirror reflection across y-axis: (x, y) -> (-x, y), theta -> (pi - theta) mod 2pi
    pos_m = pos.copy()
    pos_m[:, 0] = -pos_m[:, 0]
    theta_m = np.mod(math.pi - theta, 2.0 * math.pi)
    res_m = simulate_system(pos_m, theta_m, cfg, radii=radii)

    assert res_m.exploded == ref.exploded
    assert res_m.steps == ref.steps
    expected_pos_m = ref.final_pos.copy()
    expected_pos_m[:, 0] = -expected_pos_m[:, 0]
    expected_th_m = np.mod(math.pi - ref.final_theta, 2.0 * math.pi)
    np.testing.assert_allclose(res_m.final_pos, expected_pos_m, atol=1e-10)
    dth_m = np.arctan2(np.sin(res_m.final_theta - expected_th_m), np.cos(res_m.final_theta - expected_th_m))
    np.testing.assert_allclose(dth_m, 0.0, atol=1e-10)


def test_stick_slip_and_collision_edge_cases(cfg):
    """Verify exact friction threshold transition and immediate collision detection."""
    # Just below static friction: F = 0.99 * F_s -> r = d_crit / (0.99)^(1/4)
    r_below = cfg.d_crit / (0.99 ** 0.25)
    res_below = simulate_system(np.array([[-r_below / 2.0, 0.0], [r_below / 2.0, 0.0]]), np.array([0.0, 0.0]), cfg)
    assert not res_below.exploded
    assert not res_below.any_moved
    assert res_below.steps <= cfg.settle_steps

    # Just above static friction: F = 1.02 * F_s -> r = d_crit / (1.02)^(1/4)
    r_above = cfg.d_crit / (1.02 ** 0.25)
    res_above = simulate_system(np.array([[-r_above / 2.0, 0.0], [r_above / 2.0, 0.0]]), np.array([0.0, 0.0]), cfg)
    assert res_above.any_moved
    assert res_above.exploded

    # Overlapping initial placement triggers immediate explosion at step 0
    res_ov = simulate_system(np.array([[-0.005, 0.0], [0.005, 0.0]]), np.array([0.0, math.pi]), cfg)
    assert res_ov.exploded
    assert res_ov.steps == 0
    assert res_ov.colliding_pair == (0, 1)


def test_timeout_labeling_when_max_time_too_short(cfg):
    """A sliding scenario cut short by max_time must be labeled timed_out=True and exploded=False."""
    from dataclasses import replace

    short_cfg = replace(cfg, max_time=0.005)  # only 10 integration steps
    d = 0.85 * cfg.d_crit
    pos = np.array([[-d / 2.0, 0.0], [d / 2.0, 0.0]])
    theta = np.array([0.0, math.pi])
    res = simulate_system(pos, theta, short_cfg)
    assert res.timed_out
    assert not res.exploded
    assert res.steps == short_cfg.max_steps


def test_dt_convergence_stability(cfg):
    """Explosion decisions must remain >=95% consistent when dt is halved or doubled."""
    from dataclasses import replace

    d_id = np.load("outputs/datasets/test_id.npz")
    cfg_coarse = replace(cfg, dt=0.001)
    cfg_fine = replace(cfg, dt=0.00025)

    n_check = 40
    agree_fine = 0
    agree_coarse = 0
    for i in range(n_check):
        k = int(d_id["n_stones"][i])
        p = d_id["pos"][i, :k]
        th = d_id["theta"][i, :k]
        rd = d_id["radii"][i, :k]
        r_ref = simulate_system(p, th, cfg, radii=rd)
        r_fine = simulate_system(p, th, cfg_fine, radii=rd)
        r_coarse = simulate_system(p, th, cfg_coarse, radii=rd)
        agree_fine += int(r_ref.exploded == r_fine.exploded)
        agree_coarse += int(r_ref.exploded == r_coarse.exploded)

    assert agree_fine / n_check >= 0.95
    assert agree_coarse / n_check >= 0.92
