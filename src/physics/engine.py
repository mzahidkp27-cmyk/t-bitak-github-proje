from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src.physics.config import PhysicsConfig

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - fallback when numba is unavailable
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator


TWO_PI = 2.0 * math.pi
MOVE_DISP_THRESHOLD = 0.0005  # 0.5 mm
MOVE_ANGLE_THRESHOLD = 0.05   # ~2.9 degrees


@dataclass
class SimulationResult:
    """Structured outcome of a single 2D magnetic dipole simulation."""

    exploded: bool
    timed_out: bool
    steps: int
    sim_time_s: float
    wall_time_ms: float
    final_pos: np.ndarray
    final_theta: np.ndarray
    radii: np.ndarray
    colliding_pair: Tuple[int, int]
    any_moved: bool
    max_displacement: float
    max_angle_change: float
    trajectory: Optional[np.ndarray] = None  # Shape: (T, N, 3) -> (x, y, theta)


def _resolve_radii(n: int, cfg: PhysicsConfig, radii: Optional[np.ndarray]) -> np.ndarray:
    if radii is None:
        return np.full(n, cfg.magnet_radius, dtype=np.float64)
    arr = np.ascontiguousarray(radii, dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"Expected radii shape ({n},), got {arr.shape}")
    return arr


@njit(cache=True)
def _wrap_angle_diff(a: float, b: float) -> float:
    d = a - b
    return abs(math.atan2(math.sin(d), math.cos(d)))


@njit(cache=True)
def _compute_forces_torques_kernel(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    dipole_scales: np.ndarray,
    k_mag: float,
    collision_factor: float,
    forces: np.ndarray,
    torques: np.ndarray,
) -> Tuple[float, int, int]:
    """Compute exact 2D magnetic dipole-dipole forces and torques for heterogeneous stones.

    Returns:
        (min_clearance, ci, cj) where clearance = r_ij - (r_i + r_j) * collision_factor.
    """
    n = pos.shape[0]
    for i in range(n):
        forces[i, 0] = 0.0
        forces[i, 1] = 0.0
        torques[i] = 0.0

    min_clearance = 1.0e18
    ci = -1
    cj = -1

    for i in range(n):
        ux_i = math.cos(theta[i])
        uy_i = math.sin(theta[i])
        xi = pos[i, 0]
        yi = pos[i, 1]
        ri = radii[i]
        qi = dipole_scales[i]

        for j in range(i + 1, n):
            rx = pos[j, 0] - xi
            ry = pos[j, 1] - yi
            r2 = rx * rx + ry * ry
            r = math.sqrt(r2)

            clearance = r - (ri + radii[j]) * collision_factor
            if clearance < min_clearance:
                min_clearance = clearance
                ci = i
                cj = j

            if r < 1.0e-6:
                r = 1.0e-6
                r2 = 1.0e-12
                rx_hat = 1.0
                ry_hat = 0.0
            else:
                inv_r = 1.0 / r
                rx_hat = rx * inv_r
                ry_hat = ry * inv_r

            ux_j = math.cos(theta[j])
            uy_j = math.sin(theta[j])

            di = ux_i * rx_hat + uy_i * ry_hat
            dj = ux_j * rx_hat + uy_j * ry_hat
            dij = ux_i * ux_j + uy_i * uy_j

            k_ij = k_mag * qi * dipole_scales[j]
            inv_r3 = 1.0 / (r2 * r)
            inv_r4 = inv_r3 / r

            # Force on j due to i: (3*K_ij / r^4) * [di*u_j + dj*u_i + (dij - 5*di*dj)*r_hat]
            coef_f = 3.0 * k_ij * inv_r4
            term_r = dij - 5.0 * di * dj
            fx = coef_f * (di * ux_j + dj * ux_i + term_r * rx_hat)
            fy = coef_f * (di * uy_j + dj * uy_i + term_r * ry_hat)

            forces[j, 0] += fx
            forces[j, 1] += fy
            forces[i, 0] -= fx
            forces[i, 1] -= fy

            # Torques:
            # tau_{i->j} = (K_ij / r^3) * [3*di*(u_j x r_hat)_z - (u_j x u_i)_z]
            # tau_{j->i} = (K_ij / r^3) * [3*dj*(u_i x r_hat)_z - (u_i x u_j)_z]
            coef_t = k_ij * inv_r3
            uj_cross_r = ux_j * ry_hat - uy_j * rx_hat
            ui_cross_r = ux_i * ry_hat - uy_i * rx_hat
            uj_cross_ui = ux_j * uy_i - uy_j * ux_i

            torques[j] += coef_t * (3.0 * di * uj_cross_r - uj_cross_ui)
            torques[i] += coef_t * (3.0 * dj * ui_cross_r + uj_cross_ui)

    return min_clearance, ci, cj


@njit(cache=True)
def _compute_potential_energy_kernel(
    pos: np.ndarray,
    theta: np.ndarray,
    dipole_scales: np.ndarray,
    k_mag: float,
) -> float:
    n = pos.shape[0]
    energy = 0.0
    for i in range(n):
        ux_i = math.cos(theta[i])
        uy_i = math.sin(theta[i])
        xi = pos[i, 0]
        yi = pos[i, 1]
        qi = dipole_scales[i]
        for j in range(i + 1, n):
            rx = pos[j, 0] - xi
            ry = pos[j, 1] - yi
            r2 = rx * rx + ry * ry
            r = math.sqrt(r2)
            if r < 1.0e-6:
                r = 1.0e-6
            inv_r = 1.0 / r
            rx_hat = rx * inv_r
            ry_hat = ry * inv_r

            ux_j = math.cos(theta[j])
            uy_j = math.sin(theta[j])

            di = ux_i * rx_hat + uy_i * ry_hat
            dj = ux_j * rx_hat + uy_j * ry_hat
            dij = ux_i * ux_j + uy_i * uy_j

            k_ij = k_mag * qi * dipole_scales[j]
            energy += k_ij * (inv_r * inv_r * inv_r) * (dij - 3.0 * di * dj)
    return energy


@njit(cache=True)
def _simulate_kernel(
    init_pos: np.ndarray,
    init_theta: np.ndarray,
    radii: np.ndarray,
    masses: np.ndarray,
    inertias: np.ndarray,
    dipole_scales: np.ndarray,
    f_statics: np.ndarray,
    f_kinetics: np.ndarray,
    tau_statics: np.ndarray,
    tau_kinetics: np.ndarray,
    k_mag: float,
    arena_radius: float,
    wall_restitution: float,
    collision_factor: float,
    dt: float,
    max_steps: int,
    v_eps: float,
    omega_eps: float,
    settle_steps: int,
    record_stride: int,
    traj: np.ndarray,
) -> Tuple[bool, bool, int, int, int, np.ndarray, np.ndarray, float, float, int]:
    """Run stick-slip Coulomb friction + semi-implicit Euler simulation for heterogeneous stones."""
    n = init_pos.shape[0]
    pos = init_pos.copy()
    theta = init_theta.copy()
    vel = np.zeros((n, 2), dtype=np.float64)
    omega = np.zeros(n, dtype=np.float64)
    forces = np.zeros((n, 2), dtype=np.float64)
    torques = np.zeros(n, dtype=np.float64)

    exploded = False
    timed_out = False
    ci = -1
    cj = -1
    steps_taken = 0
    static_count = 0

    record = record_stride > 0
    max_frames = traj.shape[0]
    frame_idx = 0

    if record and max_frames > 0:
        for i in range(n):
            traj[0, i, 0] = pos[i, 0]
            traj[0, i, 1] = pos[i, 1]
            traj[0, i, 2] = theta[i]
        frame_idx = 1

    if n < 2:
        return False, False, 0, -1, -1, pos, theta, 0.0, 0.0, frame_idx

    for step in range(1, max_steps + 1):
        min_clearance, ci_step, cj_step = _compute_forces_torques_kernel(
            pos, theta, radii, dipole_scales, k_mag, collision_factor, forces, torques
        )

        if min_clearance <= 0.0:
            exploded = True
            ci = ci_step
            cj = cj_step
            steps_taken = step - 1
            if record and frame_idx < max_frames:
                for i in range(n):
                    traj[frame_idx, i, 0] = pos[i, 0]
                    traj[frame_idx, i, 1] = pos[i, 1]
                    traj[frame_idx, i, 2] = theta[i]
                frame_idx += 1
            break

        all_static = True

        for i in range(n):
            inv_mass = 1.0 / masses[i]
            inv_inertia = 1.0 / inertias[i]
            f_s = f_statics[i]
            f_k = f_kinetics[i]
            tau_s = tau_statics[i]
            tau_k = tau_kinetics[i]
            dv_fric = f_k * inv_mass * dt
            domega_fric = tau_k * inv_inertia * dt
            r_eff_i = arena_radius - radii[i]

            # --- Translational stick-slip update ---
            vx = vel[i, 0]
            vy = vel[i, 1]
            fx = forces[i, 0]
            fy = forces[i, 1]
            speed = math.sqrt(vx * vx + vy * vy)

            if speed <= v_eps:
                f_mag = math.sqrt(fx * fx + fy * fy)
                if f_mag <= f_s:
                    vx = 0.0
                    vy = 0.0
                else:
                    scale = (f_mag - f_k) / f_mag
                    vx = fx * scale * inv_mass * dt
                    vy = fy * scale * inv_mass * dt
                    all_static = False
            else:
                vtx = vx + fx * inv_mass * dt
                vty = vy + fy * inv_mass * dt
                vt_mag = math.sqrt(vtx * vtx + vty * vty)
                if vt_mag <= dv_fric:
                    vx = 0.0
                    vy = 0.0
                else:
                    s = (vt_mag - dv_fric) / vt_mag
                    vx = vtx * s
                    vy = vty * s
                    all_static = False

            # Update position
            px = pos[i, 0] + vx * dt
            py = pos[i, 1] + vy * dt

            # Circular arena boundary containment & damped radial bounce
            pr = math.sqrt(px * px + py * py)
            if pr > r_eff_i:
                nx = px / pr
                ny = py / pr
                px = nx * r_eff_i
                py = ny * r_eff_i
                vr = vx * nx + vy * ny
                if vr > 0.0:
                    vx -= (1.0 + wall_restitution) * vr * nx
                    vy -= (1.0 + wall_restitution) * vr * ny

            pos[i, 0] = px
            pos[i, 1] = py
            vel[i, 0] = vx
            vel[i, 1] = vy

            # --- Rotational stick-slip update ---
            w = omega[i]
            tau = torques[i]
            if abs(w) <= omega_eps:
                if abs(tau) <= tau_s:
                    w = 0.0
                else:
                    tau_net = tau - tau_k if tau > 0.0 else tau + tau_k
                    w = tau_net * inv_inertia * dt
                    all_static = False
            else:
                wt = w + tau * inv_inertia * dt
                if abs(wt) <= domega_fric:
                    w = 0.0
                else:
                    w = wt - domega_fric if wt > 0.0 else wt + domega_fric
                    all_static = False

            th = theta[i] + w * dt
            th = th % TWO_PI
            if th < 0.0:
                th += TWO_PI
            theta[i] = th
            omega[i] = w

        steps_taken = step

        if record and (step % record_stride == 0) and frame_idx < max_frames:
            for i in range(n):
                traj[frame_idx, i, 0] = pos[i, 0]
                traj[frame_idx, i, 1] = pos[i, 1]
                traj[frame_idx, i, 2] = theta[i]
            frame_idx += 1

        if all_static:
            static_count += 1
            if static_count >= settle_steps:
                break
        else:
            static_count = 0
    else:
        timed_out = True

    if record and frame_idx < max_frames:
        for i in range(n):
            traj[frame_idx, i, 0] = pos[i, 0]
            traj[frame_idx, i, 1] = pos[i, 1]
            traj[frame_idx, i, 2] = theta[i]
        frame_idx += 1

    max_disp = 0.0
    max_ang = 0.0
    for i in range(n):
        dx = pos[i, 0] - init_pos[i, 0]
        dy = pos[i, 1] - init_pos[i, 1]
        d = math.sqrt(dx * dx + dy * dy)
        if d > max_disp:
            max_disp = d
        da = _wrap_angle_diff(theta[i], init_theta[i])
        if da > max_ang:
            max_ang = da

    return exploded, timed_out, steps_taken, ci, cj, pos, theta, max_disp, max_ang, frame_idx


def compute_forces_torques(
    pos: np.ndarray,
    theta: np.ndarray,
    cfg: PhysicsConfig,
    radii: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[int, int]]:
    """Compute exact 2D magnetic dipole forces and torques for heterogeneous stones."""
    pos_arr = np.ascontiguousarray(pos, dtype=np.float64)
    theta_arr = np.ascontiguousarray(theta, dtype=np.float64)
    n = pos_arr.shape[0]
    radii_arr = _resolve_radii(n, cfg, radii)
    _, _, dipole_scales, _, _, _, _ = cfg.magnet_properties(radii_arr)

    forces = np.zeros((n, 2), dtype=np.float64)
    torques = np.zeros(n, dtype=np.float64)
    min_clearance, ci, cj = _compute_forces_torques_kernel(
        pos_arr, theta_arr, radii_arr, dipole_scales, cfg.k_mag, cfg.collision_factor, forces, torques
    )
    return forces, torques, float(min_clearance), (int(ci), int(cj))


def compute_potential_energy(
    pos: np.ndarray,
    theta: np.ndarray,
    cfg: PhysicsConfig,
    radii: Optional[np.ndarray] = None,
) -> float:
    """Compute total pairwise magnetic dipole-dipole potential energy (J)."""
    pos_arr = np.ascontiguousarray(pos, dtype=np.float64)
    theta_arr = np.ascontiguousarray(theta, dtype=np.float64)
    n = pos_arr.shape[0]
    radii_arr = _resolve_radii(n, cfg, radii)
    _, _, dipole_scales, _, _, _, _ = cfg.magnet_properties(radii_arr)
    return float(_compute_potential_energy_kernel(pos_arr, theta_arr, dipole_scales, cfg.k_mag))


def simulate_system(
    pos: np.ndarray,
    theta: np.ndarray,
    cfg: PhysicsConfig,
    radii: Optional[np.ndarray] = None,
    record_trajectory: bool = False,
    record_stride: int = 10,
) -> SimulationResult:
    """Simulate a 2D magnetic dipole configuration until explosion, equilibrium, or timeout."""
    pos_arr = np.ascontiguousarray(pos, dtype=np.float64)
    theta_arr = np.ascontiguousarray(theta, dtype=np.float64)
    n = pos_arr.shape[0]
    radii_arr = _resolve_radii(n, cfg, radii)
    masses, inertias, dipole_scales, f_statics, f_kinetics, tau_statics, tau_kinetics = (
        cfg.magnet_properties(radii_arr)
    )

    max_steps = cfg.max_steps
    if record_trajectory:
        stride = max(1, int(record_stride))
        max_frames = (max_steps // stride) + 3
        traj_buf = np.zeros((max_frames, n, 3), dtype=np.float64)
    else:
        stride = 0
        traj_buf = np.zeros((1, 1, 3), dtype=np.float64)

    t0 = time.perf_counter()
    (
        exploded,
        timed_out,
        steps,
        ci,
        cj,
        final_pos,
        final_theta,
        max_disp,
        max_ang,
        frame_idx,
    ) = _simulate_kernel(
        pos_arr,
        theta_arr,
        radii_arr,
        masses,
        inertias,
        dipole_scales,
        f_statics,
        f_kinetics,
        tau_statics,
        tau_kinetics,
        cfg.k_mag,
        cfg.arena_radius,
        cfg.wall_restitution,
        cfg.collision_factor,
        cfg.dt,
        max_steps,
        cfg.v_eps,
        cfg.omega_eps,
        cfg.settle_steps,
        stride,
        traj_buf,
    )
    wall_time_ms = (time.perf_counter() - t0) * 1000.0

    any_moved = (max_disp > MOVE_DISP_THRESHOLD) or (max_ang > MOVE_ANGLE_THRESHOLD)
    trajectory = traj_buf[:frame_idx].copy() if record_trajectory else None

    return SimulationResult(
        exploded=bool(exploded),
        timed_out=bool(timed_out),
        steps=int(steps),
        sim_time_s=float(steps) * cfg.dt,
        wall_time_ms=float(wall_time_ms),
        final_pos=final_pos,
        final_theta=final_theta,
        radii=radii_arr.copy(),
        colliding_pair=(int(ci), int(cj)),
        any_moved=bool(any_moved),
        max_displacement=float(max_disp),
        max_angle_change=float(max_ang),
        trajectory=trajectory,
    )


def warmup_engine(cfg: PhysicsConfig) -> None:
    """Trigger Numba JIT compilation before timing benchmarks."""
    pos = np.array([[-0.030, 0.0], [0.030, 0.0]], dtype=np.float64)
    theta = np.array([0.0, 0.0], dtype=np.float64)
    radii = np.array([cfg.radius_min, cfg.radius_max], dtype=np.float64)
    simulate_system(pos, theta, cfg, radii=radii, record_trajectory=False)
    compute_potential_energy(pos, theta, cfg, radii=radii)


def static_t0_diagnostic(
    pos: np.ndarray,
    theta: np.ndarray,
    cfg: PhysicsConfig,
    radii: Optional[np.ndarray] = None,
) -> Tuple[float, float, bool]:
    """Compute naive t=0 static friction ratios: (max_F/F_s, max_tau/tau_s, exceeds_static)."""
    pos_arr = np.ascontiguousarray(pos, dtype=np.float64)
    n = pos_arr.shape[0]
    radii_arr = _resolve_radii(n, cfg, radii)
    _, _, _, f_statics, _, tau_statics, _ = cfg.magnet_properties(radii_arr)

    forces, torques, min_clearance, _ = compute_forces_torques(pos_arr, theta, cfg, radii=radii_arr)
    if n < 2:
        return 0.0, 0.0, False
    f_mags = np.linalg.norm(forces, axis=1)
    max_f_ratio = float(np.max(f_mags / f_statics))
    max_tau_ratio = float(np.max(np.abs(torques) / tau_statics))
    exceeds = (
        (min_clearance <= 0.0)
        or (max_f_ratio > 1.0)
        or (max_tau_ratio > 1.0)
    )
    return max_f_ratio, max_tau_ratio, bool(exceeds)


def sample_candidate_placement(
    board_pos: np.ndarray,
    board_radii: np.ndarray,
    cfg: PhysicsConfig,
    rng: np.random.Generator,
    cand_radius: Optional[float] = None,
    near_prob: float = 0.6,
    max_attempts: int = 200,
    near_max_scale: float = 1.55,
) -> Optional[Tuple[float, float, float, float]]:
    """Sample a legal non-overlapping (x, y, theta, radius) inside the circular arena."""
    r_c = (
        float(rng.uniform(cfg.radius_min, cfg.radius_max))
        if cand_radius is None
        else float(cand_radius)
    )
    r_max = (cfg.arena_radius - r_c) * 0.995
    n = board_pos.shape[0]
    min_seps = 1.05 * (board_radii + r_c) if n > 0 else np.zeros(0, dtype=np.float64)
    min_seps2 = min_seps * min_seps

    for _ in range(max_attempts):
        if n > 0 and rng.random() < near_prob:
            idx = int(rng.integers(0, n))
            r_low = 1.08 * float(board_radii[idx] + r_c)
            r_high = max(r_low + 0.005, near_max_scale * cfg.d_crit)
            rad = float(rng.uniform(r_low, r_high))
            ang = float(rng.uniform(0.0, TWO_PI))
            x = float(board_pos[idx, 0] + rad * math.cos(ang))
            y = float(board_pos[idx, 1] + rad * math.sin(ang))
            if x * x + y * y > r_max * r_max:
                continue
        else:
            rad = r_max * math.sqrt(float(rng.random()))
            ang = float(rng.uniform(0.0, TWO_PI))
            x = rad * math.cos(ang)
            y = rad * math.sin(ang)

        if n > 0:
            dx = board_pos[:, 0] - x
            dy = board_pos[:, 1] - y
            if np.any(dx * dx + dy * dy <= min_seps2):
                continue

        theta = float(rng.uniform(0.0, TWO_PI))
        return x, y, theta, r_c

    return None


def generate_stable_board(
    n_magnets: int,
    cfg: PhysicsConfig,
    rng: np.random.Generator,
    heterogeneous: bool = True,
    max_attempts_per_magnet: int = 80,
    max_restarts: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic equilibrium board by sequentially placing and settling stones."""
    if n_magnets <= 0:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )

    fixed_r = None if heterogeneous else cfg.magnet_radius

    for _restart in range(max_restarts):
        pos = np.zeros((0, 2), dtype=np.float64)
        theta = np.zeros((0,), dtype=np.float64)
        radii = np.zeros((0,), dtype=np.float64)
        board_ok = True

        for k in range(n_magnets):
            placed = False
            near_p = 0.0 if k == 0 else (0.25 if k >= 10 else 0.35)
            for _attempt in range(max_attempts_per_magnet):
                cand = sample_candidate_placement(
                    pos,
                    radii,
                    cfg,
                    rng,
                    cand_radius=fixed_r,
                    near_prob=near_p,
                )
                if cand is None:
                    continue
                cx, cy, cth, cr = cand
                if k == 0:
                    pos = np.array([[cx, cy]], dtype=np.float64)
                    theta = np.array([cth], dtype=np.float64)
                    radii = np.array([cr], dtype=np.float64)
                    placed = True
                    break

                cand_pos = np.vstack([pos, [[cx, cy]]])
                cand_theta = np.concatenate([theta, [cth]])
                cand_radii = np.concatenate([radii, [cr]])

                res = simulate_system(
                    cand_pos, cand_theta, cfg, radii=cand_radii, record_trajectory=False
                )
                if not res.exploded and not res.timed_out:
                    pos = res.final_pos
                    theta = res.final_theta
                    radii = cand_radii
                    placed = True
                    break

            if not placed:
                board_ok = False
                break

        if board_ok:
            return pos, theta, radii

    raise RuntimeError(
        f"Failed to generate a stable board with n_magnets={n_magnets} "
        f"after {max_restarts} restarts."
    )
