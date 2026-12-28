from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from src.physics.config import PhysicsConfig

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator


MAX_N = 20
TABULAR_FEATURE_NAMES: List[str] = [
    # Board context (5)
    "n_stones",
    "cand_radius_norm",
    "cand_wall_clearance",
    "mean_radius_norm",
    "std_radius_norm",
    # Candidate neighborhood (7)
    "cand_min_dist_norm",
    "cand_2nd_dist_norm",
    "cand_3rd_dist_norm",
    "cand_min_gap_norm",
    "cand_n_within_1dcrit",
    "cand_n_within_1_5dcrit",
    "cand_n_within_2dcrit",
    # Candidate forces / torques / energy / cone (10)
    "cand_f_ratio",
    "cand_tau_ratio",
    "cand_net_energy",
    "cand_radial_force_nearest",
    "cand_sum_attractive_f",
    "cand_sum_repulsive_f",
    "cand_forward_obstacle_dist",
    "cand_nearest_radius_norm",
    "cand_nearest_f_ratio",
    "cand_nearest_tau_ratio",
    # System-wide stress (13)
    "max_f_ratio",
    "second_max_f_ratio",
    "sum_excess_f_ratio",
    "count_f_exceed",
    "max_tau_ratio",
    "second_max_tau_ratio",
    "sum_excess_tau_ratio",
    "count_tau_exceed",
    "max_combined_ratio",
    "total_potential_energy",
    "min_pair_gap_norm",
    "count_close_attractive_pairs",
    "count_close_repulsive_pairs",
    # Most-stressed stone i* (8)
    "stressed_is_cand",
    "stressed_radius_norm",
    "stressed_f_ratio",
    "stressed_tau_ratio",
    "stressed_radial_dot_nearest",
    "stressed_forward_obstacle_dist",
    "stressed_wall_clearance",
    "stressed_min_gap_norm",
]  # 43 features total

NODE_FEAT_DIM = 9
EDGE_FEAT_DIM = 17


@njit(cache=True)
def _log_signed(x: float) -> float:
    if x >= 0.0:
        return math.log1p(x)
    return -math.log1p(-x)


@njit(cache=True)
def _extract_tabular_kernel(
    pos_all: np.ndarray,
    theta_all: np.ndarray,
    radii_all: np.ndarray,
    n_stones_all: np.ndarray,
    r0: float,
    arena_radius: float,
    d_crit: float,
    k_mag: float,
    m0: float,
    mu_s: float,
    gravity: float,
    rot_scale: float,
    out: np.ndarray,
) -> None:
    m_count = pos_all.shape[0]
    cos45 = 0.7071067811865476
    f_s0 = mu_s * m0 * gravity
    e_scale = k_mag / (d_crit * d_crit * d_crit)
    inv_r0 = 1.0 / r0
    inv_dcrit = 1.0 / d_crit
    inv_arena = 1.0 / arena_radius

    fx = np.zeros(MAX_N, dtype=np.float64)
    fy = np.zeros(MAX_N, dtype=np.float64)
    tau = np.zeros(MAX_N, dtype=np.float64)
    f_s = np.zeros(MAX_N, dtype=np.float64)
    tau_s = np.zeros(MAX_N, dtype=np.float64)
    q_arr = np.zeros(MAX_N, dtype=np.float64)
    ux = np.zeros(MAX_N, dtype=np.float64)
    uy = np.zeros(MAX_N, dtype=np.float64)

    for s in range(m_count):
        n = int(n_stones_all[s])
        cand = n - 1

        sum_r = 0.0
        for i in range(n):
            ri = float(radii_all[s, i])
            lam = ri * inv_r0
            lam3 = lam * lam * lam
            q_arr[i] = lam3
            f_s[i] = f_s0 * lam3
            tau_s[i] = f_s[i] * rot_scale * ri
            th = float(theta_all[s, i])
            ux[i] = math.cos(th)
            uy[i] = math.sin(th)
            fx[i] = 0.0
            fy[i] = 0.0
            tau[i] = 0.0
            sum_r += lam

        mean_r = sum_r / float(n)
        var_r = 0.0
        for i in range(n):
            diff = float(radii_all[s, i]) * inv_r0 - mean_r
            var_r += diff * diff
        std_r = math.sqrt(var_r / float(n))

        # Pairwise physics accumulation
        total_u = 0.0
        cand_u = 0.0
        min_pair_gap = 1.0e9
        close_attr = 0.0
        close_rep = 0.0
        cand_sum_attr = 0.0
        cand_sum_rep = 0.0

        d1 = 1.0e9
        d2 = 1.0e9
        d3 = 1.0e9
        cand_min_gap = 1.0e9
        cand_nearest = 0
        cand_rad_f_nearest = 0.0
        n_w1 = 0.0
        n_w15 = 0.0
        n_w2 = 0.0

        for i in range(n):
            xi = float(pos_all[s, i, 0])
            yi = float(pos_all[s, i, 1])
            ri = float(radii_all[s, i])
            for j in range(i + 1, n):
                rx = float(pos_all[s, j, 0]) - xi
                ry = float(pos_all[s, j, 1]) - yi
                r2 = rx * rx + ry * ry
                r = math.sqrt(r2)
                rj = float(radii_all[s, j])
                gap = (r - (ri + rj)) * inv_dcrit
                if gap < min_pair_gap:
                    min_pair_gap = gap

                if r < 1.0e-6:
                    r = 1.0e-6
                    r2 = 1.0e-12
                    rx_hat = 1.0
                    ry_hat = 0.0
                else:
                    inv_r = 1.0 / r
                    rx_hat = rx * inv_r
                    ry_hat = ry * inv_r

                di = ux[i] * rx_hat + uy[i] * ry_hat
                dj = ux[j] * rx_hat + uy[j] * ry_hat
                dij = ux[i] * ux[j] + uy[i] * uy[j]

                k_ij = k_mag * q_arr[i] * q_arr[j]
                inv_r3 = 1.0 / (r2 * r)
                inv_r4 = inv_r3 / r

                coef_f = 3.0 * k_ij * inv_r4
                term_r = dij - 5.0 * di * dj
                fij_x = coef_f * (di * ux[j] + dj * ux[i] + term_r * rx_hat)
                fij_y = coef_f * (di * uy[j] + dj * uy[i] + term_r * ry_hat)

                fx[j] += fij_x
                fy[j] += fij_y
                fx[i] -= fij_x
                fy[i] -= fij_y

                coef_t = k_ij * inv_r3
                uj_cross_r = ux[j] * ry_hat - uy[j] * rx_hat
                ui_cross_r = ux[i] * ry_hat - uy[i] * rx_hat
                uj_cross_ui = ux[j] * uy[i] - uy[j] * ux[i]
                tau[j] += coef_t * (3.0 * di * uj_cross_r - uj_cross_ui)
                tau[i] += coef_t * (3.0 * dj * ui_cross_r + uj_cross_ui)

                u_ij = k_ij * inv_r3 * (dij - 3.0 * di * dj) / e_scale
                total_u += u_ij

                # Radial force on j along r_hat (+ repulsive, - attractive)
                f_rad_j = fij_x * rx_hat + fij_y * ry_hat
                r_norm = r * inv_dcrit
                if r_norm < 1.35:
                    if f_rad_j < 0.0:
                        close_attr += 1.0
                    else:
                        close_rep += 1.0

                if j == cand:
                    cand_u += u_ij
                    f_rad_norm = f_rad_j / f_s[cand]
                    if f_rad_norm < 0.0:
                        cand_sum_attr += -f_rad_norm
                    else:
                        cand_sum_rep += f_rad_norm

                    if r_norm <= 1.0:
                        n_w1 += 1.0
                    if r_norm <= 1.5:
                        n_w15 += 1.0
                    if r_norm <= 2.0:
                        n_w2 += 1.0

                    if gap < cand_min_gap:
                        cand_min_gap = gap

                    if r_norm < d1:
                        d3 = d2
                        d2 = d1
                        d1 = r_norm
                        cand_nearest = i
                        cand_rad_f_nearest = f_rad_norm
                    elif r_norm < d2:
                        d3 = d2
                        d2 = r_norm
                    elif r_norm < d3:
                        d3 = r_norm

        # Per-stone ratios & system stress
        max_fr = 0.0
        sec_fr = 0.0
        sum_exc_f = 0.0
        cnt_f_exc = 0.0
        max_tr = 0.0
        sec_tr = 0.0
        sum_exc_t = 0.0
        cnt_t_exc = 0.0
        max_comb = 0.0
        stressed_i = 0

        for i in range(n):
            fr = math.sqrt(fx[i] * fx[i] + fy[i] * fy[i]) / f_s[i]
            tr = abs(tau[i]) / tau_s[i]
            if fr > max_fr:
                sec_fr = max_fr
                max_fr = fr
            elif fr > sec_fr:
                sec_fr = fr
            if fr > 1.0:
                sum_exc_f += (fr - 1.0)
                cnt_f_exc += 1.0

            if tr > max_tr:
                sec_tr = max_tr
                max_tr = tr
            elif tr > sec_tr:
                sec_tr = tr
            if tr > 1.0:
                sum_exc_t += (tr - 1.0)
                cnt_t_exc += 1.0

            comb = fr if fr > tr else tr
            if comb > max_comb:
                max_comb = comb
                stressed_i = i

        # Forward obstacle cone along candidate force direction
        cand_f_mag = math.sqrt(fx[cand] * fx[cand] + fy[cand] * fy[cand])
        cand_fwd = 5.0
        if cand_f_mag > 1.0e-12:
            dfx = fx[cand] / cand_f_mag
            dfy = fy[cand] / cand_f_mag
            cx = float(pos_all[s, cand, 0])
            cy = float(pos_all[s, cand, 1])
            for j in range(n - 1):
                rx = float(pos_all[s, j, 0]) - cx
                ry = float(pos_all[s, j, 1]) - cy
                r = math.sqrt(rx * rx + ry * ry)
                if r > 1.0e-6:
                    dot = (rx * dfx + ry * dfy) / r
                    if dot >= cos45:
                        rn = r * inv_dcrit
                        if rn < cand_fwd:
                            cand_fwd = rn

        # Most-stressed stone features
        st_f_mag = math.sqrt(fx[stressed_i] * fx[stressed_i] + fy[stressed_i] * fy[stressed_i])
        st_x = float(pos_all[s, stressed_i, 0])
        st_y = float(pos_all[s, stressed_i, 1])
        st_r = float(radii_all[s, stressed_i])
        st_wall = (arena_radius - math.sqrt(st_x * st_x + st_y * st_y) - st_r) * inv_arena
        st_fwd = 5.0
        st_min_gap = 1.0e9
        st_nearest_j = 0
        st_min_d = 1.0e9
        for j in range(n):
            if j == stressed_i:
                continue
            rx = float(pos_all[s, j, 0]) - st_x
            ry = float(pos_all[s, j, 1]) - st_y
            r = math.sqrt(rx * rx + ry * ry)
            gap = (r - (st_r + float(radii_all[s, j]))) * inv_dcrit
            if gap < st_min_gap:
                st_min_gap = gap
            if r < st_min_d:
                st_min_d = r
                st_nearest_j = j
            if st_f_mag > 1.0e-12 and r > 1.0e-6:
                dot = (rx * fx[stressed_i] + ry * fy[stressed_i]) / (r * st_f_mag)
                if dot >= cos45:
                    rn = r * inv_dcrit
                    if rn < st_fwd:
                        st_fwd = rn

        st_dot_nearest = 0.0
        if st_f_mag > 1.0e-12 and st_min_d > 1.0e-6:
            rx_n = (float(pos_all[s, st_nearest_j, 0]) - st_x) / st_min_d
            ry_n = (float(pos_all[s, st_nearest_j, 1]) - st_y) / st_min_d
            st_dot_nearest = (fx[stressed_i] * rx_n + fy[stressed_i] * ry_n) / st_f_mag

        cx = float(pos_all[s, cand, 0])
        cy = float(pos_all[s, cand, 1])
        cr = float(radii_all[s, cand])
        cand_wall = (arena_radius - math.sqrt(cx * cx + cy * cy) - cr) * inv_arena

        # Write row (43 features)
        out[s, 0] = float(n)
        out[s, 1] = cr * inv_r0
        out[s, 2] = cand_wall
        out[s, 3] = mean_r
        out[s, 4] = std_r

        out[s, 5] = d1 if d1 < 10.0 else 10.0
        out[s, 6] = d2 if d2 < 10.0 else 10.0
        out[s, 7] = d3 if d3 < 10.0 else 10.0
        out[s, 8] = cand_min_gap if cand_min_gap < 10.0 else 10.0
        out[s, 9] = n_w1
        out[s, 10] = n_w15
        out[s, 11] = n_w2

        out[s, 12] = cand_f_mag / f_s[cand]
        out[s, 13] = abs(tau[cand]) / tau_s[cand]
        out[s, 14] = cand_u
        out[s, 15] = cand_rad_f_nearest
        out[s, 16] = cand_sum_attr
        out[s, 17] = cand_sum_rep
        out[s, 18] = cand_fwd
        out[s, 19] = float(radii_all[s, cand_nearest]) * inv_r0
        out[s, 20] = math.sqrt(fx[cand_nearest] ** 2 + fy[cand_nearest] ** 2) / f_s[cand_nearest]
        out[s, 21] = abs(tau[cand_nearest]) / tau_s[cand_nearest]

        out[s, 22] = max_fr
        out[s, 23] = sec_fr
        out[s, 24] = sum_exc_f
        out[s, 25] = cnt_f_exc
        out[s, 26] = max_tr
        out[s, 27] = sec_tr
        out[s, 28] = sum_exc_t
        out[s, 29] = cnt_t_exc
        out[s, 30] = max_comb
        out[s, 31] = total_u
        out[s, 32] = min_pair_gap if min_pair_gap < 10.0 else 10.0
        out[s, 33] = close_attr
        out[s, 34] = close_rep

        out[s, 35] = 1.0 if stressed_i == cand else 0.0
        out[s, 36] = st_r * inv_r0
        out[s, 37] = st_f_mag / f_s[stressed_i]
        out[s, 38] = abs(tau[stressed_i]) / tau_s[stressed_i]
        out[s, 39] = st_dot_nearest
        out[s, 40] = st_fwd
        out[s, 41] = st_wall
        out[s, 42] = st_min_gap if st_min_gap < 10.0 else 10.0


@njit(cache=True)
def _extract_graph_kernel(
    pos_all: np.ndarray,
    theta_all: np.ndarray,
    radii_all: np.ndarray,
    n_stones_all: np.ndarray,
    r0: float,
    arena_radius: float,
    d_crit: float,
    k_mag: float,
    m0: float,
    mu_s: float,
    gravity: float,
    rot_scale: float,
    node_out: np.ndarray,
    edge_out: np.ndarray,
    mask_out: np.ndarray,
) -> None:
    m_count = pos_all.shape[0]
    f_s0 = mu_s * m0 * gravity
    inv_r0 = 1.0 / r0
    inv_dcrit = 1.0 / d_crit
    inv_arena = 1.0 / arena_radius

    fx = np.zeros(MAX_N, dtype=np.float64)
    fy = np.zeros(MAX_N, dtype=np.float64)
    tau = np.zeros(MAX_N, dtype=np.float64)
    f_s = np.zeros(MAX_N, dtype=np.float64)
    tau_s = np.zeros(MAX_N, dtype=np.float64)
    q_arr = np.zeros(MAX_N, dtype=np.float64)
    ux = np.zeros(MAX_N, dtype=np.float64)
    uy = np.zeros(MAX_N, dtype=np.float64)
    min_gap = np.zeros(MAX_N, dtype=np.float64)

    for s in range(m_count):
        n = int(n_stones_all[s])
        cand = n - 1

        for i in range(n):
            mask_out[s, i] = True
            ri = float(radii_all[s, i])
            lam = ri * inv_r0
            lam3 = lam * lam * lam
            q_arr[i] = lam3
            f_s[i] = f_s0 * lam3
            tau_s[i] = f_s[i] * rot_scale * ri
            th = float(theta_all[s, i])
            ux[i] = math.cos(th)
            uy[i] = math.sin(th)
            fx[i] = 0.0
            fy[i] = 0.0
            tau[i] = 0.0
            min_gap[i] = 10.0

        # Pass 1: total forces/torques & pairwise edge features (slots 0..14)
        for i in range(n):
            xi = float(pos_all[s, i, 0])
            yi = float(pos_all[s, i, 1])
            ri = float(radii_all[s, i])
            li = ri * inv_r0
            for j in range(i + 1, n):
                rj = float(radii_all[s, j])
                lj = rj * inv_r0
                rx = float(pos_all[s, j, 0]) - xi
                ry = float(pos_all[s, j, 1]) - yi
                r2 = rx * rx + ry * ry
                r = math.sqrt(r2)

                gap = (r - (ri + rj)) * inv_dcrit
                if gap < min_gap[i]:
                    min_gap[i] = gap
                if gap < min_gap[j]:
                    min_gap[j] = gap

                if r < 1.0e-6:
                    r = 1.0e-6
                    r2 = 1.0e-12
                    rx_hat = 1.0
                    ry_hat = 0.0
                else:
                    inv_r = 1.0 / r
                    rx_hat = rx * inv_r
                    ry_hat = ry * inv_r

                di = ux[i] * rx_hat + uy[i] * ry_hat
                dj = ux[j] * rx_hat + uy[j] * ry_hat
                dij = ux[i] * ux[j] + uy[i] * uy[j]

                k_ij = k_mag * q_arr[i] * q_arr[j]
                inv_r3 = 1.0 / (r2 * r)
                inv_r4 = inv_r3 / r

                coef_f = 3.0 * k_ij * inv_r4
                term_r = dij - 5.0 * di * dj
                fij_x = coef_f * (di * ux[j] + dj * ux[i] + term_r * rx_hat)
                fij_y = coef_f * (di * uy[j] + dj * uy[i] + term_r * ry_hat)

                fx[j] += fij_x
                fy[j] += fij_y
                fx[i] -= fij_x
                fy[i] -= fij_y

                coef_t = k_ij * inv_r3
                uj_cross_r = ux[j] * ry_hat - uy[j] * rx_hat
                ui_cross_r = ux[i] * ry_hat - uy[i] * rx_hat
                uj_cross_ui = ux[j] * uy[i] - uy[j] * ux[i]
                t_ij_on_j = coef_t * (3.0 * di * uj_cross_r - uj_cross_ui)
                t_ji_on_i = coef_t * (3.0 * dj * ui_cross_r + uj_cross_ui)
                tau[j] += t_ij_on_j
                tau[i] += t_ji_on_i

                r_norm = r * inv_dcrit
                inv_r3_sc = min((d_crit * d_crit * d_crit) * inv_r3, 50.0)
                inv_r4_sc = min((d_crit * d_crit * d_crit * d_crit) * inv_r4, 100.0)

                # Radial & tangential force on j due to i (in frame of r_hat from i->j)
                f_rad = fij_x * rx_hat + fij_y * ry_hat
                f_tan = rx_hat * fij_y - ry_hat * fij_x

                # Edge i -> j
                edge_out[s, i, j, 0] = r_norm
                edge_out[s, i, j, 1] = gap
                edge_out[s, i, j, 2] = inv_r3_sc
                edge_out[s, i, j, 3] = inv_r4_sc
                edge_out[s, i, j, 4] = di
                edge_out[s, i, j, 5] = dj
                edge_out[s, i, j, 6] = dij
                edge_out[s, i, j, 7] = ui_cross_r
                edge_out[s, i, j, 8] = uj_cross_r
                edge_out[s, i, j, 9] = uj_cross_ui
                edge_out[s, i, j, 10] = _log_signed(f_rad / f_s[j])
                edge_out[s, i, j, 11] = _log_signed(f_tan / f_s[j])
                edge_out[s, i, j, 12] = _log_signed(t_ij_on_j / tau_s[j])
                edge_out[s, i, j, 13] = li
                edge_out[s, i, j, 14] = lj

                # Edge j -> i (flip r_hat -> -r_hat, swap i and j)
                edge_out[s, j, i, 0] = r_norm
                edge_out[s, j, i, 1] = gap
                edge_out[s, j, i, 2] = inv_r3_sc
                edge_out[s, j, i, 3] = inv_r4_sc
                edge_out[s, j, i, 4] = -dj
                edge_out[s, j, i, 5] = -di
                edge_out[s, j, i, 6] = dij
                edge_out[s, j, i, 7] = -uj_cross_r
                edge_out[s, j, i, 8] = -ui_cross_r
                edge_out[s, j, i, 9] = -uj_cross_ui
                edge_out[s, j, i, 10] = _log_signed(f_rad / f_s[i])
                edge_out[s, j, i, 11] = _log_signed(f_tan / f_s[i])
                edge_out[s, j, i, 12] = _log_signed(t_ji_on_i / tau_s[i])
                edge_out[s, j, i, 13] = lj
                edge_out[s, j, i, 14] = li

        # Pass 2: node features & force-alignment edge features (slots 15..16)
        for i in range(n):
            xi = float(pos_all[s, i, 0])
            yi = float(pos_all[s, i, 1])
            ri = float(radii_all[s, i])
            li = ri * inv_r0
            pr = math.sqrt(xi * xi + yi * yi)
            wall_clr = (arena_radius - pr - ri) * inv_arena
            f_mag = math.sqrt(fx[i] * fx[i] + fy[i] * fy[i])
            f_ratio = f_mag / f_s[i]
            t_ratio = tau[i] / tau_s[i]
            abs_t_ratio = abs(t_ratio)

            fhat_x = 0.0
            fhat_y = 0.0
            f_dot_rad = 0.0
            if f_mag > 1.0e-12:
                fhat_x = fx[i] / f_mag
                fhat_y = fy[i] / f_mag
                if pr > 1.0e-6:
                    f_dot_rad = (fhat_x * xi + fhat_y * yi) / pr

            node_out[s, i, 0] = li
            node_out[s, i, 1] = q_arr[i]
            node_out[s, i, 2] = 1.0 if i == cand else 0.0
            node_out[s, i, 3] = wall_clr
            node_out[s, i, 4] = math.log1p(f_ratio)
            node_out[s, i, 5] = math.log1p(abs_t_ratio)
            node_out[s, i, 6] = _log_signed(t_ratio)
            node_out[s, i, 7] = min_gap[i] if min_gap[i] < 10.0 else 10.0
            node_out[s, i, 8] = f_dot_rad

            if f_mag > 1.0e-12:
                for j in range(n):
                    if j == i:
                        continue
                    rx = float(pos_all[s, j, 0]) - xi
                    ry = float(pos_all[s, j, 1]) - yi
                    r = math.sqrt(rx * rx + ry * ry)
                    if r > 1.0e-6:
                        rx_hat = rx / r
                        ry_hat = ry / r
                        edge_out[s, i, j, 15] = rx_hat * fhat_x + ry_hat * fhat_y
                        edge_out[s, i, j, 16] = rx_hat * fhat_y - ry_hat * fhat_x


def extract_tabular_features(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    cfg: PhysicsConfig,
) -> Tuple[np.ndarray, List[str]]:
    """Extract 43 permutation-invariant t=0 physics features for tabular ML models."""
    pos_c = np.ascontiguousarray(pos, dtype=np.float32)
    theta_c = np.ascontiguousarray(theta, dtype=np.float32)
    radii_c = np.ascontiguousarray(radii, dtype=np.float32)
    ns_c = np.ascontiguousarray(n_stones, dtype=np.int16)

    m = pos_c.shape[0]
    out = np.zeros((m, len(TABULAR_FEATURE_NAMES)), dtype=np.float32)
    _extract_tabular_kernel(
        pos_c,
        theta_c,
        radii_c,
        ns_c,
        cfg.magnet_radius,
        cfg.arena_radius,
        cfg.d_crit,
        cfg.k_mag,
        cfg.magnet_mass,
        cfg.mu_static,
        cfg.gravity,
        cfg.rot_friction_scale,
        out,
    )
    return out, list(TABULAR_FEATURE_NAMES)


def extract_graph_tensors(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    n_stones: np.ndarray,
    cfg: PhysicsConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract SO(2) rotation-invariant and node-permutation-invariant dense graph tensors.

    Note: Signed cross products (u x r) and signed torques preserve exact SO(2) rotation
    invariance around the arena center, but flip sign under mirror reflection. Translation
    invariance does not apply because the circular arena boundary is fixed at (0, 0).
    Use predict_gnn_probs(..., symmetrize_reflection=True) for exact O(2) (rotation +
    reflection) invariance at inference time.
    """
    pos_c = np.ascontiguousarray(pos, dtype=np.float32)
    theta_c = np.ascontiguousarray(theta, dtype=np.float32)
    radii_c = np.ascontiguousarray(radii, dtype=np.float32)
    ns_c = np.ascontiguousarray(n_stones, dtype=np.int16)

    m = pos_c.shape[0]
    node_out = np.zeros((m, MAX_N, NODE_FEAT_DIM), dtype=np.float32)
    edge_out = np.zeros((m, MAX_N, MAX_N, EDGE_FEAT_DIM), dtype=np.float32)
    mask_out = np.zeros((m, MAX_N), dtype=np.bool_)

    _extract_graph_kernel(
        pos_c,
        theta_c,
        radii_c,
        ns_c,
        cfg.magnet_radius,
        cfg.arena_radius,
        cfg.d_crit,
        cfg.k_mag,
        cfg.magnet_mass,
        cfg.mu_static,
        cfg.gravity,
        cfg.rot_friction_scale,
        node_out,
        edge_out,
        mask_out,
    )
    return node_out, edge_out, mask_out


def warmup_feature_kernels(cfg: PhysicsConfig) -> None:
    """Compile Numba feature extractors once before timing benchmarks."""
    p = np.zeros((1, MAX_N, 2), dtype=np.float32)
    p[0, 0] = [-0.03, 0.0]
    p[0, 1] = [0.03, 0.0]
    th = np.zeros((1, MAX_N), dtype=np.float32)
    rd = np.zeros((1, MAX_N), dtype=np.float32)
    rd[0, :2] = cfg.magnet_radius
    ns = np.array([2], dtype=np.int16)
    extract_tabular_features(p, th, rd, ns, cfg)
    extract_graph_tensors(p, th, rd, ns, cfg)
