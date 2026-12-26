from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import yaml


@dataclass(frozen=True)
class PhysicsConfig:
    """Physical and numerical parameters for the 2D magnetic dipole simulator (SI units)."""

    magnet_radius: float = 0.010
    radius_min: float = 0.0075
    radius_max: float = 0.0125
    magnet_mass: float = 0.012
    arena_radius: float = 0.150
    gravity: float = 9.81
    mu_static: float = 0.30
    mu_kinetic: float = 0.20
    rot_friction_scale: float = 1.20
    d_crit: float = 0.042
    wall_restitution: float = 0.20
    collision_factor: float = 1.02
    dt: float = 0.0005
    max_time: float = 2.5
    v_eps: float = 1.0e-5
    omega_eps: float = 1.0e-4
    settle_steps: int = 5

    @property
    def inertia(self) -> float:
        """Reference moment of inertia of a uniform solid disk: I0 = 0.5 * m0 * r0^2."""
        return 0.5 * self.magnet_mass * (self.magnet_radius ** 2)

    @property
    def f_static(self) -> float:
        """Reference static translational friction threshold (N)."""
        return self.mu_static * self.magnet_mass * self.gravity

    @property
    def f_kinetic(self) -> float:
        """Reference kinetic translational friction magnitude (N)."""
        return self.mu_kinetic * self.magnet_mass * self.gravity

    @property
    def r_eff_friction(self) -> float:
        """Reference effective moment arm for surface rotational friction (m)."""
        return self.rot_friction_scale * self.magnet_radius

    @property
    def tau_static(self) -> float:
        """Reference static rotational friction threshold (N*m)."""
        return self.f_static * self.r_eff_friction

    @property
    def tau_kinetic(self) -> float:
        """Reference kinetic rotational friction magnitude (N*m)."""
        return self.f_kinetic * self.r_eff_friction

    @property
    def k_mag(self) -> float:
        """Calibrated reference dipole coupling constant K_m = mu_0 * mu_0_dip^2 / (4*pi).

        Derived so that two reference (r0) head-to-tail dipoles at center-to-center
        distance d_crit exert attractive force 6 * K_m / d_crit^4 == f_static.
        """
        return (self.f_static * (self.d_crit ** 4)) / 6.0

    @property
    def effective_arena_radius(self) -> float:
        """Maximum allowed reference magnet center distance from the arena center."""
        return self.arena_radius - self.magnet_radius

    @property
    def collision_distance(self) -> float:
        """Center-to-center distance threshold for two reference stones."""
        return 2.0 * self.magnet_radius * self.collision_factor

    @property
    def max_steps(self) -> int:
        """Maximum number of integration steps per simulation."""
        return int(round(self.max_time / self.dt))

    def magnet_properties(
        self, radii: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-magnet physical arrays using volumetric scaling lambda_i = r_i / r_0.

        Returns:
            (masses, inertias, dipole_scales, f_statics, f_kinetics, tau_statics, tau_kinetics)
        """
        r = np.ascontiguousarray(radii, dtype=np.float64)
        lam = r / self.magnet_radius
        lam3 = lam * lam * lam

        masses = np.ascontiguousarray(self.magnet_mass * lam3, dtype=np.float64)
        inertias = np.ascontiguousarray(0.5 * masses * (r * r), dtype=np.float64)
        dipole_scales = np.ascontiguousarray(lam3, dtype=np.float64)

        f_statics = np.ascontiguousarray(self.mu_static * masses * self.gravity, dtype=np.float64)
        f_kinetics = np.ascontiguousarray(self.mu_kinetic * masses * self.gravity, dtype=np.float64)
        r_eff = self.rot_friction_scale * r
        tau_statics = np.ascontiguousarray(f_statics * r_eff, dtype=np.float64)
        tau_kinetics = np.ascontiguousarray(f_kinetics * r_eff, dtype=np.float64)

        return masses, inertias, dipole_scales, f_statics, f_kinetics, tau_statics, tau_kinetics

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PhysicsConfig":
        """Load configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        valid_fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid_fields)


def default_config_path() -> Path:
    """Return the default path to configs/physics_config.yaml."""
    return Path(__file__).resolve().parents[2] / "configs" / "physics_config.yaml"


def load_config(path: Union[str, Path, None] = None) -> PhysicsConfig:
    """Load PhysicsConfig from the given YAML path or the default config file."""
    cfg_path = Path(path) if path is not None else default_config_path()
    return PhysicsConfig.from_yaml(cfg_path)
