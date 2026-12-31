"""Convert body-frame COM wrenches to bounded rotor and tilt commands in simulation.

The X650 guide specifies positive thrust along local +Z for *all* propellers.
Spin sign only changes the reaction moment. Commands are unsigned speeds in rad/s.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from .model import TILT_JOINTS

KF = 5.30e-5
KM = .024
OMEGA_MAX = 780.
MAX_THRUST = KF * OMEGA_MAX**2
# Prioritize roll/pitch and altitude under a rate or thrust limit.
_WRENCH_WEIGHTS = np.array([1., 1., 4., 12., 12., 3.])
_WRENCH_WEIGHTS.setflags(write=False)


@dataclass(frozen=True)
class RotorCommand:
    thrust: np.ndarray
    tilt: np.ndarray | None
    achieved: np.ndarray

    @property
    def speed(self):
        return np.sqrt(self.thrust / KF)


def wrench_matrix(points, axes, com, spin):
    # columns correspond to rotor_0 .. rotor_3
    moments = np.cross(points - com, axes) - KM * spin[:, None] * axes
    return np.vstack((axes.T, moments.T))


class Allocator:
    def __init__(self, model, dt=1/120):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        self.model = model
        self.dt = dt
        self.points, self.up = model.rotors()
        self.tilting = model.variant == "tilt"
        if self.tilting:
            joint = model.limits[TILT_JOINTS[0]]
            self.limit, self.rate = joint.upper, joint.velocity
            # A thrust line always goes through a point on the tilt axis.
            # Reconstruct its intersection from +/- tilt instead of hardcoding arm lengths.
            p_plus, a_plus = model.rotors(np.full(4, self.limit))
            p_minus, a_minus = model.rotors(np.full(4, -self.limit))
            self.tangent = (a_plus - a_minus) / (2 * np.sin(self.limit))
            offset = np.sum((p_plus - p_minus) * self.tangent, axis=1) / (2 * np.sin(self.limit))
            self.points = self.points - offset[:, None] * self.up

    def at(self, com, angles):
        if not self.tilting:
            return wrench_matrix(self.points, self.up, com, self.model.spin_signs)
        a = np.asarray(angles)[:, None]
        direction = self.up * np.cos(a) + self.tangent * np.sin(a)
        return wrench_matrix(self.points, direction, com, self.model.spin_signs)

    def _next_tilt(self, components, measured):
        desired = np.arctan2(components[4:], np.maximum(0., components[:4]))
        step = self.rate * self.dt
        return np.clip(np.clip(desired, measured - step, measured + step), -self.limit, self.limit)

    @staticmethod
    def _bounded_command(matrix, wrench, angles):
        """Both allocators share the same priorities, feasibility checks and bounds."""
        a = _WRENCH_WEIGHTS[:, None] * matrix
        b = _WRENCH_WEIGHTS * wrench
        thrust = np.linalg.lstsq(a, b, rcond=None)[0]
        if np.any(thrust < 0.) or np.any(thrust > MAX_THRUST):
            fit = lsq_linear(a, b, bounds=(0., MAX_THRUST), method="bvls")
            if not fit.success:
                raise RuntimeError("X650 bounded rotor allocation failed")
            thrust = fit.x
        if not np.isfinite(thrust).all():
            raise RuntimeError("X650 rotor allocation returned nonfinite thrust")
        thrust = np.clip(thrust, 0., MAX_THRUST)
        return RotorCommand(thrust, angles, matrix @ thrust)

    def allocate(self, requested, com, measured_tilt=None):
        w, center = np.asarray(requested, float), np.asarray(com, float)
        if w.shape != (6,) or center.shape != (3,) or not np.isfinite(np.r_[w, center]).all():
            raise ValueError("Expected a finite six-axis wrench and COM location")
        angles = None
        if self.tilting:
            measured = np.zeros(4) if measured_tilt is None else np.asarray(measured_tilt, float)
            if measured.shape != (4,) or not np.isfinite(measured).all():
                raise ValueError("Expected four finite tilt angles")
            z = wrench_matrix(self.points, self.up, center, self.model.spin_signs)
            t = wrench_matrix(self.points, self.tangent, center, self.model.spin_signs)
            components = np.linalg.lstsq(np.hstack((z, t)), w, rcond=None)[0]
            angles = self._next_tilt(components, measured)
        elif measured_tilt is not None:
            raise ValueError("Passive quad has no tilt joints")
        return self._bounded_command(self.at(center, angles), w, angles)
