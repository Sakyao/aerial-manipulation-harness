"""Isolated ARC experiment for fixed-size vectors and identical reference headings."""
import numpy as np
from scipy.spatial.transform import Rotation

from .fast_control import FastFlightControl, _BatchedWrench
from .mpc import LoadCompensation


_I = np.eye(3)
_ROT_TOL = 1.e-5 + 1.e-5 * _I  # np.allclose(..., eye(3), atol=1e-5), including default rtol.
_ZERO = np.zeros(3)


def _wrench(ctl, position, velocity, rotation, omega, target_position, target_rotation,
            target_velocity, mass, inertia, offset):
    """Validate and pack the same five finite vectors and pair of SO(3) matrices."""
    vectors = np.asarray((position, velocity, omega, target_position,
                          _ZERO if target_velocity is None else target_velocity), float)
    if vectors.shape != (5, 3) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite 3-vectors for positions, velocities and omega")
    matrices = np.asarray((rotation, target_rotation), float)
    if (matrices.shape != (2, 3, 3) or not np.isfinite(matrices).all()
            or not (np.abs(matrices.transpose(0, 2, 1) @ matrices - _I) <= _ROT_TOL).all()
            or (np.linalg.det(matrices) <= 0).any()):
        raise ValueError("Expected proper body-to-world rotations")
    state = np.empty((2, 13))
    state[0, :6] = vectors[:2].ravel()
    state[1, :6] = vectors[3:].ravel()
    state[:, 6:10] = Rotation.from_matrix(matrices).as_quat()
    state[0, 10:] = vectors[2]
    state[1, 10:] = 0.
    return ctl._solve_native(state[0], state[1], mass, inertia, offset)


def _cross(a, b):
    """Match np.cross on the two real 3-vectors in the control loop."""
    if (not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray)
            or a.shape != (3,) or b.shape != (3,) or a.dtype != float or b.dtype != float):
        return np.cross(a, b)
    x, y, z = a
    u, v, w = b
    return np.array([y*w-z*v, z*u-x*w, x*v-y*u])


class CompactCompensation(LoadCompensation):
    """Reuse the disturbance estimate and limits, with a specialized vector layout."""

    _cross = staticmethod(_cross)

    def correction(self, rotation):
        out = np.empty(6)
        out[:3] = rotation[2] * self.bias[0]
        out[3:5] = self.bias[1:]
        out[5] = 0.
        return out


class _CompactWrench(_BatchedWrench):
    _solve = _wrench


class CompactFlightControl(FastFlightControl):
    """Leave the native RTI solver, every guard, allocation and servos in their usual path."""

    _controller_type = _CompactWrench
    _cross = staticmethod(_cross)
    _last_heading = None

    def _heading(self, yaw):
        if type(yaw) not in (float, np.float64):
            return Rotation.from_euler("z", yaw).as_matrix()
        # Preserve the sign of zero. Never cache measured rotations or a solver result.
        key = np.float64(yaw).tobytes()
        if self._last_heading != key:
            self._heading_matrix = Rotation.from_euler("z", yaw).as_matrix()
            self._last_heading = key
        return self._heading_matrix
