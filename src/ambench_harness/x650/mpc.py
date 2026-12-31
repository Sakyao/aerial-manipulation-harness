"""Near-hover X650 simulation MPC with body wrench output at the system COM.

The finite-horizon prediction assumes a frozen heading and arm configuration.
The arm has a separate rate-limited joint servo reference. Rotor bounds and tilt
servo rates are handled downstream by the allocator. No contact-force or
payload estimation is performed here.
"""
import numpy as np
from scipy.linalg import expm, solve
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .model import ARM_JOINTS, WORK_ARM


def _vector(value, name):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return v


def _rotation(value):
    r = np.asarray(value, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or np.linalg.det(r) <= 0):
        raise ValueError("Expected a proper body-to-world rotation")
    return r


class _Chain:
    """Condense one linear chain with unit input cost and bounded acceleration."""

    def __init__(self, couplings, weights, step, steps):
        # Last column is a held input. Exact discretization also covers the
        # quad's angular acceleration -> angle -> horizontal acceleration path.
        n = len(weights)
        ab = expm(np.diag([*couplings, 1.], 1) * step)
        a, b = ab[:n, :n], ab[:n, n]
        free = np.empty((steps, n, n))
        effect = np.zeros((steps, n, steps))
        for k in range(steps):
            free[k] = a if k == 0 else a @ free[k - 1]
            if k:
                effect[k] = a @ effect[k - 1]
            effect[k, :, k] = b
        # Minimize sum(x' Q x + u²) over every predicted step.
        btq = (effect.reshape(-1, steps).T * np.tile(weights, steps))
        self.hessian = btq @ effect.reshape(-1, steps) + np.eye(steps)
        self.gradient = btq @ free.reshape(-1, n)
        self.feedback = -solve(self.hessian, self.gradient, assume_a="pos")
        self.timer = None

    def first(self, state, bound):
        if self.timer is not None:
            return self.timer.call("axis_calls", self._first, state, bound)
        return self._first(state, bound)

    def _first(self, state, bound):
        plan = self.feedback @ state
        if np.max(np.abs(plan)) <= bound:
            return plan[0]
        linear = self.gradient @ state

        def objective(u):
            hu = self.hessian @ u
            return (.5 * hu + linear) @ u, hu + linear

        result = minimize(objective, np.clip(plan, -bound, bound), jac=True,
                          method="L-BFGS-B", bounds=[(-bound, bound)] * len(plan))
        if not result.success:
            raise RuntimeError(f"X650 hover optimization failed: {result.message}")
        return result.x[0]


class LoadCompensation:
    """Estimate a vertical disturbance and its roll/pitch moments near hover.

    The empty-vehicle momentum balance uses the last allocated wrench and
    measured COM velocity and angular rate. Low-pass filtering and saturation
    limit the influence of contact impulses. For slow lifts with a fixed arm
    only. No access to the object's mass, pose, or the trial timeline.
    """

    _cross = staticmethod(np.cross)

    def __init__(self, dt, *, force_limit=2.):
        if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive finite observer timestep")
        if not np.isscalar(force_limit) or not np.isfinite(force_limit) or force_limit <= 0:
            raise ValueError("Expected positive force limit")
        # Same 0.5 m moment envelope for each vertical disturbance limit.
        self.limits = np.array([force_limit, .5*force_limit, .5*force_limit])
        self.limits.setflags(write=False)
        self.dt = dt
        self.gain = -np.expm1(-dt / .35)
        self.bias = np.zeros(3)
        self.previous = None

    def update(self, velocity, omega, mass, inertia):
        if self.previous is not None:
            vz, w, force_z, moment = self.previous
            force_residual = force_z - mass * (9.81 + (velocity[2] - vz) / self.dt)
            moment_residual = moment - inertia @ ((omega - w) / self.dt) - self._cross(w, inertia @ w)
            sample = np.array([force_residual, moment_residual[0], moment_residual[1]])
            self.bias += self.gain * (np.clip(sample, -self.limits, self.limits) - self.bias)

    def correction(self, rotation):
        return np.r_[rotation[2] * self.bias[0], self.bias[1:], 0.]

    def record(self, velocity, omega, rotation, achieved):
        self.previous = (velocity[2], omega.copy(), rotation[2] @ achieved[:3], achieved[3:].copy())


class ArmServo:
    """Shared URDF joint limits for both X650 flight controllers."""

    def __init__(self, model, dt):
        limits = [model.limits[n] for n in ARM_JOINTS]
        self.lower = np.array([joint.lower for joint in limits])
        self.upper = np.array([joint.upper for joint in limits])
        self.step_limit = dt * np.array([joint.velocity for joint in limits])

    def arm_step(self, angles, target):
        """Return the next three pitch servo references in radians."""
        q = _vector(angles, "angles")
        desired = np.clip(_vector(target, "target"), self.lower, self.upper)
        if np.any(q < self.lower - 1e-6) or np.any(q > self.upper + 1e-6):
            raise ValueError("Arm reference starts outside the URDF travel range")
        return np.clip(q + np.clip(desired - q, -self.step_limit, self.step_limit),
                       self.lower, self.upper)


class HoverMPC(ArmServo):
    """Replan at the control timestep, holding inputs over prediction intervals."""

    def __init__(self, model, dt=1/120, horizon_s=1., gravity=9.81):
        if (not np.isfinite([dt, horizon_s, gravity]).all()
                or dt <= 0 or horizon_s < dt or gravity <= 0):
            raise ValueError("Expected positive dt, gravity and a horizon of at least one timestep")
        self.model, self.dt, self.gravity = model, dt, gravity
        self.tilting = model.variant == "tilt"
        steps = min(32, int(round(horizon_s / dt)))
        step = horizon_s / steps
        self.position = _Chain([1.], [64., 8.], step, steps)
        self.attitude = _Chain([1.], [6400., 115.], step, steps)
        if not self.tilting:
            self.horizontal = _Chain([1., gravity, 1.], [3600., 880., 3200., 80.], step, steps)
        super().__init__(model, dt)

    def wrench(self, position, velocity, rotation, omega, target_position, target_rotation,
               arm=None, *, target_velocity=None, tilt=None):
        """Return [force_B, torque_B] at COM, including gravity and gyro compensation.

        Supply COM position and velocity in world coordinates, body-to-world
        rotation matrices and body angular rate. A velocity reference describes
        a constant-velocity path starting at target_position. The passive quad
        uses only the heading of target_rotation and tracks XY through pitch/roll.
        """
        p = _vector(position, "position") - _vector(target_position, "target_position")
        v = _vector(velocity, "velocity")
        if target_velocity is not None:
            v = v - _vector(target_velocity, "target_velocity")
        r, goal = _rotation(rotation), _rotation(target_rotation)
        w = _vector(omega, "omega")
        mass, _, inertia = self.model.inertial(arm=WORK_ARM if arm is None else arm, tilt=tilt)
        az = self.gravity + self.position.first([p[2], v[2]], 4.)
        if self.tilting:
            # Vector thrust lets attitude and world acceleration track separately.
            accel = [self.position.first([p[i], v[i]], 3.) for i in (0, 1)]
            force = mass * (r.T @ [*accel, az])
            error = Rotation.from_matrix(goal.T @ r).as_rotvec()
            alpha = np.array([self.attitude.first([error[i], w[i]], limit)
                              for i, limit in enumerate((16., 16., 6.))])
        else:
            # In the yaw-aligned frame, ax = g*pitch and ay = -g*roll.
            heading = np.arctan2(r[1, 0], r[0, 0])
            yaw = heading - np.arctan2(goal[1, 0], goal[0, 0])
            frame = Rotation.from_euler("z", -heading).as_matrix()
            p, v = frame @ p, frame @ v
            roll, pitch, _ = Rotation.from_matrix(frame @ r).as_rotvec()
            alpha = np.array([
                -self.horizontal.first([p[1], v[1], -roll, -w[0]], 16.),
                self.horizontal.first([p[0], v[0], pitch, w[1]], 16.),
                self.attitude.first([np.arctan2(np.sin(yaw), np.cos(yaw)), w[2]], 3.5),
            ])
            force = np.array([0., 0., mass * az / max(.8, r[2, 2])])
        torque = inertia @ alpha + np.cross(w, inertia @ w)
        return np.concatenate((force, torque))
