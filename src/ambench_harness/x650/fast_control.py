"""Optional X650 native RTI experiment. The production step and solver are unchanged."""
import numpy as np
from scipy.spatial.transform import Rotation

from .allocation import Allocator, KM
from .arc_nmpc import ArcNMPC
from .flight import DT, FlightControl, _ActuatorPort
from .model import ARM_JOINTS, TILT_JOINTS, WORK_ARM, _vector


class _BatchedFrames:
    """Evaluate the parsed URDF tree with one SciPy rotation call per tick."""

    def __init__(self, model):
        self.source = model
        joints = TILT_JOINTS + ARM_JOINTS
        axes = {name: axis for name, _, _, _, kind, axis in model._chain if kind == "revolute"}
        if set(axes) != set(joints):
            raise ValueError("Expected the X650 tilt chain")
        self.axes = np.array([axes[name] for name in joints])
        self.ops = [(parent, child, origin, joints.index(name) if name in joints else None,
                     axis if kind == "prismatic" else None)
                    for name, parent, child, origin, kind, axis in model._chain]

    def __getattr__(self, name):
        return getattr(self.source, name)

    def fk(self, arm=WORK_ARM, grip=.0156, tilt=None, rotor=None):
        if rotor is not None:
            return self.source.fk(arm, grip, tilt, rotor)
        if not np.isscalar(grip) or not np.isfinite(grip):
            raise ValueError("Expected a finite finger travel")
        angles = np.empty(7)
        angles[:4] = 0. if tilt is None else _vector(tilt, 4, "tilt")
        angles[4:] = _vector(arm, 3, "arm")
        rotations = Rotation.from_rotvec(self.axes * angles[:, None]).as_matrix()
        frames = {"base_link": np.eye(4)}
        for parent, child, origin, index, slide in self.ops:
            frame = frames[parent] @ origin
            if index is not None and angles[index]:
                frame[:3, :3] = frame[:3, :3] @ rotations[index]
            elif slide is not None:
                frame[:3, 3] += frame[:3, :3] @ slide * grip
            frames[child] = frame
        return frames


class _BatchedWrench(ArcNMPC):
    """Pack measured and reference poses together, preserving the rotation checks."""

    def _solve(self, position, velocity, rotation, omega, target_position, target_rotation,
               target_velocity, mass, inertia, offset):
        matrices = np.asarray((rotation, target_rotation), float)
        if (matrices.shape != (2, 3, 3) or not np.isfinite(matrices).all()
                or not np.allclose(matrices.transpose(0, 2, 1) @ matrices, np.eye(3), atol=1.e-5)
                or np.any(np.linalg.det(matrices) <= 0)):
            raise ValueError("Expected proper body-to-world rotations")
        state = np.empty((2, 13))
        state[0, :3] = _vector(position, 3, "position")
        state[0, 3:6] = _vector(velocity, 3, "velocity")
        state[:, 6:10] = Rotation.from_matrix(matrices).as_quat()
        state[0, 10:] = _vector(omega, 3, "omega")
        state[1, :3] = _vector(target_position, 3, "target_position")
        state[1, 3:6] = 0. if target_velocity is None else _vector(target_velocity, 3, "target_velocity")
        state[1, 10:] = 0.
        return self._solve_native(state[0], state[1], mass, inertia, offset)


class _TiltAllocator(Allocator):
    """Batch both bases. Delegate all limits and priorities to the shared allocator."""

    def __init__(self, model, dt):
        super().__init__(model, dt)
        self.axes = np.concatenate((self.up, self.tangent)).T.copy()
        self.drag = KM*model.spin_signs
        self.both_drag = np.tile(self.drag, 2)

    @staticmethod
    def _matrix(arms, axes, drag):
        # Fixed (3, n) column convention. Avoid np.cross axis dispatch on tiny arrays.
        x, y, z = arms
        u, v, w = axes
        return np.array([u, v, w, y*w-z*v-drag*u, z*u-x*w-drag*v, x*v-y*u-drag*w])

    def allocate(self, requested, com, measured_tilt=None):
        w, center = np.asarray(requested, float), np.asarray(com, float)
        measured = np.zeros(4) if measured_tilt is None else np.asarray(measured_tilt, float)
        if (w.shape != (6,) or center.shape != (3,) or measured.shape != (4,)
                or not np.isfinite(w).all() or not np.isfinite(center).all() or not np.isfinite(measured).all()):
            raise ValueError("Expected a finite wrench, COM and four tilt angles")
        arms = (self.points-center).T
        bases = self._matrix(np.concatenate((arms, arms), axis=1), self.axes, self.both_drag)
        components = np.linalg.lstsq(bases, w, rcond=None)[0]
        angles = self._next_tilt(components, measured)
        direction = self.up.T*np.cos(angles) + self.tangent.T*np.sin(angles)
        # Match wrench_matrix's memory order as well as its values. The achieved
        # wrench feeds the next disturbance estimate through a matrix-vector product.
        matrix = np.asfortranarray(self._matrix(arms, direction, self.drag))
        return self._bounded_command(matrix, w, angles)


class FastFlightControl(FlightControl):
    """Opt-in experiment for an existing X650 tilt native solver, one owner per flight."""

    _controller_type = _BatchedWrench

    def __init__(self, plant, model, compensation=None, *, slew_reference=False, arc_solver=None):
        if not hasattr(arc_solver, "solve_native") or model.variant != "tilt":
            raise ValueError("Fast control requires an X650 tilt native solver")
        self.plant = _ActuatorPort(plant)
        self.model = _BatchedFrames(model)
        self.controller = self._controller_type(model, DT, arc_solver)
        self.allocator = _TiltAllocator(model, DT)
        self.nonlinear = self.share_fk = True
        self.trace_inputs = self.last_finger_target = None
        self.compensation = compensation
        self.slew_reference = slew_reference
