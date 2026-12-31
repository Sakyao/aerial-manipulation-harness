"""Use a precompiled acados SQP-RTI solver on the X650 tilt simulation."""
import inspect
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation

from . import arc_ocp as ocp
from .mpc import ArmServo, _rotation, _vector


def load_solver(directory):
    """No compilation inside the control loop or silent switch of controller."""
    root = Path(directory).resolve()
    path = root / (ocp.NAME + ".json")
    spec = json.loads(path.read_text())
    dims = spec["dims"]
    opts = spec["solver_options"]
    if (spec["model"]["name"] != ocp.NAME or
            [dims[k] for k in ("N", "nx", "nu", "np")] != [ocp.N, ocp.NX, ocp.NU, ocp.NP]
            or opts["nlp_solver_type"] != "SQP_RTI" or opts["qp_solver"] != "PARTIAL_CONDENSING_HPIPM"
            or not np.isclose(opts["tf"], ocp.TF)):
        raise ValueError("Incompatible X650 ARC solver configuration")
    from acados_template import AcadosOcpSolver
    problem = ocp.build_ocp(root)
    args = {} if hasattr(problem, "code_gen_options") else {"json_file": str(path)}
    if "check_reuse_possible" in inspect.signature(AcadosOcpSolver).parameters:
        problem.make_consistent(verbose=False)
        if not AcadosOcpSolver.is_code_reuse_possible(problem, verbose=False, tol_code_reuse=1.e-13):
            raise RuntimeError("Stale X650 ARC solver. Regenerate it with x650.arc_ocp")
        args["check_reuse_possible"] = False
    return AcadosOcpSolver(problem, generate=False, build=False, verbose=False, **args)


def open_solver(directory, *, native=False):
    if native:
        from .arc_native import load_native
        return load_native(directory)
    return load_solver(directory)


class ArcNMPC(ArmServo):
    """One RTI step per measured state. The optimizer commands a body wrench."""

    def __init__(self, model, dt, solver):
        if model.variant != "tilt" or not 0 < dt <= ocp.DT:
            raise ValueError("ARC wrench control requires X650 tilt and 0 < dt <= 20 ms")
        super().__init__(model, dt)
        self.model = model
        self.native = hasattr(solver, "solve_native")
        self.dt = dt
        self.solver = solver
        self.solver.reset()
        self.fraction = dt / ocp.DT
        self.times = np.arange(ocp.N + 1)[:, None] * ocp.DT
        self.samples = []
        self.actuation = []
        self.previous = None

    def _initial_guess(self, state, mass):
        if self.previous is None:
            states = np.tile(state, (ocp.N+1, 1))
            actions = np.zeros((ocp.N, ocp.NU))
            actions[:, 2] = mass * ocp.GRAVITY
        else:
            states, actions = self.previous
            # The control tick is shorter than an OCP step. Interpolate the
            # previous primal solution by measured simulation time, hold its tail.
            for plan in (states, actions):
                plan[:-1] += self.fraction * np.diff(plan, axis=0)
            q = states[:, 6:10]
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            if q[0] @ state[6:10] < 0:
                q *= -1.
            states[0] = state
        self.solver.set_flat("x", states.ravel())
        self.solver.set_flat("u", actions.ravel())

    def wrench(self, position, velocity, rotation, omega, target_position, target_rotation,
               arm, *, target_velocity=None, tilt=None, grip=.0156):
        """Only measured joints and the robot URDF determine mass, inertia and tool offset."""
        frames = self.model.fk(arm, grip, tilt)
        mass, com, inertia = self.model.inertia_from_frames(frames)
        return self._solve(position, velocity, rotation, omega, target_position, target_rotation,
                           target_velocity, mass, inertia, frames["gripper_tcp_link"][:3, 3] - com)

    def _solve(self, position, velocity, rotation, omega, target_position, target_rotation,
               target_velocity, mass, inertia, offset):
        """Internal RTI step. FlightControl shares its own URDF computation with the allocator."""
        state = np.r_[_vector(position, "position"), _vector(velocity, "velocity"),
                      Rotation.from_matrix(_rotation(rotation)).as_quat(), _vector(omega, "omega")]
        target = np.zeros(ocp.NX)
        target[:3] = _vector(target_position, "target_position")
        if target_velocity is not None:
            target[3:6] = _vector(target_velocity, "target_velocity")
        target[6:10] = Rotation.from_matrix(_rotation(target_rotation)).as_quat()
        s = self.solver
        if self.native:
            return self._solve_native(state, target, mass, inertia, offset)
        ref = np.tile(target, (ocp.N+1, 1))
        ref[:, :3] += self.times * target[3:6]
        s.set_flat("p", ocp.parameters(mass, inertia, ref, offset).ravel())
        self._initial_guess(state, mass)
        s.constraints_set(0, "lbx", state)
        s.constraints_set(0, "ubx", state)
        start = perf_counter_ns()
        status = s.solve()
        self._record(status, perf_counter_ns() - start)
        self.previous = s.get_flat("x").reshape(-1, ocp.NX), s.get_flat("u").reshape(-1, ocp.NU)
        if not all(np.isfinite(v).all() for v in self.previous) or np.any(
                np.linalg.norm(self.previous[0][:, 6:10], axis=1) < 1.e-6):
            raise RuntimeError("Invalid X650 ARC prediction")
        # Downstream load compensation mutates its input. Keep the warm start pristine.
        return self.previous[1][0].copy()

    def _solve_native(self, state, target, mass, inertia, offset):
        status, elapsed, action = self.solver.solve_native(state, target, mass, inertia, offset, self.dt)
        self._record(status, elapsed)
        action = np.asarray(action, dtype=float)
        if action.shape != (ocp.NU,) or not np.isfinite(action).all():
            raise RuntimeError("Invalid native X650 ARC output")
        return action

    def _record(self, status, elapsed):
        self.samples.append((len(self.samples), status, elapsed))
        if status:
            raise RuntimeError(f"X650 ARC solve {len(self.samples)-1} failed with acados status {status}")

    def record_allocation(self, requested, corrected, achieved):
        # "allocated" denotes the allocator's prediction, not a force sensor.
        self.actuation.append(np.concatenate((requested, corrected, achieved)))

    def save(self, out):
        np.savetxt(out / "nmpc.csv", self.samples, fmt="%d", header="tick,status,solve_ns",
                   comments="", delimiter=",")
        if self.actuation:
            header = ",".join(f"{stage}_{key}" for stage in ("raw", "corrected", "allocated")
                              for key in ("fx", "fy", "fz", "mx", "my", "mz"))
            np.savetxt(out / "allocation.csv", self.actuation, header=header, comments="", delimiter=",")
        if not self.samples:
            return {}
        ms = np.array(self.samples)[:, 2] * 1.e-6
        return dict(solver="acados", interface="native" if self.native else "python", algorithm="SQP_RTI", qp="PARTIAL_CONDENSING_HPIPM",
                    horizon_steps=ocp.N, horizon_s=ocp.TF, solves=len(ms),
                    failures=sum(int(status != 0) for _, status, _ in self.samples),
                    mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95)),
                    p99_ms=float(np.percentile(ms, 99)))
