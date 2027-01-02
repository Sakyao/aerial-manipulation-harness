"""X650 free-flight, local ROS 2 trajectory or isolated block lift diagnostics."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation

from .physics_device import DEFAULT as DEFAULT_PHYSICS_DEVICE
from .allocation import Allocator
from .model import GRIPPER_JOINTS, WORK_ARM, X650Model
from .mpc import HoverMPC, LoadCompensation

HZ = 120
DT = 1 / HZ
# Fixed across all X650 benchmark work orders. Historical flight checks and
# explicitly labelled ablations may still select a different observer or ramp.
DEFAULT_FORCE_LIMIT_N = 6.
DEFAULT_SLEW_REFERENCE = True
HOME = np.array([0., 0., 1.2])
STEP = np.array([.18, -.08, .10])


class _ActuatorPort:
    """Expose the actuator sink, never a scene, object or judge API.

    The last outgoing command stays available to the numerical replay tools.
    Ignore the sink's return value so it cannot become another sensor.
    """

    __slots__ = ("_write", "command")

    def __init__(self, plant):
        self._write = plant.step if plant is not None else None

    def step(self, command, arm, finger):
        if self._write is None:
            raise RuntimeError("X650 actuator sink is not connected")
        self._write(command, arm, finger)
        self.command = command, arm, finger


def _inputs(state, target, yaw, arm_goal, grip_goal, ref_v, *, tilting):
    """Check the same robot-only packet before any controller updates its state."""
    p, r, v, w, q, fingers, tilt = state
    vectors = np.asarray((p, v, w, q, target, arm_goal), float)
    fingers, r = np.asarray(fingers, float), np.asarray(r, float)
    if (vectors.shape != (6, 3) or not np.isfinite(vectors).all()
            or fingers.shape != (2,) or not np.isfinite(fingers).all()
            or r.shape != (3, 3) or not np.isfinite(r).all()):
        raise ValueError("Invalid X650 robot state or reference dimensions and values")
    if tilting:
        tilt = np.asarray(tilt, float)
        if tilt.shape != (4,) or not np.isfinite(tilt).all():
            raise ValueError("Expected four finite tilt angles")
    elif tilt is not None:
        raise ValueError("Passive quad has no tilt joints")
    if ref_v is not None:
        ref_v = np.asarray(ref_v, float)
        if ref_v.shape != (3,) or not np.isfinite(ref_v).all():
            raise ValueError("Expected a finite three-axis velocity reference")
    for ref in (yaw, grip_goal):
        if (not np.isscalar(ref) or isinstance(ref, (bool, np.bool_, str, bytes))
                or not np.isrealobj(ref) or not np.isfinite(ref)):
            raise ValueError("Expected finite yaw and finger references")
    p, v, w, q, target, arm_goal = vectors
    return (p, r, v, w, q, fingers, tilt), target, arm_goal, ref_v


class FlightControl:
    """Shared 120 Hz actuator path for ROS, flight checks and visual work orders."""

    def __init__(self, plant, model, compensation=None, *, slew_reference=False, arc_solver=None):
        self.plant = _ActuatorPort(plant)
        self.model = model
        if arc_solver is None:
            self.controller = HoverMPC(model, DT)
        else:
            from .arc_nmpc import ArcNMPC
            self.controller = ArcNMPC(model, DT, arc_solver)
        self.nonlinear = arc_solver is not None
        self.trace_inputs = None
        self.share_fk = self.nonlinear and self.controller.native
        self.allocator = Allocator(model, DT)
        self.compensation = compensation
        self.slew_reference = slew_reference
        self.last_finger_target = None

    def finger_target(self, measured, goal):
        """Limit the servo reference without changing the URDF effort or velocity caps."""
        lim = self.model.limits[GRIPPER_JOINTS[0]]
        origin = self.last_finger_target if self.slew_reference else None
        if origin is None:
            origin = measured
        step = DT * lim.velocity
        target = np.clip(goal, origin - step, origin + step)
        self.last_finger_target = float(np.clip(target, lim.lower, lim.upper))
        return self.last_finger_target

    _cross = staticmethod(np.cross)

    @staticmethod
    def _heading(yaw):
        return Rotation.from_euler("z", yaw).as_matrix()

    def step(self, state, target, yaw, arm_goal, grip_goal, ref_v=None, *, timer=None):
        if timer is not None:
            control_start = perf_counter_ns()
        state, target, arm_goal, ref_v = _inputs(
            state, target, yaw, arm_goal, grip_goal, ref_v, tilting=self.allocator.tilting)
        if self.trace_inputs is not None:
            from .control_replay import pack
            self.trace_inputs.append(pack(state, target, yaw, arm_goal, grip_goal, ref_v))
        p, r, v, w, q, fingers, tilt = state
        grip = float(np.mean(fingers))
        model, ctl, allocator = self.model, self.controller, self.allocator
        compensation = self.compensation
        if self.share_fk:
            frames = model.fk(q, grip, tilt)
            mass, com, inertia = model.inertia_from_frames(frames)
        else:
            mass, com, inertia = model.inertial(q, grip, tilt)
        ref_r = self._heading(yaw)
        # The planner addresses base_link. Both MPCs predict the system COM.
        # As in the frozen-arm prediction, ignore relative joint velocity in the COM correction.
        v_com = v + r @ self._cross(w, com)
        if timer is not None:
            wrench_start = perf_counter_ns()
        if self.nonlinear:
            if not self.share_fk:
                frames = model.fk(q, grip, tilt)
            offset = frames["gripper_tcp_link"][:3, 3] - com
            wrench = ctl._solve(p + r @ com, v_com, r, w, target + ref_r @ com, ref_r,
                                ref_v, mass, inertia, offset)
        else:
            wrench = ctl.wrench(p + r @ com, v_com, r, w, target + ref_r @ com, ref_r,
                                q, target_velocity=ref_v, tilt=tilt)
        if timer is not None:
            timer.elapsed["mpc_wrench"] = perf_counter_ns() - wrench_start
        if self.nonlinear:
            requested = wrench.copy()
        if compensation is not None:
            compensation.update(v_com, w, mass, inertia)
            wrench += compensation.correction(r)
        cmd = (allocator.allocate(wrench, com, tilt) if timer is None else
               timer.call("allocation", allocator.allocate, wrench, com, tilt))
        if self.nonlinear:
            ctl.record_allocation(requested, wrench, cmd.achieved)
        if compensation is not None:
            compensation.record(v_com, w, r, cmd.achieved)
        arm_cmd = ctl.arm_step(np.clip(q, ctl.lower, ctl.upper), arm_goal)
        finger = self.finger_target(grip, grip_goal)
        if timer is None:
            self.plant.step(cmd, arm_cmd, finger)
        else:
            timer.elapsed["control"] = perf_counter_ns() - control_start
            timer.call("plant_step", self.plant.step, cmd, arm_cmd, finger)
        return cmd


def make_control(plant, model, compensation=None, *, slew_reference=False, arc_solver=None, fast_control=False):
    """Use the original controller unless the caller explicitly selects native acceleration."""
    if type(fast_control) is not bool:
        raise ValueError("fast_control must be Boolean")
    from .ros_control import ACTIVE
    link = ACTIVE.get()
    if link is not None:
        if not fast_control or not callable(getattr(arc_solver, "solve_native", None)):
            raise ValueError("The ROS 2 controller requires the native X650 solver")
        return link.bind(plant, model, compensation, slew_reference)
    cls = FlightControl
    if fast_control:
        if not callable(getattr(arc_solver, "solve_native", None)):
            raise ValueError("fast_control requires a native ARC solver")
        from .fast_control import FastFlightControl
        cls = FastFlightControl
    return cls(plant, model, compensation, slew_reference=slew_reference, arc_solver=arc_solver)


def fly(plant, model, seconds, endpoint=None, *, lift_trace=None, compensation=None, arc_solver=None,
        fast_control=False):
    """Physics advances exactly once per control tick. No state resets inside a run."""
    control = make_control(plant, model, compensation, arc_solver=arc_solver, fast_control=fast_control)
    target, yaw, arm_goal, grip_goal = HOME.copy(), 0., WORK_ARM.copy(), .0156
    if lift_trace is not None:
        from . import lift
        arm_goal, grip_goal = lift.ARM, .031
    last_live = False
    received = 0
    history = []
    start = time.monotonic()
    for tick in range(round(seconds * HZ)):
        t = tick * DT
        state = plant.state()
        p, r, v, w, q, fingers, tilt = state
        grip = float(np.mean(fingers))
        ref_v = np.zeros(3)
        if endpoint is not None:
            endpoint.send_state(stamp=t, position=p, orientation=np.roll(Rotation.from_matrix(r).as_quat(), 1),
                                linear_velocity=v, angular_velocity=w, arm=q, gripper=fingers, tilt=tilt)
            ref = endpoint.poll_reference(t)
            if ref is not None:
                received += 1
                target, yaw = np.array(ref["position"]), ref["yaw"]
                ref_v = np.array(ref["velocity"])
                arm_goal = np.array(ref.get("arm", arm_goal))
                grip_goal = ref.get("gripper", grip_goal)
            elif last_live:
                # Command expired. Brake to a hover at the current position, no stale velocity.
                target, yaw = p.copy(), np.arctan2(r[1, 0], r[0, 0])
                arm_goal, grip_goal = q.copy(), grip
            last_live = ref is not None
        if lift_trace is not None:
            if endpoint is None:
                target, grip_goal = lift.reference(t, model)
            # Measure the workpiece for scoring only. No pose feedback to the controller.
            tcp = p + r @ model.fk(q, grip, tilt)["gripper_tcp_link"][:3, 3]
            lift_trace.append(np.r_[t, plant.stock_position(), tcp, fingers])
        elif endpoint is None and t >= 1.:
            target = HOME + STEP
            yaw = .10
            arm_goal = WORK_ARM + [.06, -.04, -.02]
            grip_goal = .026
        cmd = control.step(state, target, yaw, arm_goal, grip_goal, ref_v)
        history.append(np.r_[t, p, target, Rotation.from_matrix(r).as_euler("xyz"), yaw, q, arm_goal,
                             grip, grip_goal, cmd.thrust, tilt if tilt is not None else np.zeros(4),
                             fingers, last_live])
        if endpoint is not None:
            time.sleep(max(0., start + (tick+1)*DT - time.monotonic()))
    a = np.asarray(history)
    if not np.isfinite(a).all():
        raise RuntimeError("Non-finite physical state")
    pos_err = np.linalg.norm(a[:, 1:4] - a[:, 4:7], axis=1)
    summary = dict(variant=model.variant, control_hz=HZ, mass_kg=model.mass, ticks=len(a),
                   ros_reference_ticks=received, final_base_m=a[-1, 1:4].tolist(),
                   final_target_m=a[-1, 4:7].tolist(), final_error_mm=float(pos_err[-1]*1000),
                   tail_max_error_mm=float(np.max(pos_err[-HZ//2:])*1000),
                   max_roll_pitch_deg=float(np.rad2deg(np.max(np.abs(a[:, 7:9])))),
                   final_yaw_error_deg=float(np.rad2deg(np.arctan2(np.sin(a[-1, 9]-a[-1, 10]),
                                                                     np.cos(a[-1, 9]-a[-1, 10])))),
                   final_arm_max_error_deg=float(np.rad2deg(np.max(np.abs(a[-1, 11:14]-a[-1, 14:17])))),
                   final_finger_error_mm=float(np.max(np.abs(a[-1, 27:29]-a[-1, 18]))*1000),
                   max_finger_asymmetry_mm=float(np.max(np.abs(a[:, 27]-a[:, 28]))*1000),
                   max_motor_thrust_n=float(np.max(a[:, 19:23])))
    if compensation is not None:
        summary.update(vertical_compensation_n=float(compensation.bias[0]),
                       roll_pitch_compensation_nm=compensation.bias[1:].tolist())
    if endpoint is None:
        summary["hover_max_error_mm"] = float(np.max(pos_err[:HZ])*1000)
    elif received:
        # A watchdog hover tracks a *different* target. Report command error separately.
        live = np.flatnonzero(a[:, -1])
        last = live[-1]
        goal = a[last, 4:7]
        summary.update(last_command_target_m=goal.tolist(),
                       last_tracking_t_s=float(a[last, 0]),
                       last_tracking_error_mm=float(pos_err[last]*1000),
                       final_to_command_mm=float(np.linalg.norm(a[-1, 1:4]-goal)*1000),
                       hold_ticks_after_command=int(len(a) - last - 1))
    summary["controller"] = "arc_nmpc" if control.nonlinear else "linear"
    summary["fast_control"] = fast_control
    if control.nonlinear:
        summary["solver_interface"] = "native" if control.controller.native else "python"
        summary["solver_failures"] = sum(int(status != 0) for _, status, _ in control.controller.samples)
        summary["solver_calls"] = len(control.controller.samples)
    return a, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("tilt", "quad"), default="tilt")
    parser.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
    parser.add_argument("--arc-native", action="store_true", help="Use the compiled acados step wrapper")
    parser.add_argument("--fast-control", action="store_true", help="Batch X650 control math with --arc-native")
    parser.add_argument("--arc-solver", type=Path, help="Precompiled X650 acados directory (tilt only)")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--device", default=DEFAULT_PHYSICS_DEVICE)
    parser.add_argument("--ros", action="store_true")
    parser.add_argument("--stock-lift", action="store_true",
                        help="Isaac Lab only, scripted lift of the calibration block")
    parser.add_argument("--compensate-load", action="store_true",
                        help="Estimate the external vertical force and moments during the fixed-arm lift")
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    if opts.fast_control and not opts.arc_native:
        parser.error("--fast-control requires --arc-native")
    if opts.arc_native and not opts.arc_solver:
        parser.error("--arc-native requires --arc-solver DIR")
    if opts.arc_solver and opts.variant != "tilt":
        parser.error("--arc-solver requires tilt actuation")
    if opts.compensate_load and (not opts.stock_lift or opts.variant != "tilt"):
        parser.error("--compensate-load is for the tilt --stock-lift diagnostic only")
    if opts.stock_lift:
        if opts.engine != "isaac" or opts.seconds is not None:
            parser.error("--stock-lift requires --engine isaac and its own timeline without --seconds")
        from . import lift
        opts.seconds = lift.SECONDS
    elif opts.seconds is None:
        opts.seconds = 6.
    if not np.isfinite(opts.seconds) or opts.seconds < 2:
        parser.error("An episode needs at least two seconds")
    out = opts.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    model = X650Model(opts.variant)
    solver = None
    if opts.arc_solver:
        from .arc_nmpc import open_solver
        solver = open_solver(opts.arc_solver, native=opts.arc_native)
    endpoint = nullcontext()
    if opts.ros:
        from arc_x650.endpoint import SimEndpoint
        endpoint = SimEndpoint(model.variant)
    app = plant = None
    try:
        with endpoint as io:
            if opts.engine == "isaac":
                from .kit_runtime import prepare
                prepare(out / "kit")
                from isaaclab.app import AppLauncher
                app = AppLauncher(headless=True, enable_cameras=False, physics="physx", device=opts.device,
                                  visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
                from .isaac_import import convert
                usd = convert(model, out / "usd")
                from .isaac_plant import IsaacPlant
                plant = IsaacPlant(model, usd, DT, opts.device, stock_lift=opts.stock_lift)
            else:
                from .mujoco_plant import MujocoPlant
                plant = MujocoPlant(model, DT)
            lift_trace = [] if opts.stock_lift else None
            compensation = LoadCompensation(DT) if opts.compensate_load else None
            history, summary = fly(plant, model, opts.seconds, io, lift_trace=lift_trace,
                                   compensation=compensation, arc_solver=solver, fast_control=opts.fast_control)
            summary.update(engine=opts.engine, ros=opts.ros)
            if opts.stock_lift:
                np.savetxt(out / "lift.csv", lift_trace, delimiter=",", comments="",
                           header="t,stock_x,stock_y,stock_z,tcp_x,tcp_y,tcp_z,left_finger,right_finger")
                summary.update(lift.score(np.asarray(lift_trace)))
            np.savetxt(out / "flight.csv", history, delimiter=",", comments="",
                       header="t,x,y,z,ref_x,ref_y,ref_z,roll,pitch,yaw,ref_yaw,j1,j2,j3,ref_j1,ref_j2,ref_j3,"
                              "finger,ref_finger,thrust0,thrust1,thrust2,thrust3,tilt0,tilt1,tilt2,tilt3,"
                              "left_finger,right_finger,live")
            (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(json.dumps(summary))
            if opts.ros and not summary["ros_reference_ticks"]:
                raise RuntimeError("No valid ROS reference received")
    except Exception:
        import traceback
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        if plant is not None:
            plant.close()
        if app is not None:
            app.close(exit_code=1 if sys.exc_info()[0] is not None else 0)


if __name__ == "__main__":
    main()
