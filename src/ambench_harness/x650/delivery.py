"""Continuous X650 pick and delivery. Only the offline judge consumes object poses."""
from contextlib import ExitStack
import numpy as np
from scipy.spatial.transform import Rotation

from . import rgbd, workcell
from .flight import HZ
from .targets import base_for_pad_center

SECONDS = 42
TICKS = HZ * SECONDS
FPS = 24
# Extend the arm below the skids. The final link points vertically down.
ARM = np.deg2rad([-55., 35., -70.])
PHASES = ("pick", "carry", "lower", "open", "retreat")
BOUNDS = (17.5, 32.25, 35.25, 37.25)
VIEW_TICK = round(5.25 * HZ)


def _blend(t, start, end):
    u = np.clip((t-start)/(end-start), 0., 1.)
    return u**3*(10. + u*(-15. + 6.*u))


def trajectory(model, start, arm, grasp, destination, *, view=None, carry_offset_m=0.):
    """Smooth top-down path from measured grasp and public support locations."""
    t = np.arange(TICKS) / HZ
    phase = np.searchsorted(BOUNDS, t, side="right")
    # Interpolate at the TCP so that turning the body does not sweep the
    # gripper around a half-metre arc. Use the benchmark peak speed limits.
    offset = -base_for_pad_center(model, np.zeros(3), yaw=0., arm=arm)
    initial = start + offset
    tcp = np.tile(initial, (len(t), 1))
    heading = np.zeros_like(t)
    first, begin, end = initial, 0., 5.
    if view is not None:
        first = np.asarray(view["position"]) + Rotation.from_euler("z", view["yaw"]).apply(offset)
        heading = view["yaw"] * _blend(t, 0., 5.)
        tcp += _blend(t, 0., 5.)[:, None] * (first-initial)
        begin, end = VIEW_TICK / HZ, 7.25
    if grasp is None:
        if view is None:
            raise ValueError("Missing grasp and observation plan")
        # Only this prefix is executable until fresh camera data arrive.
        p = tcp - Rotation.from_euler("z", heading[:, None]).apply(offset)
        return t, phase, p, np.gradient(p, 1./HZ, axis=0), heading, np.full_like(t, .031)
    yaw = float(grasp["yaw"]) - heading[-1]
    if view is not None:
        yaw -= np.rint(yaw / np.pi) * np.pi
    if abs(yaw) > np.pi/2 + .02 or not np.isfinite(yaw):
        raise ValueError("Expected nearest symmetric jaw heading")
    center = np.asarray(grasp["center"], float)
    above = center.copy()
    above[2] = initial[2]
    extraction = center + [0., 0., .14]
    across = extraction.copy()
    across[:2] = destination[:2]
    # Same public tray heights and 15 mm release clearance as the benchmark.
    release = across.copy()
    release[2] = center[2] + destination[2] - .920 + .015
    for t0, t1, a, b in ((begin, end, first, above), (5.5, 11.1, above, center),
                         (13.1, 15.8, center, extraction), (17.5, 31.75, extraction, across),
                         (32.25, 34.5, across, release), (37.25, 40.35, release, release+[0., 0., .16])):
        tcp += _blend(t, t0, t1)[:, None] * (b-a)
    heading += yaw*_blend(t, begin, end)
    p = tcp - Rotation.from_euler("z", heading[:, None]).apply(offset)
    velocity = np.gradient(p, 1./HZ, axis=0)
    grip = .031 * (1 - _blend(t, 12., 12.5) + _blend(t, 35.25, 35.75))
    plan = t, phase, p, velocity, heading, grip
    if carry_offset_m:
        from .carry_variant import apply
        return apply(plan, offset_m=carry_offset_m)
    return plan


def tcp_pose(model, state):
    p, r, _, _, arm, fingers, tilt = state
    local = model.fk(arm, np.mean(fingers), tilt)["gripper_tcp_link"]
    return np.r_[p+r @ local[:3, 3], Rotation.from_matrix(r @ local[:3, :3]).as_quat()]


def skid_height(state):
    """Conservative lower bound on the landing skids' world Z (metres)."""
    p, r = state[:2]
    return p[2] - .3266*r[2, 2] - .1648*abs(r[2, 1]) - .16*abs(r[2, 0]) - .009


def no_grasp(error):
    return dict(success=False, outcome="no_grasp", detail=str(error),
                stages=dict(grasp=False, transport=None, release=None, place=None, retreat=None))


def execute(plant, control, case, home, grasp, out, video, *, ros=False, timing=False,
            view=None, reobserve=None, carry_offset_m=0.):
    model = control.model
    if view is not None and (ros or reobserve is None or grasp is not None):
        raise ValueError("An active view requires an uncommitted direct grasp and a camera callback")
    t, phase, targets, velocities, yaw, grip = trajectory(
        model, home, ARM, grasp, case["destination"], view=view, carry_offset_m=carry_offset_m)
    rejected = None
    trace, flight = [], []
    frames = []
    writer = None
    phases = [PHASES[i] for i in phase]
    with ExitStack() as streams:
        if timing:
            from .timing import StepTiming
            timer = StepTiming()
            for axis in (() if control.nonlinear else (control.controller.position, control.controller.attitude)):
                streams.callback(setattr, axis, "timer", axis.timer)
                axis.timer = timer
        if ros:
            from arc_x650.endpoint import SimEndpoint
            from . import ros_i1
            endpoint = streams.enter_context(SimEndpoint(model.variant))
            plan = ros_i1.plan(out, t, targets, velocities, yaw, ARM, grip)
            received = []
        for k, time_s in enumerate(t):
            if timing:
                timer.reset()
            state = plant.state()
            if view is not None and k == VIEW_TICK:
                grasp, error = reobserve(state)
                if error is not None:
                    rejected = no_grasp(error)
                    break
                _, _, targets, velocities, yaw, grip = trajectory(
                    model, home, ARM, grasp, case["destination"], view=view, carry_offset_m=carry_offset_m)
            if k == 0 or phase[k] != phase[k-1]:
                print(f"X650 step {k} {phases[k]}", flush=True)
            # Record true pose for later scoring. No true object measurements enter control.
            trace.append(np.r_[time_s, plant.stock_pose(), tcp_pose(model, state), state[5]])
            if video and k % (HZ // FPS) == 0:
                image = rgbd.overview_frame(plant.sim, plant.scene)
                if writer is None:
                    from imageio_ffmpeg import write_frames
                    writer = write_frames(str(out / "overview.mp4"), size=image.shape[1::-1],
                                          fps=FPS, codec="libx264", macro_block_size=2,
                                          ffmpeg_log_level="error", output_params=["-threads", "1"])
                    writer.send(None)
                    streams.callback(writer.close)
                writer.send(np.ascontiguousarray(image))
                frames.append(k)
            if ros:
                row = (timer.call("ros_exchange", ros_i1.exchange, endpoint, state, plan[k])
                       if timing else ros_i1.exchange(endpoint, state, plan[k]))
                received.append(row)
                pos, velocity, heading, arm, finger = row[1:4], row[4:7], row[7], row[8:11], row[11]
            else:
                pos, velocity, heading, arm, finger = targets[k], velocities[k], yaw[k], ARM, grip[k]
            if timing:
                cmd = control.step(state, pos, heading, arm, finger, velocity, timer=timer)
            else:
                cmd = control.step(state, pos, heading, arm, finger, velocity)
            flight.append(np.r_[time_s, phase[k], state[0], Rotation.from_matrix(state[1]).as_quat(),
                                 state[4], state[6], pos, heading, finger, skid_height(state),
                                 cmd.thrust, control.compensation.bias])
            if timing:
                timer.finish()
        if ros:
            ros_i1.publish(endpoint, SECONDS, plant.state())
            np.savetxt(out / "ros_received.csv", received, delimiter=",", comments="",
                       header=ros_i1.HEADER + ",seq,stamp")
    a = np.asarray(trace)
    b = np.asarray(flight)
    np.savetxt(out / "states.csv", a, delimiter=",", comments="",
               header="t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right")
    np.savetxt(out / "flight.csv", b, delimiter=",", comments="",
               header="t,phase,base_x,base_y,base_z,qx,qy,qz,qw,j1,j2,j3,tilt0,tilt1,tilt2,tilt3,"
                      "ref_x,ref_y,ref_z,ref_yaw,ref_grip,skid_z,thrust0,thrust1,thrust2,thrust3,fz,mx,my")
    if video:
        np.savetxt(out / "video_ticks.csv", frames, fmt="%d", header="physics_tick", comments="")
    result = rejected or workcell.score(case, plant.report, a, phases, expected_ticks=TICKS)
    if timing:
        result["timing"] = timer.save(out, HZ, ros=ros, video=video)
    if ros:
        result["ros_reference_ticks"] = len(received)
    if not rejected and case["job"] == "I1":
        result["audit"] = workcell.audit(case, plant.report, a, phases)
    elif not rejected:
        from .l1_diagnostics import metrics
        result["diagnostics"] = metrics(case, plant.report, a, phases)
    result.update(ticks=len(a), seconds=len(a)/HZ, video_frames=len(frames), video_fps=FPS if video else None,
                  phase_start_s={"pick": 0.} if rejected else dict(zip(PHASES, (0., *BOUNDS))),
                  min_skid_z_m=float(b[:, 21].min()),
                  max_stock_step_m=float(np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).max()))
    return result
