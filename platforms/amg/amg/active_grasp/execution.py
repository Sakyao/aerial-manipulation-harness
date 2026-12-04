"""Bounded, continuously stepped MPC execution for active grasping."""

import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from amg.active_grasp.planner import Pose, angle_error, ee_quaternion, heading
from amg.active_grasp.locator import LocatorTimeout
from amg.active_grasp.vision import array_from_sim
from amg.cfgops.grasp.shelf import BOWL_INNER_RADIUS, BOWL_WALL_HEIGHT
from amg.core.control.loop import MpcSolveError
from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import EeReference
from amg.core.planning.shelf_expert import hasPayload

# How far the arm - not the airframe - is expected to travel from the standoff to the grasp.
# Small enough to stay inside the arm's workspace, large enough that the final move is a
# reach rather than a nudge.
GRASP_REACH_M = 0.060


class EpisodeFailure(RuntimeError):
    pass


class Motion(EeReference):
    timeVaryingYaw = True

    def __init__(self, start, stop, t, speed, gripper, correction_start=None, correction_end=None):
        super().__init__(start.point, ee_quaternion(start.yaw))
        self.start, self.stop = start, stop
        self.t = t
        self.turn = angle_error(stop.yaw, start.yaw)
        self.correction_start = np.zeros(3) if correction_start is None else np.asarray(correction_start)
        self.correction_end = (self.correction_start if correction_end is None
                               else np.asarray(correction_end))
        self.base_start_delta = start.base() - Pose(start.point, start.yaw, start.arm).base()
        self.base_stop_delta = stop.base() - Pose(stop.point, stop.yaw, stop.arm).base()
        command_delta = stop.point + self.correction_end - start.point - self.correction_start
        self.duration = max(0.12, 1.5 * np.linalg.norm(stop.point - start.point) / speed,
                            1.5 * np.linalg.norm(command_delta) / speed,
                            1.5 * abs(self.turn) / 0.42,
                            1.5 * np.max(np.abs(stop.joints() - start.joints())) / 0.24)
        self.gripper = gripper

    def blend(self, t):
        progress = np.clip((t - self.t) / self.duration, 0.0, 1.0)
        return progress * progress * (3 - 2 * progress)

    def nominal_position(self, t):
        return self.start.point + self.blend(t) * (self.stop.point - self.start.point)

    def correction_at(self, t):
        return self.correction_start + self.blend(t) * (self.correction_end - self.correction_start)

    def position(self, t):
        return self.nominal_position(t) + self.correction_at(t)

    def yawAt(self, t):
        return self.start.yaw + self.blend(t) * self.turn

    def levelQuatAt(self, t):
        return ee_quaternion(self.yawAt(t))

    def armAt(self, t):
        return self.start.joints() + self.blend(t) * (self.stop.joints() - self.start.joints())

    def baseAt(self, t):
        blend = self.blend(t)
        return (Pose(self.nominal_position(t), self.yawAt(t), self.armAt(t)).base()
                + (1 - blend) * self.base_start_delta + blend * self.base_stop_delta)

    def gripperAt(self, t):
        return self.gripper


@dataclass(frozen=True)
class GraspWindow:
    xy: float
    z: tuple[float, float]

    @classmethod
    def from_observation(cls, contact, observation, support):
        center_z, half_height = observation.center[2], observation.height / 2
        bottom, top = center_z - half_height, center_z + half_height
        if support is not None:
            bottom = max(bottom, support + 0.018)
            # Two independent estimates of the top: the patch centroid plus half its extent,
            # and the support plus the measured height. Taking the smaller one truncates the
            # object whenever the board edge hides its lower part - which is the view the
            # robot gets looking into a shelf. Measured case: an 80 mm can read as 53 mm, the
            # top landed 2 mm above the grasp point, and the window collapsed to 5.9 mm
            # against a 6 mm floor. Keep the larger estimate; "upper" is still capped 25 mm
            # above the grasp point, so this cannot open a window far outside the object.
            top = max(top, support + observation.height)
        lower = max(-0.012, bottom + 0.008 - contact.point[2])
        upper = min(0.025, top - 0.008 - contact.point[2])
        if upper - lower < 0.006:
            # The window collapses when the grasp height and the observed object extent
            # disagree: if contact_z sits at or above the observed top, "upper" clamps to
            # nothing and the span goes negative. Report both so the next run says which.
            print("[active-grasp] window too small: contact_z=%.4f support=%s "
                  "obs_center_z=%.4f obs_height=%.4f bottom=%.4f top=%.4f "
                  "lower=%.4f upper=%.4f span_mm=%.1f"
                  % (contact.point[2], None if support is None else round(float(support), 4),
                     center_z, observation.height, bottom, top, lower, upper,
                     (upper - lower) * 1000), flush=True)
            raise EpisodeFailure("grasp_contact_window_too_small")
        # Lateral tolerance stays a quality bound, not merely a feasibility one. Testing the
        # geometric limit (JAW_CLEARANCE_M - half width = 34 mm for the can) confirmed the
        # hardware can close on an off-centre grasp: all three episodes registered
        # aperture 0.0260, i.e. the jaws did hold the can, at 31.5 mm and 37.8 mm offsets that
        # this bound rejects. But both of those then failed at lift and withdraw - a can held
        # near its edge is unstable. Only the 4.7 mm grasp completed. So widening the bound
        # does not buy success, it only makes "align" report a bad grasp as a good one and
        # hides the real defect, which is that the loop settles tens of millimetres off.
        return cls(min(0.020, 0.40 * observation.width), (lower, upper))

    def accepts(self, actual, target, ignore_depth=False):
        error = actual.point - target.point
        if ignore_depth:
            # Judging alignment at the standoff: the end effector is deliberately one reach
            # short of the grasp point along the approach axis, so that component says nothing
            # about whether the insertion will land between the jaws. Only the cross-track and
            # vertical components do.
            axis = heading(target.yaw)
            error = error - float(error @ axis) * axis
        return (np.linalg.norm(error[:2]) < self.xy and self.z[0] < error[2] < self.z[1]
                and abs(angle_error(actual.yaw, target.yaw)) < 0.10)


class Execution:
    def __init__(self, scene, runner, controller, video, scorer, duration, debug=False):
        self.scene, self.runner, self.controller = scene, runner, controller
        self.robot, self.sim = runner.uam, runner.sim
        self.video, self.scorer = video, scorer
        self.step = 0
        self.duration = duration
        self.debug = debug
        self.gripper = GripperConfig.openValue
        self.last_mpc = None
        self.motion_phase = "initial"
        self.insert_started = False
        # Per-stage acceptance record. The episode result is one number, which says nothing
        # about which capability failed; this keeps the decomposition so a run can be read as
        # "perception 6/6, align 2/6" instead of "0/6".
        self.stages = []

    @property
    def t(self):
        return self.step * self.runner.physicsDt

    def pose(self):
        ee, _, _ = self.robot.getEEPose(toolOffset=self.robot.kin.toolOffset)
        base, q = self.robot.getBasePose()
        yaw = self.robot.kin.eulerZyxFromQuaternion(q)[2]
        return Pose(np.asarray(ee).copy(), yaw, self.robot.getArmJointPositions().copy(), np.asarray(base).copy())

    def linkPose(self, name):
        """World pose of a named link, with the simulator's XYZW quaternion."""
        robot = self.robot.robot
        idx = robot.body_names.index(name)
        data = robot.data
        positions = getattr(data, "body_link_pos_w", None)
        if positions is None:
            positions, quaternions = data.body_pos_w, data.body_quat_w
        else:
            quaternions = data.body_link_quat_w
        return array_from_sim(positions)[0, idx], array_from_sim(quaternions)[0, idx]

    def snapshot(self):
        """One frame of everything needed to attribute an insertion failure."""
        basePos, baseQuat = self.robot.getBasePose()
        baseLinkPos, baseLinkQuat = self.linkPose("base_link")
        link4Pos, link4Quat = self.linkPose("manipulation_link4_roll_link")
        ee, _, _ = self.robot.getEEPose(toolOffset=self.robot.kin.toolOffset)
        r = Rotation.from_quat(link4Quat)
        tip = link4Pos + r.apply([self.robot.kin.toolOffset, 0.0, 0.0])
        return {
            "t": round(float(self.t), 3),
            "base_pos": np.round(basePos, 5).tolist(),
            "base_quat_xyzw": np.round(baseQuat[[1, 2, 3, 0]], 5).tolist(),
            "base_link_pos": np.round(baseLinkPos, 5).tolist(),
            "base_link_quat_xyzw": np.round(baseLinkQuat, 5).tolist(),
            "link4_pos": np.round(link4Pos, 5).tolist(),
            "link4_quat_xyzw": np.round(link4Quat, 5).tolist(),
            "joints_deg": np.rad2deg(self.robot.getArmJointPositions()).round(2).tolist(),
            "ee_fk": np.round(np.asarray(ee), 5).tolist(),
            "ee_link4_plus_tool": np.round(tip, 5).tolist(),
            "gripper": round(float(self.robot.getGripperPosition()), 4),
        }

    def target_pose(self):
        ref = self.controller.reference
        if isinstance(ref, Motion):
            return Pose(ref.nominal_position(self.t), ref.yawAt(self.t), ref.armAt(self.t), ref.baseAt(self.t))
        return Pose(ref.position(self.t), ref.yawAt(self.t))

    def reference_correction(self):
        ref = self.controller.reference
        return ref.correction_at(self.t) if isinstance(ref, Motion) else np.zeros(3)

    def tick(self):
        if not self.sim.is_running():
            raise EpisodeFailure("simulation_stopped")
        if self.t >= self.duration:
            raise EpisodeFailure("episode_timeout")
        if self.step % self.runner.decimation == 0:
            try:
                self.controller.step(self.t, requireValidSolution=True)
            except MpcSolveError as exc:
                self.last_mpc = str(exc)
                raise EpisodeFailure("mpc_failed") from exc
            self.scorer(self.t, self.pose().point, self.robot.getGripperPosition(), self.gripper)
        self.controller.holdCommand()
        self.scene.writeData()
        self.sim.step()
        self.scene.update(self.sim.get_physics_dt())
        self.runner.callPhysicsStep()
        if self.video is not None:
            self.video.capture()
        self.step += 1

    def move(self, stop, speed=0.20, xy=0.040, z=0.055, timeout=4.0, correction=None,
             monitor=None, hold_base=False, mode="auto"):
        ref_start = self.target_pose()
        actual = self.pose()
        former_correction = self.reference_correction()
        desired_correction = former_correction if correction is None else correction
        start = ref_start
        if np.linalg.norm(ref_start.point - actual.point) >= 0.075:
            start = actual
            former_correction = self.controller.reference.position(self.t) - actual.point

        # Anchor both poses to the measured base. Every base reference in the stack
        # (Pose.base, Motion.baseAt, motion_failure) is otherwise derived from
        # point - tool_offsets(joints), which sits ~0.3 m away from the real airframe:
        # the controller settles on a wrong height and the clearance check puts the rotor
        # ring where the base is not. measured_base makes those derivations use reality
        # for the absolute anchor, while the kinematic model is still used for the part it
        # is good at - the change of the end-effector offset when the arm reconfigures.
        base_now = np.asarray(self.robot.getBasePose()[0], dtype=float)
        if start.measured_base is None:
            start.measured_base = base_now
        # Which body moves is the decision this whole stack kept getting wrong: a stale
        # station, a base that followed the arm too far, an arm that folded to its limit
        # trying to cover a transfer. It is stated explicitly here instead of being inferred
        # from the distance, and "auto" keeps the historical heuristic for the call sites
        # that have not been reclassified yet.
        travel = float(np.linalg.norm(stop.point - start.point))
        resolved = self.resolveMode(mode, hold_base, travel)
        if resolved == "base":
            # The airframe takes the remaining distance so the arm keeps its posture.
            stop.measured_base = base_now + (stop.point - actual.point)
        else:
            # "arm" and "hold": the airframe stays where it actually is now.
            stop.measured_base = base_now
        if self.debug:
            print("[active-mode] %-12s wanted=%-5s used=%-5s travel=%.3f speed=%.2f"
                  % (self.motion_phase, mode, resolved, travel, speed), flush=True)

        reference = Motion(start, stop, self.t, speed, self.gripper, former_correction, desired_correction)
        self.controller.reference = reference
        finished = self.t + reference.duration
        stable_since, prev, prev_t = None, actual, self.t
        recent = [(self.t, actual.point)]
        check_dt = self.runner.controlDt
        next_check = self.t + check_dt
        # Where the airframe was told to end up. Poses that name arm joints can be
        # back-solved from the arm posture; a transfer like withdraw or carry names no arm
        # joints, so this used to be None and the airframe was never checked at all - which
        # is why those two stages could miss by 47-71 mm while the end effector looked
        # almost converged. Fall back to the station the move itself just commanded.
        base_ref = stop.base() if stop.arm is not None else stop.measured_base
        trace = None
        if self.debug and self.motion_phase == "insert":
            try:
                first = self.snapshot()
            except (AttributeError, ValueError, TypeError, IndexError) as exc:
                print(f"[active-insert] link pose unavailable: {exc}", flush=True)
            else:
                trace = deque(maxlen=15)
                print("[active-insert] start " + json.dumps(first), flush=True)
                print(f"[active-insert] target={np.round(stop.point, 5).tolist()} "
                      f"yaw={stop.yaw:+.4f} arm_ref_deg="
                      f"{np.rad2deg(stop.joints()).round(2).tolist()} "
                      f"base_ref={None if base_ref is None else base_ref.round(5).tolist()}",
                      flush=True)
        z_min, z_max = (-z, z) if np.isscalar(z) else z
        while self.t < finished + timeout:
            self.tick()
            if self.t + 1e-8 < next_check:
                continue
            actual = self.pose()
            if monitor is not None:
                monitor(actual)
            if trace is not None:
                trace.append(self.snapshot())
            # The instantaneous difference between two control ticks is dominated by the arm
            # quivering in place, so a settled pose reads as 0.6 m/s of movement. Compare the
            # mean of the newer half of a 0.4 s window against the older half instead: a
            # quiver cancels, an actual transfer does not.
            recent.append((self.t, actual.point))
            while len(recent) > 4 and self.t - recent[0][0] > 0.40:
                recent.pop(0)
            if len(recent) >= 4:
                half = len(recent) // 2
                older = np.mean([p for _, p in recent[:half]], axis=0)
                newer = np.mean([p for _, p in recent[half:]], axis=0)
                span = max(recent[-1][0] - recent[0][0], 1e-6)
                speed_now = float(np.linalg.norm(newer - older) / (0.5 * span))
            else:
                speed_now = float(np.linalg.norm(actual.point - prev.point) / max(self.t - prev_t, 1e-6))
            prev, prev_t, next_check = actual, self.t, self.t + check_dt
            error = actual.point - stop.point
            aligned = (self.t >= finished and np.linalg.norm(error[:2]) < xy and z_min < error[2] < z_max
                       and abs(angle_error(actual.yaw, stop.yaw)) < 0.10 and speed_now < 0.050)
            if aligned and base_ref is not None:
                aligned = np.linalg.norm(self.robot.getBasePose()[0] - base_ref) < 0.09
            if not aligned:
                stable_since = None
            elif stable_since is None:
                stable_since = self.t
            elif self.t - stable_since >= 0.22:
                self.last_move_error = error.copy()
                return True
        actual = self.pose()
        base_actual = self.robot.getBasePose()[0]
        print(f"[active-move] {self.motion_phase} unreached: "
              f"ee_error_mm={((actual.point - stop.point) * 1000).round(1).tolist()} "
              f"ee_command={reference.position(self.t).round(4).tolist()} "
              f"base_actual={np.round(base_actual, 4).tolist()} "
              f"base_ref={None if base_ref is None else base_ref.round(4).tolist()} "
              f"yaw_err={abs(angle_error(actual.yaw, stop.yaw)):.3f} speed={speed_now:.4f} "
              f"finished_s={reference.duration:.2f} "
              f"arm_actual_deg={np.rad2deg(actual.joints()).round(1).tolist()} "
              f"arm_ref_deg={np.rad2deg(stop.joints()).round(1).tolist()} "
              # The angle the servo was actually given, after L1 compensation. Separating
              # this from the reference tells apart "the servo cannot hold the command"
              # (compensation is small, actual lags) from "the compensation moved the
              # command away" (compensation is large and opposite to the lag).
              f"arm_cmd_deg={np.rad2deg(np.asarray(self.appliedArmCmd(), dtype=float)).round(1).tolist()} "
              f"planned_s={reference.duration:.2f} settle_s={timeout:.2f}", flush=True)
        if trace:
            for row in trace:
                print("[active-insert] tail " + json.dumps(row), flush=True)
            cmd = getattr(self.controller, "lastArmCmd", None)
            print(f"[active-insert] tail_state lastArmCmd_deg="
                  f"{None if cmd is None else np.round(np.rad2deg(cmd), 2).tolist()} "
                  f"yaw_err={abs(angle_error(actual.yaw, stop.yaw)):.4f} "
                  f"ee_speed={speed_now:.4f} "
                  f"base_err_m={None if base_ref is None else round(float(np.linalg.norm(base_actual - base_ref)), 5)}",
                  flush=True)
        self.last_move_error = actual.point - stop.point
        return False

    @staticmethod
    def resolveMode(mode, hold_base, travel):
        """Decide which body carries the motion. "auto" is the legacy distance rule."""
        if mode in ("base", "arm", "hold"):
            return mode
        if hold_base:
            return "hold"
        return "base" if travel >= 0.12 else "arm"

    def base_move(self, stop, **kwargs):
        """Only the airframe moves; the end effector rides along with it."""
        return self.move(stop, mode="base", **kwargs)

    def arm_move(self, stop, **kwargs):
        """Only the arm moves; the airframe holds the station it is actually at."""
        return self.move(stop, mode="arm", **kwargs)

    def hold_station(self, stop, **kwargs):
        """Turn or settle in place: no translation, the end effector swings with the body."""
        return self.move(stop, mode="hold", **kwargs)

    def look(self, yaw, speed=0.30, timeout=5.0):
        """Turn to a heading without translating the airframe."""
        base = np.asarray(self.robot.getBasePose()[0], dtype=float)
        present = self.pose()
        body = Rotation.from_euler("z", -present.yaw).apply(present.point - base)
        target = base + Rotation.from_euler("z", yaw).apply(body)
        self.hold_station(Pose(target, yaw), speed=speed, timeout=timeout)

    def appliedArmCmd(self):
        """The joint angles the servo was actually given, after L1 compensation."""
        l1 = getattr(self.controller, "l1", None)
        cmd = getattr(l1, "appliedArmCmd", None) if l1 is not None else None
        if cmd is None:
            return np.zeros(len(self.pose().joints()))
        return cmd

    def recordStage(self, stage, ok, error=None, note=None):
        entry = {"stage": stage, "ok": bool(ok)}
        if error is not None:
            entry["err_mm"] = np.round(np.asarray(error, dtype=float) * 1000, 1).tolist()
        if note is not None:
            entry["note"] = note
        self.stages.append(entry)

    def require_move(self, name, stop, **kwargs):
        self.motion_phase = name
        if name == "insert":
            self.insert_started = True
        print(f"[active] {name}: {np.round(stop.point, 3).tolist()} yaw={stop.yaw:+.2f}", flush=True)
        reached = bool(self.move(stop, **kwargs))
        self.recordStage(name, reached, getattr(self, "last_move_error", None))
        if not reached:
            raise EpisodeFailure(name + "_unreached")

    def hold(self, seconds, gripper=None):
        if gripper is not None:
            self.gripper = gripper
        pose = self.target_pose()
        self.controller.reference = Motion(pose, pose, self.t, 0.1, self.gripper,
                                           self.reference_correction())
        until = self.t + seconds
        while self.t < until:
            self.tick()

    def query(self, operation, *args, max_wait):
        """Keep the MPC tracking the observation pose while the service responds."""
        start = monotonic()
        sim_start = self.t
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="active-vlm")
        future = pool.submit(operation, *args)
        try:
            while not future.done():
                if monotonic() - start >= max_wait:
                    raise EpisodeFailure("vlm_timeout")
                self.tick()
                # Avoid consuming seconds of simulated time during a millisecond of host wait.
                delay = (self.t - sim_start) - (monotonic() - start)
                if delay > 0:
                    sleep(min(delay, self.runner.physicsDt))
            try:
                return future.result()
            except LocatorTimeout as exc:
                raise EpisodeFailure("vlm_timeout") from exc
            except Exception as exc:
                raise EpisodeFailure("vlm_service_error") from exc
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def align_grasp(self, contact, observation, planner, target_obstacles, anchor=None):
        support = planner.mapping.support_height(observation.center, observation.width, observation.height)
        window = GraspWindow.from_observation(contact, observation, support)
        self.motion_phase = "grasp_align"
        # Align where the arm still has authority, before the jaws are pushed into the shelf.
        # The end effector is then short of the grasp point along the approach axis, so the
        # window is judged on the cross-track and vertical components only; the insertion
        # supplies the depth.
        ignore_depth = anchor is not None
        anchor = contact.point if anchor is None else np.asarray(anchor.point, dtype=float)
        axis = heading(contact.yaw)
        desired = np.array(anchor, dtype=float)
        desired[2] += np.clip(0.008, window.z[0] + 0.003, window.z[1] - 0.003)
        # Short alignment move: the airframe holds station, so the clearance check for the
        # target pose must use the same measured base as the current pose.
        target = Pose(desired, contact.yaw, contact.arm,
                      measured_base=np.asarray(self.robot.getBasePose()[0], dtype=float))
        limit = np.array([0.035, 0.035, 0.060])

        def inside(pose):
            return window.accepts(pose, contact, ignore_depth=ignore_depth)

        def monitor(actual):
            # A collision floor, not the edge of the grasp window. The window is the success
            # criterion, and leaving it is exactly what the correction loop exists to repair;
            # raising on it killed correctable episodes. Measured case: lateral 3.6 mm
            # (essentially perfect), z 18.1 mm low, a +22.1 mm correction already computed -
            # the episode died 2 mm before it could apply it. The floor is now physical: the
            # grasp point stays clear of the shelf board by more than a finger thickness.
            if support is not None and actual.point[2] < support + 0.015:
                raise EpisodeFailure("grasp_alignment_below_window")
            if support is None and actual.point[2] < contact.point[2] + window.z[0] - 0.030:
                raise EpisodeFailure("grasp_alignment_below_window")
            # The window is derived from the observed object geometry: when it accepts, the
            # object is inside the jaws by measurement, and the few millimetres to it (or to
            # the item next to it on the shelf) are the grasp itself, not a collision. Only
            # poses outside that window still have to prove clearance against the map.
            if inside(actual):
                return
            if not planner.clear_motion(actual, actual, target_obstacles):
                print("[active-grasp] align blocked in place: ee=%s target=%s"
                      % (actual.point.round(4).tolist(), contact.point.round(4).tolist()),
                      flush=True)
                raise EpisodeFailure("grasp_alignment_blocked")

        settled = True
        # What this loop last asked for. Kept here rather than read back from the motion:
        # reference_correction() returns correction_at(now), which is a partial ramp whenever
        # the previous move timed out, and accumulating those partials as if they were the
        # achieved offset is what made the loop oscillate.
        self.align_correction = np.zeros(3)
        for attempt in range(4):
            actual = self.pose()
            if settled and inside(actual):
                monitor(actual)
                print(f"[active-grasp] preclose={actual.point.round(4).tolist()} "
                      f"target={contact.point.round(4).tolist()} window_z_mm={np.round(np.array(window.z) * 1000, 1).tolist()}",
                      flush=True)
                # Measured against the pose this loop actually aims at: at the
                # standoff the reach to the grasp point is not an error.
                self.recordStage("align", True, actual.point - desired)
                return actual
            if attempt == 3:
                break
            # Report the residual clearance but do not veto: this move is a few centimetres
            # of arm travel from a pose the airframe is already holding, so the position
            # checks are evaluating geometry the robot has demonstrably reached (the same
            # reason the transit check before the standoff stopped vetoing). A genuinely
            # blocked correction still fails by not converging, and monitor() still enforces
            # the observed grasp window.
            detail = planner.motion_failure(actual, target, target_obstacles)
            if detail is not None:
                print("[active-grasp] align residual: ee=%s wanted=%s err_mm=%s constraint=%s"
                      % (actual.point.round(4).tolist(), target.point.round(4).tolist(),
                         ((actual.point - target.point) * 1000).round(1).tolist(),
                         detail.get("constraint")),
                      flush=True)
            # Accumulate on what was actually commanded. The commanded offset is an
            # integrator over the measured miss, but its base has to be the request, not the
            # ramp: measured case - a 6.6 mm increase in the request swept the end effector
            # 59.7 mm because move() rebased its start onto the whole reference-actual gap.
            previous = self.align_correction
            error = desired - actual.point
            if ignore_depth:
                # Commanding along the approach axis here would silently do the insertion
                # early, before the jaws have been centred.
                error = error - float(error @ axis) * axis
            corrected = np.clip(previous + 0.85 * error, -limit, limit)
            if np.linalg.norm(corrected - previous) < 0.001:
                break
            print(f"[active-grasp] align try={attempt + 1} "
                  f"ee_error_mm={((actual.point - desired) * 1000).round(1).tolist()} "
                  f"correction_mm={(corrected * 1000).round(1).tolist()}", flush=True)
            # 1.6 s was shorter than the arm needs to cover the full 35 mm correction and then
            # hold still for the 0.22 s stability window, so most attempts ended unsettled -
            # and an unsettled attempt can never be accepted, however well placed it is.
            self.align_correction = corrected.copy()
            settled = self.move(target, speed=0.040, xy=window.xy, z=window.z,
                                timeout=2.4, correction=corrected, monitor=monitor)
        # The last correction may still have been converging when the loop gave up. Settle
        # once and take a final measurement instead of failing on a pose read mid-motion -
        # an unsettled attempt can never be accepted, however well it was placed.
        self.hold(0.3)
        actual = self.pose()
        if inside(actual):
            monitor(actual)
            print(f"[active-grasp] aligned_at={actual.point.round(4).tolist()} "
                  f"anchor={desired.round(4).tolist()} "
                  f"window_z_mm={np.round(np.array(window.z) * 1000, 1).tolist()}"
                  f"{' standoff' if ignore_depth else ''}",
                  flush=True)
            self.recordStage("align", True, actual.point - desired)
            return actual
        raise EpisodeFailure("grasp_alignment_failed")


def pick_and_place(execution, planner, plan, observation, bowl):
    """Execute a validated insertion and use measured gripper/robot state for all transitions."""
    active = execution
    target_obstacles = planner.mapping.target_obstacles(observation)
    if not planner.clear_motion(active.pose(), plan.pre):
        raise EpisodeFailure("pregrasp_blocked")
    active.require_move("pregrasp", plan.pre, xy=0.040)
    # The pre-grasp pose is a standoff, so travelling from it to the contact pose is a
    # transfer, not a reach: the distance rule routed it to the airframe and the arm kept
    # its posture, which is why insert errors always tracked the base. Split it - the
    # airframe carries the bulk of the distance, the arm covers the last few centimetres.
    reach = plan.contact.point - plan.pre.point
    span = float(np.linalg.norm(reach))
    standoff = None
    if span > GRASP_REACH_M + 0.02:
        axis = reach / span
        standoff = Pose(plan.contact.point - axis * GRASP_REACH_M, plan.contact.yaw,
                        plan.contact.arm)
        # Report the transit but do not veto on it: the standoff is a few centimetres from
        # the grasp point, where the jaws are meant to be close to the object being grasped.
        # align_grasp validates this region with the observed window, and a genuinely
        # blocked transit shows up as the move itself failing to converge.
        transit = planner.motion_failure(plan.pre, standoff, target_obstacles)
        if transit is not None:
            print("[active-grasp] approach transit flagged: %s" % transit, flush=True)
        active.require_move("approach", standoff, speed=0.075, xy=0.045)
    # Align here, at the standoff, then push in a straight line. This used to run the other
    # way round - insert first, then correct inside the shelf - where the arm is already
    # extended towards its limit and a lateral correction has nowhere to go. Measured on that
    # arrangement: corrections saturated at the 35 mm limit while the residual swung between
    # -22 and -48 mm, and the episode ended in grasp_alignment_failed.
    # Align wherever the arm actually stopped, not only when a computed standoff exists: with
    # a pre-grasp already close to the contact the airframe never moves, and that was the case
    # in all three runs of the first attempt at this change, so alignment still happened after
    # the jaws were already in.
    staging = active.pose()
    axial = float(np.linalg.norm(plan.contact.point - staging.point))
    aligned = active.align_grasp(plan.contact, observation, planner, target_obstacles,
                                 anchor=staging if axial > 0.03 else None)
    # The insertion inherits what the loop just measured, so the jaws close on the point that
    # was validated rather than on the nominal one.
    shift = np.zeros(3) if axial <= 0.03 else aligned.point - staging.point
    grasp_point = plan.contact.point + shift
    # Diagnostic hook: start the insertion a fixed distance off the aligned point, so an
    # alignment case can be reproduced on demand instead of waiting for a scene to throw one.
    bias = float(os.environ.get("AMG_GRASP_Z_BIAS", "0") or 0.0)
    if bias:
        grasp_point = grasp_point + np.array([0.0, 0.0, bias])
        print("[active-grasp] insert bias_mm=%.1f target=%s"
              % (bias * 1000, grasp_point.round(4).tolist()), flush=True)
    active.require_move("insert",
                        Pose(grasp_point, plan.contact.yaw, plan.contact.arm,
                             plan.contact.base()),
                        speed=0.040, xy=0.060, z=0.065, mode="arm")
    aligned = active.pose()
    offset = observation.center - aligned.point
    active.motion_phase = "close"
    active.hold(0.55, GripperConfig.closeValue)
    aperture = active.robot.getGripperPosition()
    print(f"[active-grasp] contact={plan.contact.point.round(4).tolist()} "
          f"preclose={aligned.point.round(4).tolist()} "
          f"postclose={active.pose().point.round(4).tolist()} aperture={aperture:.4f}",
          flush=True)
    held = bool(hasPayload(aperture))
    active.recordStage("close", held, note="aperture=%.4f" % aperture)
    if not held:
        raise EpisodeFailure("empty_grasp")
    # A held payload keeps the stack oscillating well past the default 4 s settle window,
    # so the motion never reports "stopped" and lift times out on speed, not on position.
    active.require_move("lift", plan.lift, speed=0.065, xy=0.045, timeout=10.0)
    if not hasPayload(active.robot.getGripperPosition()):
        raise EpisodeFailure("payload_lost")
    # A 0.37-0.58 m pull-out is the longest pure-arm-then-airframe move; the measured
    # residual is ~47 mm, so the default 45 mm gate failed on the noise floor.
    active.require_move("withdraw", plan.withdraw, speed=0.14, xy=0.060)
    active.hold(0.75)
    if not hasPayload(active.robot.getGripperPosition()):
        raise EpisodeFailure("payload_lost")
    if bowl is None:
        return

    yaw = plan.withdraw.yaw
    carried = (np.array([offset @ heading(yaw), offset @ heading(yaw + np.pi / 2), offset[2]]),
               min(0.040, max(observation.height, observation.width) / 2))
    carry_start = active.target_pose()
    # Release geometry, computed before the route so the route can end at the standoff:
    # the airframe parks the payload directly above the bowl and the arm alone lowers it
    # the last few centimetres. Leaving that descent to the airframe made it a transfer the
    # base had to absorb, carrying the same steady-state error the grasp used to suffer.
    bottom_target = max(0.038, BOWL_WALL_HEIGHT + 0.045 + offset[2] - observation.height / 2)
    release_point = np.asarray(bowl) + [0, 0, bottom_target + observation.height / 2] - offset
    release = Pose(release_point, yaw)
    approach = Pose(release_point + [0, 0, GRASP_REACH_M], yaw)
    # Try a straight transfer and then one intermediate waypoint. Both are tested against
    # observed obstacles and the nominal swept rotor/tool/payload envelopes.
    routes = [[approach]]
    for retreat in (0.23, 0.43, 0.63):
        back = carry_start.point - retreat * heading(yaw)
        for height in (max(carry_start.point[2], approach.point[2]),
                       max(carry_start.point[2], approach.point[2]) + 0.20):
            high = back.copy()
            high[2] = height
            routes.append([Pose(back, yaw), Pose(high, yaw), approach])
    route = next((points for points in routes if all(
        planner.clear_motion(a, b, target_obstacles, carried)
        for a, b in zip([carry_start] + points[:-1], points)
    )), None)
    if route is None:
        raise EpisodeFailure("carry_path_blocked")
    for point in route:
        active.require_move("carry", point, speed=0.19, timeout=12.0)
        if not hasPayload(active.robot.getGripperPosition()):
            raise EpisodeFailure("payload_lost")

    if not planner.clear_motion(active.pose(), release):
        raise EpisodeFailure("release_path_blocked")
    # Arm-only descent: the airframe is already over the bowl and must hold still.
    active.require_move("lower", release, speed=0.050, xy=0.045, z=0.045, mode="arm")
    ee = active.pose().point
    estimated = ee + offset
    radius = min(observation.width * 0.75, 0.08)
    bottom = estimated[2] - bowl[2] - observation.height / 2
    if not (np.linalg.norm(estimated[:2] - bowl[:2]) < min(0.045, BOWL_INNER_RADIUS - radius)
            and 0.008 < bottom < 0.095 and ee[2] > bowl[2] + BOWL_WALL_HEIGHT + 0.017):
        print("[active-grasp] release check: ee=%s estimated=%s bowl=%s offset=%s "
              "radius=%.4f bottom=%.4f need=%s"
              % (ee.round(4).tolist(), estimated.round(4).tolist(), np.round(bowl, 4).tolist(),
                 np.round(offset, 4).tolist(), radius, bottom,
                 [round(float(np.linalg.norm(estimated[:2] - bowl[:2])), 4),
                  round(float(min(0.045, BOWL_INNER_RADIUS - radius)), 4),
                  round(float(bowl[2] + BOWL_WALL_HEIGHT + 0.017), 4)]),
              flush=True)
        active.recordStage("release", False, estimated - np.asarray(bowl))
        raise EpisodeFailure("release_alignment_failed")
    active.recordStage("release", True, estimated - np.asarray(bowl))
    if not hasPayload(active.robot.getGripperPosition()):
        raise EpisodeFailure("payload_lost")

    # The release check judges an *estimated* object position (measured end effector plus the
    # offset measured at grasp time). Two episodes with the same estimate can still differ in
    # outcome, so the deciding variable is not in that estimate. Log what actually happens:
    # the true object position just before the jaws open and after it has settled, plus the
    # airframe attitude. Diagnostics only - nothing here feeds the controller.
    def trueObject():
        try:
            return np.asarray(active.scene.getTargetPose()[0], dtype=float)
        except Exception:
            return None

    try:
        _, baseQuat = active.robot.getBasePose()
        roll, pitch, _ = active.robot.kin.eulerZyxFromQuaternion(baseQuat)
    except Exception:
        roll, pitch = 0.0, 0.0
    before = trueObject()
    active.hold(0.48, GripperConfig.openValue)
    active.require_move("retreat", approach, speed=0.10)
    active.hold(0.75)
    after = trueObject()
    if before is not None and after is not None:
        print("[active-grasp] drop: ee=%s bowl=%s att_deg=[%.1f, %.1f] "
              "true_before=%s true_after=%s lateral_mm before=%.1f after=%.1f drift_mm=%.1f"
              % (ee.round(4).tolist(), np.round(bowl, 4).tolist(),
                 np.rad2deg(roll), np.rad2deg(pitch),
                 before.round(4).tolist(), after.round(4).tolist(),
                 float(np.linalg.norm(before[:2] - bowl[:2])) * 1000,
                 float(np.linalg.norm(after[:2] - bowl[:2])) * 1000,
                 float(np.linalg.norm(after[:2] - before[:2])) * 1000),
              flush=True)
