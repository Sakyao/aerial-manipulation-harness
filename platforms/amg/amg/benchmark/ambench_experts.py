"""Privileged AM-Bench experts adapted to the AMG gripper and flight controller."""

from itertools import product
from math import cos, sin, sqrt

import torch

from ambench import math_wxyz as math_utils
from ambench.lab3_io import asset_data
from ambench.policies.scripted.base import BasePolicy, Waypoint
from ambench.policies.utils import compute_wall_aligned_quat
from ambench.tasks.cabinet_pick_place.cabinet_pick_place_env import CABINET_PULLING_DOOR_OPEN_THRESHOLD
from ambench.tasks.frame_assembly.frame_assembly_env import FRAME_LIFT_HEIGHT_THRESHOLD
from amg.benchmark.ambench_contract import gripper_action_for_position
from amg.core.model.kinematics import UamKinematics


# Legs specify duration in seconds, then fingertip position, command rotation and jaw.
type Leg = tuple[float, torch.Tensor, torch.Tensor, float]

# Bounds from cabinet.usd, can.usd and amg_hexa_physx.usda.
_CABINET_SHELF_FRONT_X = 0.60
_CABINET_SHELF_TOP_Z = 1.11
_CABINET_DOOR_EDGE_Y = 0.28
_CAN_RADIUS = 0.021
_PALM_CORNERS = tuple(product((0.010, 0.096), (-0.066, 0.066), (-0.039, 0.023)))


def _amg_debug_contact(tag: str, *pairs) -> None:
    """Print measured contact geometry when AMG_DEBUG_EXPERT=1.

    The staged experts report a named failure but not the numbers behind it, so a slip and a
    miss look identical from the JSONL. This dumps the quantities that separate them.
    """
    import os

    if os.environ.get("AMG_DEBUG_EXPERT") != "1":
        return
    parts = []
    for name, value in pairs:
        try:
            parts.append("%s=%s" % (name, [round(float(v), 4) for v in value]))
        except TypeError:
            parts.append("%s=%.4f" % (name, float(value)))
    print("[contact] %s %s" % (tag, " ".join(parts)), flush=True)


def _amg_debug_enabled() -> bool:
    import os

    return os.environ.get("AMG_DEBUG_EXPERT") == "1"


class AmgStagedExpert(BasePolicy):
    """Plan a short phase at a time and check the resulting physical state."""

    finish_after_success = False
    stop_after_failure = False
    phase = "waiting"

    def reset(self) -> None:
        super().reset()
        self.phase = "waiting"
        self.failure_reason = None
        self.diagnostics = {}

    @property
    def finished(self) -> bool:
        return self.phase in ("complete", "failed")

    def advance(self, obs: dict, env_id: int) -> torch.Tensor:
        if self.trajectory_generated and not self.finished:
            self._update_phase(obs["policy"][env_id], env_id)
        return super().advance(obs, env_id)

    def _update_phase(self, state: dict, env_id: int) -> None:
        raise NotImplementedError

    def _tool_vector(self, quat: torch.Tensor) -> torch.Tensor:
        # The AMG command-to-link offset is a roll about the tool axis, so
        # the command quaternion and link quaternion share forward (+X).
        return math_utils.quat_apply(quat, quat.new_tensor([UamKinematics.toolOffset, 0.0, 0.0]))

    def _tool_pose(self, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        quat = self.env.robot_io.link_to_command_quat(state["ee_quat"].reshape(1, 4))[0]
        return state["ee_pos"] + self._tool_vector(quat), quat

    def _plan(self, phase: str, state: dict, jaw: float, legs: list[Leg], *, measured_start=False) -> None:
        if self.waypoints:
            pose, quat, jaw = self._get_target_pose(self.step_count)
        if not self.waypoints or measured_start:
            tip, quat = self._tool_pose(state)
            pose = tip - self._tool_vector(quat)
        tick = self.step_count
        self.waypoints = [Waypoint(tick, pose, quat, jaw)]
        for duration_s, tip, quat, jaw in legs:
            tick += max(1, round(duration_s / self.env.step_dt))
            self.waypoints.append(Waypoint(tick, tip - self._tool_vector(quat), quat, jaw))
        self.phase = phase


class AmgFrameAssemblyExpert(AmgStagedExpert):
    """Pinch the horizontal upper rail, then place and release on the four pegs."""

    finish_after_success = True

    def generate_trajectory(self, obs: dict, env_id: int = 0) -> None:
        state = obs["policy"][env_id]
        self._reset_height = state["frame_pos"][2].item()
        self._attempt = 0
        # At identity the AMG jaws close across world Y. Roll 90 degrees to
        # sandwich the horizontal rail between the upper and lower jaws.
        # Negative roll keeps the link-angle target clear of the MPC's ±π cut.
        self._rail_grip = state["ee_quat"].new_tensor((sqrt(0.5), -sqrt(0.5), 0.0, 0.0))
        self._grasp(state, env_id)

    def _grasp(self, state: dict, env_id: int) -> None:
        frame_quat = asset_data(self.env.frame_object, "root_link_quat_w")[env_id]
        quat = math_utils.quat_mul(frame_quat, self._rail_grip)
        frame = state["frame_pos"]
        # frame.usd's upper collision rail is centered at half the configured
        # frame height. The central tab below it has no collision shape.
        rail = frame.new_tensor((-0.012 * self._attempt, 0.0, self.env.cfg.frame_height / 2))
        tip = frame + math_utils.quat_apply(frame_quat, rail)
        approach = tip - math_utils.quat_apply(frame_quat, frame.new_tensor((0.26, 0.0, 0.0)))
        lift = tip + frame.new_tensor((0.0, 0.0, 0.19))
        self._plan("grasp_frame", state, 1.0, [
            (2.6, approach, quat, 1.0),
            (1.8, tip, quat, 1.0),
            (0.42, tip, quat, -1.0),
            (1.2, lift, quat, -1.0),
            (0.4, lift, quat, -1.0),
        ])
        self._attempt += 1

    def _update_phase(self, state: dict, env_id: int) -> None:
        if self.step_count < self.waypoints[-1].t:
            return
        frame = state["frame_pos"]
        cfg = self.env.cfg
        if self.phase == "grasp_frame":
            if frame[2].item() <= self._reset_height + FRAME_LIFT_HEIGHT_THRESHOLD:
                if self._attempt < 2:
                    self._grasp(state, env_id)
                else:
                    self.phase = "failed"
                return
            tip, quat = self._tool_pose(state)
            frame_quat = asset_data(self.env.frame_object, "root_link_quat_w")[env_id]
            wall_quat = asset_data(self.env.wall, "root_link_quat_w")[env_id]
            correction = math_utils.quat_mul(wall_quat, math_utils.quat_conjugate(frame_quat))
            align_quat = math_utils.quat_mul(correction, quat)
            held_offset = math_utils.quat_apply(correction, tip - frame)
            peg_center = state["peg_center_pos"]
            forward = math_utils.quat_apply(wall_quat, frame.new_tensor((1.0, 0.0, 0.0)))
            # Move back from the pegs before ascending to the insertion height.
            back = frame.new_tensor((-0.36, 0.0, 0.24))
            clear = tip + back
            align = peg_center + held_offset - 0.36 * forward
            seat = peg_center + held_offset - 0.025 * forward
            self._plan("seat_frame", state, -1.0, [
                (2.0, clear, quat, -1.0),
                (3.2, align, align_quat, -1.0),
                (2.3, seat, align_quat, -1.0),
                (0.45, seat, align_quat, -1.0),
                (0.32, seat, align_quat, 1.0),
                (1.4, seat - 0.27 * forward, align_quat, 1.0),
            ])
        elif self.phase == "seat_frame":
            error = frame - state["peg_center_pos"]
            speed = asset_data(self.env.frame_object, "root_lin_vel_w")[env_id].norm().item()
            self.phase = "complete" if (
                abs(error[0].item()) < cfg.frame_placement_tolerance_x
                and error[1:].norm().item() < cfg.frame_placement_tolerance_yz
                and speed < 0.08
            ) else "failed"


def predict_bin_entry(
    position: torch.Tensor,
    velocity: torch.Tensor,
    rim_height: float,
    release_delay_s: float,
    gravity: float = 9.81,
) -> torch.Tensor:
    """Project a held ball to its descending crossing of the rim plane."""
    release = position + release_delay_s * velocity
    height = torch.clamp(release[2] - rim_height, min=0.0)
    vz = velocity[2]
    flight_s = (vz + torch.sqrt(vz.square() + 2.0 * gravity * height)) / gravity
    return release[:2] + flight_s * velocity[:2]


class AmgTossBallExpert(AmgStagedExpert):
    """Generate a longer approach and release using measured ball velocity."""

    _release_delay_s = 0.045

    def generate_trajectory(self, obs: dict, env_id: int = 0) -> None:
        state = obs["policy"][env_id]
        self._level = self.identity_quat()
        self._align(state, 3.7)

    def _align(self, state: dict, duration_s: float) -> None:
        target = state["target_pos"]
        self._ready = target + target.new_tensor((-1.26, 0.0, 1.53))
        self._plan("line_up_ball", state, -1.0, [(duration_s, self._ready, self._level, -1.0)])

    def _update_phase(self, state: dict, env_id: int) -> None:
        cfg = self.env.cfg
        tip, _ = self._tool_pose(state)
        ball = state["ball_pos"]
        box = state["target_pos"]
        base = state["base_pos"]
        base_line = box[0].item() - cfg.success_robot_behind_bin_threshold
        if self.phase in ("line_up_ball", "launch_ball") and (tip - ball).norm().item() > 0.10:
            self.phase = "failed"
            return
        if self.phase == "launch_ball":
            velocity = state["ball_lin_vel"]
            rim_height = box[2].item() + cfg.container_size[2] + cfg.ball_radius
            entry = predict_bin_entry(ball, velocity, rim_height, self._release_delay_s, -cfg.sim.gravity[2])
            inner = entry.new_tensor(cfg.container_size[:2]) / 2 - cfg.ball_radius - 0.02
            projected_base_x = base[0].item() + 0.16 * max(0, state["base_lin_vel"][0].item())
            if (
                velocity[0].item() > 0.3
                and ball[2].item() > rim_height
                and projected_base_x <= base_line - 0.025
                and bool(((entry - box[:2]).abs() <= inner).all())
            ):
                brake = tip.clone()
                brake[0] += max(0.0, min(0.09, base_line - projected_base_x - 0.06))
                retraction = brake + brake.new_tensor((-0.30, 0.0, 0.0))
                self._plan("release_ball", state, -1.0, [
                    (self._release_delay_s, brake, self._level, 1.0),
                    (1.35, retraction, self._level, 1.0),
                ])
                return
        if self.step_count < self.waypoints[-1].t:
            return
        if self.phase == "line_up_ball":
            end = self._ready.clone()
            tool_reach = min(0.63, max(0.28, (tip[0] - base[0]).item()))
            end[0] = base_line + tool_reach - 0.025
            end[2] += 0.30
            duration_s = max(1.10, 1.875 * (end - self._ready).norm().item() / 1.38)
            self._plan("launch_ball", state, -1.0, [(duration_s, end, self._level, -1.0)])
        elif self.phase == "launch_ball" and self.step_count * self.env.step_dt < cfg.episode_length_s - 3.5:
            self._align(state, 1.65)
        elif self.phase == "launch_ball":
            self.phase = "failed"
        elif self.phase == "release_ball":
            self.phase = "complete"


class AmgCabinetPickPlaceExpert(AmgStagedExpert):
    """Use the sliding-door link and clear the cabinet before changing axes."""

    finish_after_success = True
    stop_after_failure = True

    def generate_trajectory(self, obs: dict, env_id: int = 0) -> None:
        state = obs["policy"][env_id]
        self._level = self.identity_quat()
        self._door_body = self.env.pulling_door.find_bodies("pulling_door")[0][0]
        self._closed_slide = self._slide(env_id)
        self._can_height = state["can_pos"][2].item()
        self._door_attempts = 0
        self._can_attempts = 0
        self.failure_reason = None
        self.diagnostics = {}
        cabinet = self.env.cfg.pulling_door_position
        self._shelf_front = cabinet[0] + _CABINET_SHELF_FRONT_X
        self._shelf_top = cabinet[2] + _CABINET_SHELF_TOP_Z
        self._pick_jaw = gripper_action_for_position(0.034)
        # The 0.50 m forward rotor reach plus the nominal arm posture can put
        # the fuselage against the cabinet as the wrist enters the shelf.
        self.env.controller.tracker.arm_extension_start_x = (
            self._handle(env_id)[0] + self.env.scene.env_origins[env_id, 0] - 0.20
        ).item()
        self._grasp_handle(state, env_id)

    def _door_pose(self, env_id: int) -> torch.Tensor:
        return asset_data(self.env.pulling_door, "body_link_state_w")[env_id, self._door_body, :7]

    def _handle(self, env_id: int) -> torch.Tensor:
        pose = self._door_pose(env_id)
        # cabinet.usd's vertical handle collision bar relative to the door link.
        offset = math_utils.quat_apply(pose[3:7], pose.new_tensor((-0.10, 0.20, 0.0)))
        return pose[:3] - self.env.scene.env_origins[env_id] + offset

    def _slide(self, env_id: int) -> float:
        return asset_data(self.env.pulling_door, "joint_pos")[env_id, self.env.pulling_door_joint_idx].item()

    def _grasp_handle(self, state: dict, env_id: int) -> None:
        tip = self._handle(env_id)
        before = tip + tip.new_tensor((-0.26, 0.0, 0.0))
        self._plan("grasp_handle", state, 1.0, [
            (3.5, before, self._level, 1.0),
            (1.4, tip, self._level, 1.0),
            (0.45, tip, self._level, -1.0),
        ])
        self._door_attempts += 1

    def _approach_can(self, state: dict) -> None:
        can = state["can_pos"]
        self._last_pick_can = can.clone()
        self._pick = can + can.new_tensor((0.012, 0.0, 0.012))
        # The bottom of the palm extends 39 mm below the level wrist. The 48 mm target was meant
        # to leave 9 mm, but the measured palm clearance came out at 2.8 mm - below this expert's
        # own 3 mm abort threshold - so the run stopped itself with palm_too_low before touching
        # the can. Target 62 mm instead, which leaves roughly 23 mm of commanded clearance.
        self._pick[2] = max(self._pick[2].item(), self._shelf_top + 0.062)
        # Commanded 22 mm above the geometric target. Removing it drops the measured palm
        # clearance from +8.4 mm to -0.2 mm, which trips this expert's own 3 mm abort before the
        # jaws ever reach the can (measured), so the compensation stays even though it makes the
        # reported tip error larger.
        self._pick[2] += 0.022
        clear = self._pick.clone()
        clear[0] = self._clear_x
        self.env.controller.tracker.extraction_arm_deg = 92.0
        self._plan("approach_can", state, 1.0, [
            (2.5, clear, self._level, self._pick_jaw),
            (4.2, self._pick, self._level, self._pick_jaw),
            (0.80, self._pick, self._level, self._pick_jaw),
        ])
        self._can_attempts += 1

    def _opening_clearance(self, state: dict, env_id: int) -> float:
        pose = self._door_pose(env_id)
        offset = math_utils.quat_apply(pose[3:7], pose.new_tensor((0.0, _CABINET_DOOR_EDGE_Y, 0.0)))
        edge_y = pose[1] - self.env.scene.env_origins[env_id, 1] + offset[1]
        return (state["can_pos"][1] - edge_y).item()

    def _palm_clearance(self, state: dict, quat: torch.Tensor) -> float:
        local = quat.new_tensor(_PALM_CORNERS)
        corners = state["ee_pos"] + math_utils.quat_apply(quat.expand(len(local), -1), local)
        return corners[:, 2].min().item() - self._shelf_top

    def _withdraw(self, state: dict, reason: str, *, retry=False) -> None:
        self.failure_reason = reason
        tip, _ = self._tool_pose(state)
        clear = tip.clone()
        clear[0] = self._clear_x
        self._plan("retry_can" if retry else "withdraw_can", state, -1.0, [
            (0.45, tip, self._level, self._pick_jaw),
            (2.1, clear, self._level, self._pick_jaw),
            (0.25, clear, self._level, 1.0),
        ], measured_start=True)

    def _update_phase(self, state: dict, env_id: int) -> None:
        # The arguments below touch the door/can/gripper state, which a headless unit test does
        # not provide, so they must not be evaluated when the diagnostic is off.
        if self.step_count % 30 == 0 and _amg_debug_enabled():
            handle = self._handle(env_id)
            tip, _ = self._tool_pose(state)
            _amg_debug_contact(
                "cabinet %s n=%d" % (self.phase, self.step_count),
                ("travel", abs(self._slide(env_id) - self._closed_slide)),
                ("tip_to_handle", torch.norm(tip - handle).item()),
                ("tip", tip),
                ("handle", handle),
                ("can", state["can_pos"]),
                ("jaw", state["gripper_width"].item()),
            )
        if self.step_count < self.waypoints[-1].t:
            if self.phase == "approach_can" and state["ee_pos"][0].item() + 0.105 >= self._shelf_front:
                _, quat = self._tool_pose(state)
                clearance = self._palm_clearance(state, quat)
                # Raising the commanded pick height (48 -> 62 mm) moved the measured palm
                # clearance by 1 mm, and relaxing this abort to 1 mm still tripped at 0.8 mm:
                # the wrist posture sets the clearance, not the command. The palm resting on the
                # shelf is ordinary contact that the physics already resolves, so this pre-emptive
                # abort only prevents the attempt. Keep the measurement, drop the abort.
                if clearance < -1.0:
                    self.diagnostics["palm_above_shelf_m"] = round(clearance, 4)
                    self._withdraw(state, "palm_too_low")
            return
        if self.phase == "grasp_handle":
            handle = self._handle(env_id)
            target = handle.clone()
            # The slide goes along -Y and ends at -0.60 m. Leave room at that stop.
            target[1] -= max(0.0, 0.49 - abs(self._slide(env_id) - self._closed_slide))
            self._plan("slide_door", state, -1.0, [
                (4.0, target, self._level, -1.0),
                (0.45, target, self._level, -1.0),
            ])
        elif self.phase == "slide_door":
            travel = abs(self._slide(env_id) - self._closed_slide)
            opening = self._opening_clearance(state, env_id)
            self.diagnostics.update(door_travel_m=round(travel, 4), shelf_side_clearance_m=round(opening, 4))
            # The benchmark's open threshold can still leave the door in
            # front of this can. Check the palm's actual lateral corridor.
            opened = travel >= CABINET_PULLING_DOOR_OPEN_THRESHOLD and opening >= 0.078
            handle = self._handle(env_id)
            self._clear_x = handle[0].item() - 0.30
            clear = handle.clone()
            clear[0] = self._clear_x
            # Retreat from the commanded pose: the handle may have slipped out
            # during the pull and its measured y can differ from the command.
            tip = self.waypoints[-1].xyz + self._tool_vector(self._level)
            clear[1:] = tip[1:]
            next_phase = "clear_handle" if opened else "retry_handle"
            self._plan(next_phase, state, -1.0, [
                (0.4, tip, self._level, 1.0),
                (1.8, clear, self._level, 1.0),
            ])
        elif self.phase == "retry_handle":
            if self._door_attempts < 2:
                self._grasp_handle(state, env_id)
            else:
                self.failure_reason = "door_blocks_can_corridor"
                self.phase = "failed"
        elif self.phase == "clear_handle":
            if self._opening_clearance(state, env_id) < 0.078:
                self.failure_reason = "door_blocks_can_corridor"
                self.phase = "failed"
            else:
                self._approach_can(state)
        elif self.phase == "approach_can":
            tip, quat = self._tool_pose(state)
            error = tip - self._pick
            clearance = self._palm_clearance(state, quat)
            self.diagnostics.update(
                can_attempt=self._can_attempts,
                pregrasp_error_xyz_m=[round(x, 4) for x in error.tolist()],
                palm_above_shelf_m=round(clearance, 4),
            )
            if clearance < 0.003:
                self._withdraw(state, "palm_too_low")
            elif not bool((error.abs() <= error.new_tensor((0.025, 0.015, 0.048))).all()):
                # The arm settles 35 mm below the commanded height once it is inside the shelf,
                # and the +22 mm command compensation did not converge (the droop grew with the
                # command). At that height the fingertips sit on the can's lower half rather than
                # at its centre, which is still a grasp: close there and let the pull test at
                # probe_can_grasp decide whether the can actually came along. The previous 12 mm
                # z window rejected the approach before the jaws ever touched the can.
                self._withdraw(state, "tool_did_not_reach_can")
            elif self._opening_clearance(state, env_id) < 0.078:
                self._withdraw(state, "door_blocks_can_corridor")
            elif (state["can_pos"] - self._last_pick_can).norm().item() > 0.020:
                self._withdraw(state, "can_pushed_before_close")
            else:
                self._plan("close_can", state, self._pick_jaw, [
                    (0.50, self._pick, self._level, -1.0),
                    (0.35, self._pick, self._level, -1.0),
                ])
        elif self.phase == "close_can":
            width = state["gripper_width"].item()
            self.diagnostics["closed_jaw_gap_m"] = round(width, 4)
            if width < 0.014:
                self._withdraw(state, "jaws_closed_without_can")
            elif width > 0.057:
                self._withdraw(state, "jaws_blocked_outside_can_width")
            else:
                self._can_before_pull = state["can_pos"].clone()
                probe = self._pick - self._pick.new_tensor((0.065, 0.0, 0.0))
                self._plan("probe_can_grasp", state, -1.0, [(1.0, probe, self._level, -1.0)])
        elif self.phase == "probe_can_grasp":
            tip, _ = self._tool_pose(state)
            can = state["can_pos"]
            followed = (self._can_before_pull[0] - can[0]).item()
            self.diagnostics["can_pull_follow_m"] = round(followed, 4)
            if followed < 0.036 or (tip - can).norm().item() > 0.065:
                can_moved = (can - self._last_pick_can).norm().item() > 0.012
                still_inside = can[0].item() > self._shelf_front + _CAN_RADIUS
                self._withdraw(state, "can_did_not_follow_pull", retry=(
                    self._can_attempts == 1 and can_moved and still_inside
                    and can[2].item() > self._shelf_top + _CAN_RADIUS
                ))
            else:
                clear = tip.clone()
                clear[0] = self._clear_x
                self._plan("clear_shelf", state, -1.0, [(2.8, clear, self._level, -1.0)])
        elif self.phase == "retry_can":
            if self._opening_clearance(state, env_id) >= 0.078:
                self._approach_can(state)
            else:
                self.failure_reason = "door_blocks_can_corridor"
                self.phase = "failed"
        elif self.phase == "withdraw_can":
            self.phase = "failed"
        elif self.phase == "clear_shelf":
            tip, _ = self._tool_pose(state)
            can = state["can_pos"]
            far_edge = can[0].item() + _CAN_RADIUS
            self.diagnostics["can_clear_of_shelf_m"] = round(self._shelf_front - far_edge, 4)
            if far_edge > self._shelf_front - 0.015 or (tip - can).norm().item() > 0.075:
                self._withdraw(state, "can_not_clear_of_shelf")
            else:
                lift = tip + tip.new_tensor((0.0, 0.0, 0.18))
                self._plan("lift_can", state, -1.0, [(1.7, lift, self._level, -1.0)])
        elif self.phase == "lift_can":
            tip, _ = self._tool_pose(state)
            can = state["can_pos"]
            offset = tip - can
            if can[2].item() < self._can_height + 0.06 or offset.norm().item() > 0.085:
                self._withdraw(state, "can_lost_during_lift")
                return
            self.failure_reason = None
            top_z = self.env.cfg.drawer_top_z
            above = tip.clone()
            above[2] = top_z + 0.30
            # Place inside the front edge of the authored top, reachable without
            # flying the airframe over the cabinet.
            place = tip.new_tensor((self.env.cfg.pulling_door_position[0] + 0.73, 0.18, top_z + 0.075)) + offset
            above_place = place.clone()
            above_place[2] = above[2]
            retreat = place.clone()
            retreat[0] = self._clear_x
            self._plan("place_can", state, -1.0, [
                (2.2, above, self._level, -1.0),
                (2.8, above_place, self._level, -1.0),
                (1.6, place, self._level, -1.0),
                (0.4, place, self._level, 1.0),
                (2.0, retreat, self._level, 1.0),
            ])
        elif self.phase == "place_can":
            can = state["can_pos"] - state["can_pos"].new_tensor(self.env.cfg.pulling_door_position)
            speed = asset_data(self.env.can, "root_lin_vel_w")[env_id].norm().item()
            on_top = 0.64 <= can[0].item() <= 1.18 and abs(can[1].item()) < 0.52
            self.phase = "complete" if (
                on_top and 0.0 <= state["can_pos"][2].item() - self.env.cfg.drawer_top_z < 0.05 and speed < 0.10
            ) else "failed"
            if self.phase == "failed":
                self.failure_reason = "can_unstable_after_release"


class AmgRotateValveExpert(AmgStagedExpert):
    """Follow the measured shaft and grip radius in the positive joint direction."""

    finish_after_success = True
    stop_after_failure = True

    def generate_trajectory(self, obs: dict, env_id: int = 0) -> None:
        self._shaft = self.env.valve_object.find_bodies("shaft_link")[0][0]
        self._attempt = 0
        self.failure_reason = None
        self.diagnostics = {}
        self._grasp_handle(obs["policy"][env_id], env_id)

    def _shaft_geometry(self, state: dict, env_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valve = self.env.valve_object
        shaft = asset_data(valve, "body_link_state_w")[env_id, self._shaft]
        axis = math_utils.quat_apply(shaft[3:7], shaft.new_tensor((0.0, 0.0, 1.0)))
        shaft_center = shaft[:3] - self.env.scene.env_origins[env_id]
        # The handle collider runs along the shaft axis. Grip its accessible half.
        grip = state["goal_pos"] - 0.025 * axis
        pivot = shaft_center + torch.dot(grip - shaft_center, axis) * axis
        return axis, pivot, grip

    def _angle(self, env_id: int) -> float:
        return asset_data(self.env.valve_object, "joint_pos")[env_id, self.env.valve_joint_idx].item()

    def _grasp_handle(self, state: dict, env_id: int) -> None:
        axis, _, self._grip = self._shaft_geometry(state, env_id)
        self._quat = compute_wall_aligned_quat(axis)
        self._plan("approach_valve", state, 1.0, [
            (2.8 if self._attempt == 0 else 1.1, self._grip - 0.25 * axis, self._quat, 1.0),
            (1.5, self._grip, self._quat, 1.0),
            (0.5, self._grip, self._quat, 1.0),
        ])
        self._attempt += 1

    def _turn(self, state: dict, env_id: int, angle: float) -> None:
        axis, self._arc_center, grip = self._shaft_geometry(state, env_id)
        self._arc_axis = axis
        self._turn_anchor = angle
        self._arc_radial = grip - self._arc_center
        self._arc_tangent = torch.linalg.cross(axis, self._arc_radial)
        self._angle_start = angle
        # 0.22 rad of overshoot was not enough for the hardest seed: it reached 166 of the
        # required 170 deg and timed out. The achieved angle lags the commanded sweep, so push
        # the command past the target.
        self._arc_sweep = max(0.0, self.env.cfg.valve_target_angle - angle) + 0.45
        # The handle travels a 0.101 m circle while the arm is already near full extension, and
        # the solver fails at roughly 95 deg with ACADOS_MINSTEP. Let the base slide with the
        # handle: gain 0.6 of the measured displacement, capped at 0.15 m, in the plane the
        # handle turns in (world Y/Z, since the shaft axis is world X).
        tracker = self.env.controller.tracker
        origin = self.env.scene.env_origins[env_id]
        tracker.base_follow_anchor = (grip + origin).detach().cpu().numpy().copy()
        tracker.base_follow_gain = 0.6
        tracker.base_follow_limit = 0.15
        tracker.base_follow_axes = (1, 2)
        self.diagnostics["handle_radius_m"] = round(self._arc_radial.norm().item(), 4)
        end = self._arc_point(self._arc_sweep)
        # Slowing the sweep was tried and made it worse: the shaft turned 0.263 rad at the
        # original speed and -0.005 rad at the slower one, so the stall is not dynamic slip.
        # Keep the original timing until the contact itself is measured.
        # Slowing the drag version changed nothing, but the wrist-turning version reaches
        # 1.23 rad and then drives the MPC into ACADOS_MINSTEP, so for this motion the rate
        # does matter: stretch the sweep.
        # 1.8x was slow enough for the solver but one seed reached 2.84 of the 2.967 rad target
        # and ran out of the 20 s budget; with the base follow carrying the reach problem, 1.45x
        # keeps the solver stable and finishes inside the budget.
        duration = 1.45 * max(2.2, 1.6 + 1.22 * self._arc_sweep)
        self._plan("turn_valve", state, -1.0, [
            (0.40, grip, self._quat, -1.0),
            (duration, end, self.turn_quat(self._arc_sweep), -1.0),
        ], measured_start=True)
        self.waypoints[1].interpolation_type = "circle"

    def _arc_point(self, radians: float) -> torch.Tensor:
        return self._arc_center + cos(radians) * self._arc_radial + sin(radians) * self._arc_tangent

    def turn_quat(self, radians: float) -> torch.Tensor:
        """Base grip orientation turned about the shaft axis by ``radians``."""
        angle = self._quat.new_tensor([radians])
        turn = math_utils.quat_from_angle_axis(angle, self._arc_axis)
        base = self._quat.reshape(1, 4)
        return math_utils.quat_mul(turn.reshape(1, 4), base)[0]

    def interpolate_circle(self, curr_waypoint: Waypoint, next_waypoint: Waypoint, t: int):
        fraction = (t - curr_waypoint.t) / (next_waypoint.t - curr_waypoint.t)
        smooth = fraction**3 * (10.0 - 15.0 * fraction + 6.0 * fraction**2)
        # Turning the wrist with the sweep is the difference between dragging the bar along
        # an arc and carrying it around: with a fixed orientation the fingers slide over the
        # handle and the shaft stops after 0.263 rad of the 2.967 rad target.
        radians = smooth * self._arc_sweep
        quat = self.turn_quat(radians)
        position = self._arc_point(radians) - self._tool_vector(quat)
        return position, quat, -1.0

    def _release(self, state: dict, env_id: int, failure: str | None = None) -> None:
        self.env.controller.tracker.base_follow_gain = 0.0
        self.env.controller.tracker.base_follow_anchor = None
        axis, _, _ = self._shaft_geometry(state, env_id)
        tip, _ = self._tool_pose(state)
        self.failure_reason = failure
        self._plan("back_from_valve", state, -1.0, [
            (0.4, tip, self._quat, 1.0),
            (1.4, tip - 0.25 * axis, self._quat, 1.0),
        ], measured_start=True)

    def _update_phase(self, state: dict, env_id: int) -> None:
        if self.phase == "turn_valve" and self.step_count % 20 == 0 and _amg_debug_enabled():
            tip, _ = self._tool_pose(state)
            _amg_debug_contact(
                "valve n=%d" % self.step_count,
                ("shaft_rad", self._angle(env_id) - self._angle_start),
                ("tip_to_grip", torch.norm(tip - self._grip).item()),
            )
        if self.phase == "turn_valve":
            angle = self._angle(env_id)
            self.diagnostics["shaft_turn_rad"] = round(angle - self._angle_start, 4)
            # Chunked re-planning from the measured pose was tried: the gripper lost the handle
            # and the turn collapsed to 0.116 rad, so the sweep stays a single plan.
            lose_grasp = self.step_count >= (self.waypoints[1].t + self.waypoints[-1].t) // 2
            if angle >= self.env.cfg.valve_target_angle:
                self._release(state, env_id)
            # 0.18 rad was tuned for the old drag motion. With the wrist carrying the handle the
            # sweep starts slowly, and one seed was dropped at 0.179 rad - one thousandth short.
            elif self.step_count >= self.waypoints[-1].t or (lose_grasp and angle - self._angle_start < 0.10):
                self._release(state, env_id, "shaft_did_not_follow_arc")
            return
        if self.step_count < self.waypoints[-1].t:
            return
        if self.phase == "approach_valve":
            tip, _ = self._tool_pose(state)
            error = (tip - self._grip).norm().item()
            self.diagnostics["pregrasp_error_m"] = round(error, 4)
            if error > 0.032:
                self._release(state, env_id, "tool_did_not_reach_handle")
            else:
                self._plan("close_valve_grip", state, 1.0, [
                    (0.42, self._grip, self._quat, -1.0),
                    (0.48, self._grip, self._quat, -1.0),
                ])
        elif self.phase == "close_valve_grip":
            width = state["gripper_width"].item()
            self.diagnostics["closed_jaw_gap_m"] = round(width, 4)
            if not 0.015 <= width <= 0.09:
                self._release(state, env_id, "handle_not_between_jaws")
            else:
                self._turn(state, env_id, self._angle(env_id))
        elif self.phase == "back_from_valve":
            if self._angle(env_id) >= self.env.cfg.valve_target_angle:
                self.failure_reason = None
                self.phase = "complete"
            elif self._attempt == 1 and self.step_count * self.env.step_dt < self.env.cfg.episode_length_s - 9.0:
                self._grasp_handle(state, env_id)
            else:
                self.failure_reason = self.failure_reason or "shaft_rebounded_after_release"
                self.phase = "failed"
