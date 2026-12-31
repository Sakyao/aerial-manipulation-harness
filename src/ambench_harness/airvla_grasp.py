"""Run one physical grasp on AIR-VLA from a recorded, target-labelled reset."""

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from ambench_learn.policies.vlm_tools.skills import motion_action, orientation_error
from ambench_learn.policies.vlm_tools.vision import Landmark

from .adapters.airvla_policy import AirVlaPolicy, _quat, _rotation, _view
from .adapters.airvla_ee_policy import policy_from_request
from .adapters.ambench_ee_policy import METHODS as LEMON_VLA_METHODS
from .tools import ToolContext, ToolUnavailable, make_episode_registry
from .tools.backends.grasp import quintic_blend
from .tools.contracts import GraspStep, Observation, Step, TargetObservation
from .tools.gripper import CalibratedGripper

CAMERA = "wrist"
SEGMENTATION = "instance_id_segmentation_fast"
POSITION_TOLERANCE_M = 0.01
ROTATION_TOLERANCE_RAD = 0.04
LIFT_M = 0.10
HOLD_S = 0.50
MIN_DEPTH_PIXELS = 30
ZERO_SHOT = "pi05_zero_shot_airvla"
FINETUNED = "pi05_airvla_meat"
DEFAULT_MEAT_CHECKPOINT_ID = "pi05_airvla_meat/29999"
VLA_METHODS = (ZERO_SHOT, FINETUNED)
ALL_VLA_METHODS = (*VLA_METHODS, *LEMON_VLA_METHODS)
POLICY_PERIOD_S = .05
MEAT_TRAINING_PROMPT = "place the meat can on the plate"
LEMON_VLA_PROMPT = "Pick the yellow lemon and keep holding it."


def instance_mask(ids, labels, target):
    """Replicator assigns IDs to render prims, including children of the object root."""
    sources = {int(key): label for key, label in labels.items()
               if isinstance(label, str) and (label == target or label.startswith(target + "/"))}
    return np.isin(ids, list(sources)), sources


def matches_reset(reference, current):
    if reference["poses"].keys() != current["poses"].keys():
        return False
    for key, pose in reference["poses"].items():
        other = current["poses"][key]
        if np.linalg.norm(np.subtract(pose[:3], other[:3])) > POSITION_TOLERANCE_M:
            return False
        if orientation_error(np.asarray(pose[3:]), np.asarray(other[3:])) > ROTATION_TOLERANCE_RAD:
            return False
    return (np.max(np.abs(np.subtract(reference["joints"], current["joints"]))) <= ROTATION_TOLERANCE_RAD
            and abs(reference["gripper_m"] - current["gripper_m"]) <= 0.003)


class GraspTrial:
    control_dt = .02

    def __init__(self, request):
        self.request = request
        self.case = request["case"]
        self.method = request["method"]
        self.output = Path(request["output"])
        self.reference = Path(request["reference"])
        self.target = self.case["target"]
        self.diagnostics = {}
        self.finger_positions = None
        from .tools.execution import ClosureGate
        self.gate = ClosureGate()
        self.execution = request.get("config", {}).get("grasp_execution", {})
        from .tools.contact_guard import ContactGuard
        self.guard = ContactGuard.for_execution(self.method, self.execution)
        self.force_samples = None
        self.initial = None
        self.outcome = None
        self.success = False
        self.steps = deque()
        self.planned = self.completed = 0
        self.close_commanded = False
        self.lifting = False
        self.max_lift = 0.
        self.hold_started = None
        self.max_hold = 0.
        self.command = None
        self.vla = None
        self.scene_spawn = self.case.get("scene_spawn")
        self.restore_after_settling = bool(self.scene_spawn and self.scene_spawn.get("restore_after_settling", False))
        self.next_policy_time = 0. if self.scene_spawn is not None else .19
        self.approach = self.case.get("approach_profile")
        self.approach_budget_s = 25. if self.approach is not None else 0.
        self.approach_goals = None
        self.approach_settled_since = None
        self.approach_ready = False
        self.handoff_s = None

    @property
    def done(self):
        return self.outcome is not None

    @property
    def uses_training_views(self):
        return self.method in VLA_METHODS

    def start_task(self, task, report):
        position = np.asarray(report["objects"][self.target])
        self.object_paths = sorted(report["objects"])
        spawn = self.scene_spawn if self.scene_spawn is not None else self.approach
        if spawn is not None:
            self.nominal_target = position
            return dict(task, spawn_base_position_m=spawn["spawn_base_xyz_m"],
                        arm_init_deg=spawn["spawn_arm_deg"], base_yaw_deg=0.)
        # Use a common top-down inspection start around each nominal object.
        # The sampled offset does not move the camera with the object.
        tool_offset = self.case.get("tool_offset_m", [0., 0., .30])
        return dict(task, spawn_tool_position_m=(position + tool_offset).tolist())

    def prepare(self, stage, cfg, task):
        from pxr import Gf, UsdGeom, UsdPhysics

        camera = getattr(cfg, CAMERA)
        if self.scene_spawn is None:
            camera.data_types = [*camera.data_types, SEGMENTATION]
            camera.colorize_instance_id_segmentation = False
        prim = stage.GetPrimAtPath(self.target)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"Grasp trial target must be a free rigid body: {self.target}")
        if not any(self.case["offset"]):
            return
        x, y, yaw = self.case["offset"]
        xform = UsdGeom.Xformable(prim)
        world = xform.ComputeLocalToWorldTransform(0)
        center = world.ExtractTranslation()
        turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
        transform = world * Gf.Matrix4d().SetTranslate(-center) * turn
        transform *= Gf.Matrix4d().SetTranslate(center + Gf.Vec3d(x, y, 0))
        reset = xform.GetResetXformStack()
        if not reset:
            transform *= xform.ComputeParentToWorldTransform(0).GetInverse()
        xform.MakeMatrixXform().Set(transform)
        xform.SetResetXformStack(reset)

    def _state(self, robot, frame, pose, tool_position, tool_rotation):
        poses = {path: np.concatenate(pose(path)).tolist() for path in self.object_paths}
        poses.update(base=np.r_[robot["base_pos"], robot["base_quat_wxyz"]].tolist(),
                     tool=np.r_[tool_position, tool_rotation].tolist(),
                     camera=np.r_[frame["position_m"], frame["optical_quat_wxyz"]].tolist())
        return {"poses": poses, "joints": np.asarray(robot["arm_joint_pos"]).tolist(),
                "gripper_m": float(robot["gripper_finger_m"]) * 2}

    def _capture(self, camera, frame):
        from PIL import Image
        from .lab3_observation import to_numpy

        data = camera.data
        ids = to_numpy(data.output[SEGMENTATION])[0].squeeze()
        metadata = data.info[0] if isinstance(data.info, list) else data.info
        info = metadata.get(SEGMENTATION) or {}
        labels = info.get("idToLabels")
        if labels is None:
            raise RuntimeError(f"Missing renderer instance path mapping: {list(info)}")
        mask, sources = instance_mask(ids, labels, self.target)
        depth = frame["depth_m"]
        mask &= np.isfinite(depth) & (depth > 0)
        self.diagnostics.update(target_pixels=int(mask.sum()), target_instance_ids=sources)
        # Only for visibility audits. The planner still receives one object mask.
        self.diagnostics["target_part_pixels"] = {
            path: int(np.count_nonzero(mask & (ids == key))) for key, path in sources.items()
        }
        Image.fromarray(frame["rgb"]).save(self.output / "initial_rgb.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(self.output / "target_mask.png")
        frame_file = self.output / "observation.npz"
        np.savez_compressed(frame_file, mask=mask, **frame)
        self.diagnostics["observation_sha256"] = hashlib.sha256(frame_file.read_bytes()).hexdigest()
        self.outcome = "reference_ready" if mask.sum() >= MIN_DEPTH_PIXELS else "insufficient_target_depth"

    def _plan(self, robot, measured, reference, *, backend=None):
        frame_file = self.reference / "observation.npz"
        checksum = hashlib.sha256(frame_file.read_bytes()).hexdigest()
        if checksum != reference["diagnostics"]["observation_sha256"]:
            raise ValueError("Reference observation checksum mismatch")
        self.diagnostics["observation_sha256"] = checksum
        with np.load(frame_file, allow_pickle=False) as saved:
            frame = {name: saved[name] for name in saved.files}
        mask = frame["mask"]
        view = _view(frame, depth=frame["depth_m"])
        row, col = np.nonzero(mask)
        box = (int(col.min()), int(row.min()), int(col.max()) + 1, int(row.max()) + 1)
        axes = view.optical_to_local
        # The pose backends use this landmark only for the camera and bounding box.
        landmark = Landmark(view.origin, -axes[:, 2], axes[:, 0], np.empty((0, 3)),
                            axes[:, 0], axes[:, 1], CAMERA, box)
        config = self.request["config"]
        registry = make_episode_registry(config, self.output, self.case["seed"])
        captured = reference["initial_state"]
        # AIR references store native wrist orientation while the shared planner uses +X/+Y.
        native = captured["poses"]["tool"][3:7]
        snapshot = Observation(np.r_[captured["poses"]["tool"][:3],
            self._shared_quat(native) if hasattr(self.adapter, "policy_to_native") else native, 1.],
            captured["gripper_m"])
        instruction = ""
        if self.method == "graspmolmo":
            from .airvla import catalogue
            instruction = self.case.get("instruction") or (LEMON_VLA_PROMPT if config["benchmark"] == "ambench" else
                           catalogue(config["air_vla"]["task_file"])[self.case["task"]][2])
        context = ToolContext(Observation(measured, robot["gripper_finger_m"] * 2),
                              {"target": landmark}, {CAMERA: view}, self.adapter.gripper, 1., False,
                              {"target": TargetObservation(view, mask, captured_robot=snapshot)}, self.diagnostics,
                              instruction=instruction,
                              robot_state=((captured["poses"]["base"], captured["joints"])
                                           if self.method in ("gpd", "gpd_amg") else None))
        try:
            steps = registry.plan("grasp_pose", backend or self.method, {"target": "target"}, context)
        except ToolUnavailable as error:
            self.outcome = "no_grasp"
            self.diagnostics["detail"] = str(error)
            return
        if self.method == "gpd_amg":
            from .tools.backends.gpd.reference import GraspPosture
            self.posture = GraspPosture(context.robot_state, self.diagnostics)
        self.steps.extend(steps)
        self.planned = len(steps)
        self.diagnostics["planned_grasp_waypoints"] = [step.goal.tolist() for step in steps]

    def _start_step(self, t):
        step = self.steps[0]
        self.start_command = self.command.copy()
        self.start_rotation = _rotation(self.command[3:7])
        self.rotation_delta = (_rotation(step.goal[3:7]) * self.start_rotation.inv()).as_rotvec()
        distance = np.linalg.norm(step.goal[:3] - self.command[:3])
        speed = min(step.speed, .15)
        # A quintic reference has a peak speed of 1.875 times its average speed.
        # Use AIR-VLA's control tick and one approach envelope for every backend.
        self.step_duration = max(.30, 1.875 * distance / speed,
                                 1.875 * np.linalg.norm(self.rotation_delta) / .60)
        if getattr(self, "posture", None) is not None:
            self.posture.begin(self.start_command, step.goal, self.step_duration)
        self.started_step = t
        self.deadline = t + self.step_duration + step.hold_seconds + 3.
        self.at_goal_since = None

    def _interpolate(self, step, t):
        if getattr(self, "posture", None) is not None:
            self.posture.t = t - self.started_step
        if self.step_duration == 0.:
            return step.goal.copy()
        fraction = min(1., (t - self.started_step) / self.step_duration)
        blend = quintic_blend(fraction)
        position = self.start_command[:3] + blend * (step.goal[:3] - self.start_command[:3])
        rotation = Rotation.from_rotvec(blend * self.rotation_delta) * self.start_rotation
        return np.r_[position, _quat(rotation), step.goal[-1]]

    def _extraction_goal(self, goal):
        lift = goal.copy()
        lift[2] += .14
        return lift

    def _score_pose(self, t, pose, measured, width):
        self._score(t, pose[0], measured, width)

    def _score(self, t, target, measured, width):
        rise = float(target[2] - self.initial["poses"][self.target][2])
        self._observe_hold(t, target, measured, width, rise)

    def _observe_hold(self, t, target, measured, width, rise):
        self.max_lift = max(self.max_lift, rise)
        relative = _rotation(measured[3:7]).inv().apply(target - measured[:3])
        held = (rise >= LIFT_M and self.adapter.gripper.closed_width + .002 < width
                < self.adapter.gripper.open_width - .002
                and np.linalg.norm(relative - self.adapter.gripper.tip_offset) < .10)
        if not held:
            self.hold_started = None
            return
        if self.hold_started is None or np.linalg.norm(relative - self.held_offset) > .02:
            self.hold_started, self.held_offset = t, relative
        self.max_hold = max(self.max_hold, t - self.hold_started)
        if self.max_hold + 1e-9 >= HOLD_S:
            self._on_hold(t)

    def _on_hold(self, t):
        self.outcome = "grasp_success"
        self.success = True

    def _finish_lift(self, t):
        self.outcome = "lift_not_held"

    def _approach_action(self, t, pose, robot, tool_position, tool_rotation, command):
        if self.approach_goals is None:
            waypoints = self.approach["waypoints"]
            # Recorded actions are the same for every reset. Moving an object
            # must not silently recenter the wrist via a simulator pose query.
            if self.execution.get("historical"):
                translation = pose(self.target)[0] - self.nominal_target
                self.approach_goals = deque(
                    np.r_[point[:3] + translation * (i / len(waypoints)), point[3:], 1.]
                    for i, point in enumerate(np.asarray(waypoints), start=1)
                )
                self.diagnostics["approach_alignment"] = "historical_simulator_translation"
            else:
                self.approach_goals = deque(np.r_[point, 1.] for point in np.asarray(waypoints))
                self.diagnostics["approach_alignment"] = "recorded_waypoints"
            self.diagnostics["approach_source"] = self.approach["source"]
            self.diagnostics["handoff_goal"] = self.approach_goals[-1].tolist()

        goal = self.approach_goals[0]
        next_action = motion_action(command, goal, .15 * self.control_dt, .60 * self.control_dt)
        if len(self.approach_goals) > 1:
            if (np.linalg.norm(next_action[:3] - goal[:3]) < .001
                    and orientation_error(next_action[3:7], goal[3:7]) < .01):
                self.approach_goals.popleft()
        else:
            error_m = float(np.linalg.norm(tool_position - goal[:3]))
            error_rad = float(orientation_error(tool_rotation, goal[3:7]))
            self.diagnostics["handoff_position_error_m"] = error_m
            self.diagnostics["handoff_orientation_error_rad"] = error_rad
            if error_m <= .025 and error_rad <= .15 and robot["gripper_finger_m"] >= .0375:
                if self.approach_settled_since is None:
                    self.approach_settled_since = t
                self.approach_ready = t - self.approach_settled_since + 1e-9 >= .20
            else:
                self.approach_settled_since = None
        if t >= self.approach_budget_s and not self.approach_ready:
            self.outcome = "pre_handoff_timeout"
        return next_action

    def needs_observation(self, t):
        if self.initial is None:
            return self.approach_ready if self.approach is not None else t >= self.next_policy_time
        return self.vla is not None and t + 1e-9 >= self.next_policy_time

    def _vla_command(self, observation, native_command, target, measured):
        t = observation["time_s"]
        if self.close_commanded:
            self._score(t, target, measured, observation["robot"]["gripper_finger_m"] * 2)
        if self.done or not self.needs_observation(t):
            return native_command
        if "first_policy_s" not in self.diagnostics:
            self.diagnostics["first_policy_s"] = t
            self.next_policy_time = t
        self.next_policy_time += POLICY_PERIOD_S
        command = self.vla(observation)
        finger_m = .02 * (command[-1] + 1.)
        closed = finger_m < .030
        reopened = finger_m >= .038
        if "first_policy_position_jump_m" not in self.diagnostics:
            self.diagnostics["first_policy_position_jump_m"] = float(np.linalg.norm(command[:3] - measured[:3]))
        if closed and not self.close_commanded:
            self.close_commanded = True
            self.diagnostics["first_close_s"] = t
            self.close_tool_z = float(measured[2])
        if self.close_commanded:
            if reopened:
                self.outcome = "first_grasp_reopened"
                return native_command
            self.lifting |= bool(command[2] > self.close_tool_z + .02)
        return command

    def close(self):
        if self.vla is not None:
            self.vla.close()

    def update(self, observation, cameras, pose, native_command, tool_position, tool_rotation):
        robot = observation["robot"]
        t = observation["time_s"]
        if self.initial is None:
            if self.approach is not None and not self.approach_ready:
                return self._approach_action(t, pose, robot, tool_position, tool_rotation, native_command)
            if t < self.next_policy_time:
                return native_command
            if self.approach is not None or self.scene_spawn is not None:
                self.handoff_s = t
                self.diagnostics["handoff_s"] = t
            frame = observation["cameras"][CAMERA]
            self.initial = self._state(robot, frame, pose, tool_position, tool_rotation)
            if self.restore_after_settling:
                arm_deg = np.rad2deg(self.initial["joints"])
                base_pose = np.asarray(self.initial["poses"]["base"])
                arm_error = float(np.max(np.abs(arm_deg - self.scene_spawn["spawn_arm_deg"])))
                base_error = float(np.linalg.norm(base_pose[:3] - self.scene_spawn["spawn_base_xyz_m"]))
                base_angle = float(np.rad2deg(_rotation(base_pose[3:]).magnitude()))
                gripper_error = abs(float(robot["gripper_finger_m"]) - .04)
                self.diagnostics.update(start_arm_error_deg=arm_error, start_base_error_m=base_error,
                                        start_base_angle_deg=base_angle, start_finger_error_m=gripper_error)
                if arm_error > .1 or base_error > .001 or base_angle > .1 or gripper_error > .001:
                    self.outcome = "scene_start_mismatch"
                    return native_command
            if self.method == "capture":
                if self.scene_spawn is None:
                    self._capture(cameras[CAMERA], frame)
                else:
                    self.outcome = "reference_ready"
                return native_command
            if not hasattr(self, "adapter"):
                self.adapter = AirVlaPolicy(
                    {"config": self.request["config"], "output_dir": str(self.output)}, "")
            self.command = np.r_[native_command[:3], self._shared_quat(native_command[3:7]), native_command[-1]]
            measured = np.r_[tool_position, self._shared_quat(tool_rotation), self.command[-1]]
            reference = json.loads((self.reference / "grasp.json").read_text())
            if not matches_reset(reference["initial_state"], self.initial):
                self.outcome = "reset_mismatch"
                return native_command
            if self.method in VLA_METHODS:
                trained = self.method == FINETUNED
                config = {**self.request["config"], "policy_options": {
                    "url": self.request["policy_url"],
                }}
                prompt = MEAT_TRAINING_PROMPT
                self.vla = policy_from_request({"config": config, "prompt": prompt,
                                                "output_dir": str(self.output)})
                metadata = self.vla.client.get_server_metadata()
                checkpoint = (self.request.get("finetuned_checkpoint_id", DEFAULT_MEAT_CHECKPOINT_ID)
                              if trained else "pi05_base")
                if (metadata.get("checkpoint_id") != checkpoint
                        or metadata.get("fine_tuned_on_air_vla") is not trained):
                    raise ValueError(f"Paired grasp evaluation requires checkpoint {checkpoint}")
                self.diagnostics["checkpoint_id"] = checkpoint
                self.diagnostics["fine_tuned_on_air_vla"] = trained
                self.diagnostics["policy_prompt"] = prompt
                self.diagnostics["norm_stats_sha256"] = metadata.get("norm_stats_sha256")
                return self._vla_command(observation, native_command, pose(self.target)[0], measured)
            self._plan(robot, measured, reference)
            if self.done:
                return native_command
            self._start_step(t)
            return native_command

        measured = np.r_[tool_position, self._shared_quat(tool_rotation), self.command[-1]]
        if self.handoff_s is not None and t - self.handoff_s >= self.request["duration"]:
            self.outcome = ("lift_not_held" if self.close_commanded else "no_close_before_timeout") if self.vla else "time_limit"
            return native_command
        if self.vla is not None:
            return self._vla_command(observation, native_command, pose(self.target)[0], measured)
        if self.lifting:
            self._score_pose(t, pose(self.target), measured, robot["gripper_finger_m"] * 2)
        if self.steps and not self.done:
            step = self.steps[0]
            dock_ready = self._check_dock(step, t, measured)
            if self.done:
                return native_command
            if not dock_ready and getattr(step, "phase", None) == "close":
                return self._native_command()
            step = self.steps[0]  # may have been latched at measured contact
            self.command = self._interpolate(step, t)
            joint_sum = robot["gripper_finger_m"] * 2
            if getattr(step, "phase", None) == "close" and not self.close_commanded:
                self.diagnostics["first_close_s"] = float(t)
                self._record_closure(measured)
            self._observe_gripper_step(step, joint_sum)
            reached = (dock_ready and t >= self.started_step + self.step_duration
                       and np.linalg.norm(measured[:3] - step.goal[:3]) <= step.tolerance
                       and orientation_error(measured[3:7], step.goal[3:7]) <= .20)
            if isinstance(step, GraspStep):
                reached = reached and step.aperture_reached(joint_sum)
            reached, hold = self._arrival(step, t, reached)
            if reached:
                if self.at_goal_since is None:
                    self.at_goal_since = t
                if t - self.at_goal_since + 1e-9 >= hold:
                    self.steps.popleft()
                    if not self.lifting:
                        self.completed += 1
                        if not self.steps:
                            lift = self._extraction_goal(step.goal)
                            self.steps.append(Step(lift, .10, tolerance=.025, hold_seconds=1.))
                            self.lifting = True
                    elif not self.steps:
                        self._finish_lift(t)
                    if self.steps:
                        self._start_step(t)
            else:
                self.at_goal_since = None
            if not self.done and t > self.deadline:
                if self.diagnostics.get("closure_block"):
                    self.outcome = "closure_blocked_" + self.diagnostics["closure_block"]
                    return native_command
                self.outcome = "lift_not_reached" if self.lifting else (
                    "close_pose_not_reached" if self.close_commanded else "approach_not_reached")
        return self._native_command()

    def _native_command(self):
        action = self.command.copy()
        action[3:7] = _quat(_rotation(action[3:7]) * self.adapter.policy_to_native)
        return action

    def _arrival(self, step, t, reached):
        if (self.guard and self.guard.planar and getattr(step, "phase", None) == "dock"
                and (reached or self.guard.frozen is not None)):
            self.guard.finish_dock(t, self.diagnostics)
            return True, 0.
        return reached, step.hold_seconds

    def _check_dock(self, step, t, measured):
        if getattr(step, "phase", None) not in ("dock", "close"):
            return True
        if self.guard:
            previous = self.guard.frozen
            failure = self.guard.update(self.force_samples, measured, self.steps, t,
                                        self.diagnostics, self.close_commanded)
            if failure:
                self.outcome = failure
                return False
            if previous is None and self.guard.frozen is not None:
                self.command[:7] = self.guard.frozen
                self._start_step(t)
                if self.guard.planar and step.phase == "dock":
                    # Stop interpolation immediately, keeping the preshaped jaw.
                    self.step_duration = 0.
        if self.close_commanded or (not self.guard and self.execution.get("closure_check") != "measured_contact_region"):
            return True
        reason = self.gate.check(t, self.adapter.gripper, measured, self.finger_positions,
                                 self.diagnostics["selected_grasp"], self.diagnostics, guard=self.guard)
        if not reason and step.phase == "close" and self.guard and self.guard.planar:
            if t + 1e-9 < self.guard.close_after:
                return False
            if self.method == "ggcnn":
                self._start_step(t)  # Waiting time does not count towards grip hold.
        if reason and step.phase == "close":
            self.outcome = "closure_blocked_" + reason
        return not reason

    def _record_closure(self, measured):
        from .tools.execution import measured_geometry
        hand = self.adapter.gripper
        if getattr(hand, "band", None) and self.finger_positions is not None:
            self.diagnostics["at_close"] = measured_geometry(
                hand, measured, self.finger_positions, self.diagnostics["selected_grasp"])

    def _observe_gripper_step(self, step, joint_sum):
        if not isinstance(step, GraspStep):
            return
        gripper = self.adapter.gripper
        aperture = (gripper.aperture_from_measurement(joint_sum)
                    if isinstance(gripper, CalibratedGripper) else float(joint_sum))
        if step.phase != "close":
            self.diagnostics.update(last_approach_aperture_m=aperture,
                                    last_approach_joint_sum_m=float(joint_sum),
                                    commanded_pregrasp_action=float(step.goal[-1]))
        elif not self.close_commanded:
            self.diagnostics.update(measured_pregrasp_joint_sum_m=float(joint_sum),
                                    measured_pregrasp_aperture_m=aperture,
                                    commanded_close_action=float(step.goal[-1]))
            self.close_commanded = True

    def _shared_quat(self, native_quat):
        return _quat(_rotation(native_quat) * self.adapter.policy_to_native.inv())

    def report(self, reason):
        if self.vla is not None:
            latencies = [event["duration_s"] for event in self.vla.events]
            self.diagnostics["policy_calls"] = len(latencies)
            self.diagnostics["policy_call_median_s"] = float(np.median(latencies)) if latencies else None
            if self.outcome is None and reason == "time_limit":
                reason = "lift_not_held" if self.close_commanded else "no_close_before_timeout"
        return {
            "case_id": self.case["id"], "target": self.target, "method": self.method,
            "outcome": self.outcome or reason, "success": self.success,
            "initial_state": self.initial, "diagnostics": self.diagnostics,
            "completed_grasp_waypoints": self.completed, "planned_grasp_waypoints": self.planned,
            "close_commanded": self.close_commanded, "lift_commanded": self.lifting,
            "max_lift_m": self.max_lift, "continuous_hold_s": self.max_hold,
        }
