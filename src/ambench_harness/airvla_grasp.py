"""Run one physical grasp on AIR-VLA from a recorded, target-labelled reset."""

from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from ambench_learn.policies.vlm_tools.skills import orientation_error
from ambench_learn.policies.vlm_tools.vision import Landmark

from .airvla_policy import AirVlaPolicy, _quat, _rotation, _view
from .tools import ToolContext, ToolUnavailable, make_episode_registry
from .tools.contracts import Observation, Step, TargetObservation

CAMERA = "wrist"
SEGMENTATION = "instance_id_segmentation_fast"
POSITION_TOLERANCE_M = 0.01
ROTATION_TOLERANCE_RAD = 0.04
LIFT_M = 0.10
HOLD_S = 0.50
MIN_DEPTH_PIXELS = 30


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
    def __init__(self, request):
        self.request = request
        self.case = request["case"]
        self.method = request["method"]
        self.output = Path(request["output"])
        self.reference = Path(request["reference"])
        self.target = self.case["target"]
        self.diagnostics = {}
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

    @property
    def done(self):
        return self.outcome is not None

    def start_task(self, task, report):
        position = np.asarray(report["objects"][self.target])
        self.object_paths = sorted(report["objects"])
        # Use a common top-down inspection start around each nominal object.
        # The sampled offset does not move the camera with the object.
        return dict(task, spawn_tool_position_m=(position + [0., 0., .30]).tolist())

    def prepare(self, stage, cfg, task):
        from pxr import Gf, UsdGeom, UsdPhysics

        camera = getattr(cfg, CAMERA)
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
        from amg_airvla.robot_io import array

        data = camera.data
        ids = array(data.output[SEGMENTATION])[0].squeeze()
        info = data.info.get(SEGMENTATION) or {}
        labels = info.get("idToLabels")
        if labels is None:
            raise RuntimeError(f"Missing renderer instance path mapping: {list(info)}")
        mask, sources = instance_mask(ids, labels, self.target)
        depth = frame["depth_m"]
        mask &= np.isfinite(depth) & (depth > 0)
        self.diagnostics.update(target_pixels=int(mask.sum()), target_instance_ids=sources)
        Image.fromarray(frame["rgb"]).save(self.output / "initial_rgb.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(self.output / "target_mask.png")
        frame_file = self.output / "observation.npz"
        np.savez_compressed(frame_file, mask=mask, **frame)
        self.diagnostics["observation_sha256"] = hashlib.sha256(frame_file.read_bytes()).hexdigest()
        self.outcome = "reference_ready" if mask.sum() >= MIN_DEPTH_PIXELS else "insufficient_target_depth"

    def _plan(self, robot, measured):
        reference = json.loads((self.reference / "grasp.json").read_text())
        if not matches_reset(reference["initial_state"], self.initial):
            self.outcome = "reset_mismatch"
            return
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
        context = ToolContext(Observation(measured, robot["gripper_finger_m"] * 2),
                              {"target": landmark}, {CAMERA: view}, self.adapter.gripper, 1., False,
                              {"target": TargetObservation(view, mask)}, self.diagnostics)
        try:
            steps = registry.plan("grasp_pose", self.method, {"target": "target"}, context)
        except ToolUnavailable as error:
            self.outcome = "no_grasp"
            self.diagnostics["detail"] = str(error)
            return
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
        self.started_step = t
        self.deadline = t + self.step_duration + step.hold_seconds + 3.
        self.at_goal_since = None

    def _interpolate(self, step, t):
        fraction = min(1., (t - self.started_step) / self.step_duration)
        blend = fraction**3 * (10. - 15. * fraction + 6. * fraction**2)
        position = self.start_command[:3] + blend * (step.goal[:3] - self.start_command[:3])
        rotation = Rotation.from_rotvec(blend * self.rotation_delta) * self.start_rotation
        return np.r_[position, _quat(rotation), step.goal[-1]]

    def _score(self, t, target, measured, width):
        rise = float(target[2] - self.initial["poses"][self.target][2])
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
            self.outcome = "grasp_success"
            self.success = True

    def update(self, observation, cameras, pose, native_command, tool_position, tool_rotation):
        robot = observation["robot"]
        t = observation["time_s"]
        if self.initial is None:
            if t < .19:
                return native_command
            frame = observation["cameras"][CAMERA]
            self.initial = self._state(robot, frame, pose, tool_position, tool_rotation)
            if self.method == "capture":
                self._capture(cameras[CAMERA], frame)
                return native_command
            self.adapter = AirVlaPolicy(
                {"config": self.request["config"], "output_dir": str(self.output)}, "")
            self.command = np.r_[native_command[:3], self._shared_quat(native_command[3:7]), native_command[-1]]
            measured = np.r_[tool_position, self._shared_quat(tool_rotation), self.command[-1]]
            self._plan(robot, measured)
            if self.done:
                return native_command
            self._start_step(t)
            return native_command

        measured = np.r_[tool_position, self._shared_quat(tool_rotation), self.command[-1]]
        if self.lifting:
            self._score(t, pose(self.target)[0], measured, robot["gripper_finger_m"] * 2)
        if self.steps and not self.done:
            step = self.steps[0]
            self.command = self._interpolate(step, t)
            if self.command[-1] < 0:
                self.close_commanded = True
            reached = (t >= self.started_step + self.step_duration
                       and np.linalg.norm(measured[:3] - step.goal[:3]) <= step.tolerance
                       and orientation_error(measured[3:7], step.goal[3:7]) <= .20)
            if reached:
                if self.at_goal_since is None:
                    self.at_goal_since = t
                if t - self.at_goal_since + 1e-9 >= step.hold_seconds:
                    self.steps.popleft()
                    if not self.lifting:
                        self.completed += 1
                        if not self.steps:
                            lift = step.goal.copy()
                            lift[2] += .14
                            self.steps.append(Step(lift, .10, tolerance=.025, hold_seconds=1.))
                            self.lifting = True
                    elif not self.steps:
                        self.outcome = "lift_not_held"
                    if self.steps:
                        self._start_step(t)
            else:
                self.at_goal_since = None
            if not self.done and t > self.deadline:
                self.outcome = "lift_not_reached" if self.lifting else (
                    "close_pose_not_reached" if self.close_commanded else "approach_not_reached")
        action = self.command.copy()
        action[3:7] = _quat(_rotation(action[3:7]) * self.adapter.policy_to_native)
        return action

    def _shared_quat(self, native_quat):
        return _quat(_rotation(native_quat) * self.adapter.policy_to_native.inv())

    def report(self, reason):
        return {
            "case_id": self.case["id"], "target": self.target, "method": self.method,
            "outcome": self.outcome or reason, "success": self.success,
            "initial_state": self.initial, "diagnostics": self.diagnostics,
            "completed_grasp_waypoints": self.completed, "planned_grasp_waypoints": self.planned,
            "close_commanded": self.close_commanded, "lift_commanded": self.lifting,
            "max_lift_m": self.max_lift, "continuous_hold_s": self.max_hold,
        }
