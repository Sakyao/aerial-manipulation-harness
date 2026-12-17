"""Adapt AIR-VLA camera and tool observations to the shared Harness policy."""

import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
from ambench_learn.policies.vlm_tools.vision import View

from ..perception_trace import PerceptionTrace
from ..policy import HarnessPolicy
from ..tools import make_episode_registry
from ..tools.contracts import GripperGeometry, Observation
from ..tools.gripper import panda_gripper
from ..tools.backends import GRASP_POSE_BACKENDS
from ..vlm import VlmClient


def _rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1))


def _quat(rotation):
    return np.roll(rotation.as_quat(), 1)


def _view(frame, *, depth):
    return View(np.asarray(frame["rgb"]), depth, np.asarray(frame["intrinsics"]),
                np.asarray(frame["position_m"]), _rotation(frame["optical_quat_wxyz"]).as_matrix())


class AirVlaPolicy:
    def __init__(self, request, instruction):
        self.request = request
        self.instruction = instruction
        self.config = request["config"]
        self.output = Path(request["output_dir"])
        self.policy = None
        self.metric_depth = None
        self.jaw = 1.0
        self.started = monotonic()

        if self.config["platform"] == "quad_panda":
            # The Panda tool frame closes along Z. The shared gripper frame closes along Y.
            self.policy_to_native = Rotation.from_euler("x", -90., degrees=True)
            self.gripper = GripperGeometry(np.array([0.047, 0., 0.]), 0., 0.08)
            if self.config.get("methods", {}).get("grasp_pose") in GRASP_POSE_BACKENDS:
                self.gripper = panda_gripper(self.config["air_vla"]["root"], self.gripper)
        else:
            from amg.core.model.gripper import GripperConfig

            self.policy_to_native = Rotation.identity()
            self.gripper = GripperGeometry(np.zeros(3), 2 * GripperConfig.closeValue, 2 * GripperConfig.openValue)

    def _initialize(self, pose):
        config = self.config
        if config["observations"]["depth_source"] == "estimated":
            from ..tools.backends.metric_depth import MetricDepth

            self.metric_depth = MetricDepth(config["depth_model"], config["device"])
        model = config["vlm"]
        key_env = model.get("api_key_env")
        client = VlmClient(model["url"], backend=model["backend"], model=model.get("model"),
                           timeout_s=model["timeout_s"], api_key=os.getenv(key_env) if key_env else None)
        registry = make_episode_registry(config, self.output, self.request["seed"])
        trace = PerceptionTrace(self.output / "perception") if config["perception_trace"] else None
        self.policy = HarnessPolicy(client, registry, config["methods"], self.instruction, self.gripper,
                                    pose, 0.1, self.started, perception_trace=trace, retreat_after_release=True)

    def __call__(self, observation):
        robot = observation["robot"]
        orientation = _rotation(robot["tool_quat_wxyz"]) * self.policy_to_native.inv()
        width = float(robot["gripper_finger_m"]) * 2
        if self.policy is None:
            span = self.gripper.open_width - self.gripper.closed_width
            self.jaw = float(np.clip(2 * (width - self.gripper.closed_width) / span - 1, -1., 1.))
        pose = np.r_[robot["tool_pos"], _quat(orientation), self.jaw]
        if self.policy is None:
            self._initialize(pose)
        self.policy.finger_positions = getattr(self, "finger_positions", None)
        self.policy.force_samples = getattr(self, "force_samples", None)
        if self.config.get("methods", {}).get("grasp_pose") in ("gpd", "gpd_amg"):
            self.policy.robot_state = (np.r_[robot["base_pos"], robot["base_quat_wxyz"]],
                                       np.asarray(robot["arm_joint_pos"]).copy())
        action = self.policy.action(Observation(pose, width), lambda: self._views(observation)).copy()
        self.jaw = float(action[-1])
        action[3:7] = _quat(_rotation(action[3:7]) * self.policy_to_native)
        return action

    def _views(self, observation):
        views = {}
        for camera in self.config["observations"]["cameras"]:
            frame = observation["cameras"].get(camera)
            if frame is None:
                continue
            depth = (self.metric_depth(np.asarray(frame["rgb"]), (camera, self.policy.tick))
                     if self.metric_depth is not None else np.asarray(frame["depth_m"]))
            views[camera] = _view(frame, depth=depth)
        return views

    def close(self):
        policy = self.policy
        if policy is None:
            return
        active = policy.motion is not None
        policy.close("episode_ended")
        (self.output / "harness_events.json").write_text(json.dumps({
            "skill": policy.skill, "failure": policy.failure, "events": policy.events,
            "ended_during_motion": active,
        }, allow_nan=False), encoding="utf-8")


def make_policy(scene, instruction):
    request = json.loads(Path(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text(encoding="utf-8"))
    if scene != request["scene"] or instruction.replace("_", " ") != request["prompt"]:
        raise ValueError("AIR-VLA task does not match the evaluation request")
    return AirVlaPolicy(request, request["prompt"])
