"""Connect OpenPI policy protocols to the AIR-VLA MPC and physical judge runtime."""

from collections import deque
import json
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from scipy.spatial.transform import Rotation

from .baselines import AIRVLA_EE_ACTIONS, AIRVLA_HYBRID_ACTIONS, DROID_ACTIONS
from .observations import AIR_VLA_ORIGINAL_CAMERAS


class AirVlaEndEffectorPolicy:
    """Send measured robot state and onboard images to an EE8 policy service."""

    action_dim = 8

    def __init__(self, client, prompt, output, *, cameras=("wrist", "front")):
        self.client = client
        self.prompt = prompt
        self.output = output
        self.cameras = cameras
        self.actions = deque()
        self.events = []
        self.started = monotonic()

    def __call__(self, observation):
        if not self.actions:
            cameras = observation["cameras"]
            missing = set(self.cameras) - cameras.keys()
            if missing:
                raise ValueError(f"Missing requested AIR-VLA cameras: {sorted(missing)}")
            start = monotonic()
            reply = self.client.infer(self._payload(observation["robot"], cameras))
            elapsed = monotonic() - start
            actions = np.asarray(reply["actions"], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != self.action_dim or not len(actions) or not np.isfinite(actions).all():
                raise ValueError(f"OpenPI requires a nonempty finite [horizon, {self.action_dim}] action chunk")
            self.actions.extend(self._prepare_chunk(actions, observation["robot"]))
            self.events.append({"kind": "vla", "stage": "inference", "backend": "openpi",
                                "duration_s": elapsed, "blocked_start_s": start - self.started,
                                "blocked_end_s": start + elapsed - self.started, "outcome": "ok"})
        return self._command(self.actions.popleft(), observation["robot"])

    def _payload(self, robot, cameras):
        return {
            "prompt": self.prompt,
            "state": np.asarray(
                np.r_[robot["tool_pos"], robot["tool_quat_wxyz"], robot["gripper_finger_m"] * 2],
                dtype=np.float32,
            ),
            "images": {name: np.moveaxis(np.asarray(cameras[name]["rgb"]), -1, 0)
                       for name in self.cameras},
        }

    def _prepare_chunk(self, actions, robot):
        return self._validate(actions)

    def _validate(self, actions):
        if np.any(np.linalg.norm(actions[:, 3:7], axis=1) < 1e-9) or np.any(np.abs(actions[:, 7]) > 1):
            raise ValueError("AIR-VLA EE8 requires valid WXYZ quaternions and jaw commands in [-1, 1]")
        return actions

    def _command(self, action, robot):
        return action

    def close(self):
        try:
            (self.output / "harness_events.json").write_text(
                json.dumps({"events": self.events}, allow_nan=False), encoding="utf-8",
            )
        finally:
            close = getattr(self.client, "close", None)
            if close is None:
                # Older OpenPI clients expose only their connected WebSocket.
                close = getattr(getattr(self.client, "_ws", None), "close", None)
            if callable(close):
                close()


class AirVlaDroidPolicy(AirVlaEndEffectorPolicy):
    """Translate a DROID joint-space policy into goals for the existing AIR-VLA MPC."""

    def __init__(self, client, prompt, output, kinematics):
        super().__init__(client, prompt, output)
        self.kinematics = kinematics

    def _payload(self, robot, cameras):
        from openpi_client import image_tools

        return {
            "prompt": self.prompt,
            "observation/exterior_image_1_left": image_tools.resize_with_pad(cameras["front"]["rgb"], 224, 224),
            "observation/wrist_image_left": image_tools.resize_with_pad(cameras["wrist"]["rgb"], 224, 224),
            "observation/joint_position": np.asarray(robot["arm_joint_pos"], dtype=np.float32),
            # DROID measures closure, while AIR-VLA observes finger opening in metres.
            "observation/gripper_position": np.array(
                [1. - np.clip(robot["gripper_finger_m"] / .04, 0., 1.)], dtype=np.float32
            ),
        }

    def _validate(self, actions):
        # Match OpenPI's DROID example's default receding action horizon.
        return np.clip(actions[:8], -1., 1.)

    def _command(self, action, robot):
        # DROID's RobotIKSolver scales normalized velocity by 0.2 rad per policy command.
        joints = np.clip(np.asarray(robot["arm_joint_pos"]) + 0.2 * action[:7],
                         self.kinematics.lower, self.kinematics.upper)
        point, rotation, _ = self.kinematics.forwardKinematics(
            robot["base_pos"], robot["base_quat_wxyz"], joints
        )
        return np.r_[point, rotation, -1. if action[7] > .5 else 1.]


class AirVlaHybridPolicy(AirVlaEndEffectorPolicy):
    """Project AIR-VLA world deltas and Panda joint targets to the shared EE8 interface."""

    action_dim = 12

    def __init__(self, client, prompt, output, kinematics):
        super().__init__(client, prompt, output, cameras=AIR_VLA_ORIGINAL_CAMERAS)
        self.kinematics = kinematics

    def _payload(self, robot, cameras):
        from openpi_client import image_tools

        state = np.asarray(np.r_[robot["arm_joint_pos"], robot["gripper_finger_m"]], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("AIR-VLA hybrid policy requires seven measured Panda joints and one finger position")
        return {
            "prompt": self.prompt,
            "state": state,
            "images": {name: image_tools.resize_with_pad(cameras[name]["rgb"], 224, 224)
                       for name in self.cameras},
        }

    def _prepare_chunk(self, actions, robot):
        if actions.shape != (50, 12):
            raise ValueError(f"Expected a [50, 12] AIR-VLA action chunk, got {actions.shape}")
        # Re-anchor at each inference, then integrate the five commands at 20 Hz.
        position = np.asarray(robot["base_pos"], dtype=float).copy()
        attitude = Rotation.from_quat(np.roll(robot["base_quat_wxyz"], -1))
        for command in actions[:5]:
            position += command[:3]
            attitude = Rotation.from_euler("z", command[3], degrees=True) * attitude
            joints = np.clip(command[4:11], self.kinematics.lower, self.kinematics.upper)
            tip, quaternion, _ = self.kinematics.forwardKinematics(
                position, np.roll(attitude.as_quat(), 1), joints)
            jaw = np.clip(command[11], 0., .04) / .02 - 1.
            yield np.r_[tip, quaternion, jaw]


def make_policy(scene, instruction):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    request = json.loads(Path(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text(encoding="utf-8"))
    if scene != request["scene"] or instruction.replace("_", " ") != request["prompt"]:
        raise ValueError("AIR-VLA task does not match the evaluation request")
    endpoint = urlsplit(request["config"]["policy_options"]["url"])
    client = WebsocketClientPolicy(host=endpoint.hostname, port=endpoint.port)
    config = request["config"]
    requested = config["policy_options"].get("action_semantics", AIRVLA_EE_ACTIONS)
    metadata = client.get_server_metadata()
    declared = metadata.get("action_semantics")
    if declared != requested and (declared is not None or requested == DROID_ACTIONS):
        raise ValueError(f"OpenPI action semantics {declared!r} do not match requested {requested!r}")
    output = Path(request["output_dir"])
    if requested == AIRVLA_HYBRID_ACTIONS and (
        metadata.get("action_dim") != 12 or metadata.get("state_dim") != 8
        or metadata.get("action_frame") != "world" or metadata.get("control_hz") != 20
        or metadata.get("gripper_representation") != "single_finger_position_m"
        or set((metadata.get("camera_aliases") or {}).values()) != set(AIR_VLA_ORIGINAL_CAMERAS)
    ):
        raise ValueError("Expected the AIR-VLA OpenPI metadata: four RGB views, joint state, "
                         "20 Hz world deltas and single-finger metres")
    if requested in (DROID_ACTIONS, AIRVLA_HYBRID_ACTIONS):
        from amg_airvla.robots.airvla.kinematics import PandaKinematics

        asset = Path(config["air_vla"]["root"]) / "amg_generated" / "airvla_quad_panda.usda"
        policy_class = AirVlaDroidPolicy if requested == DROID_ACTIONS else AirVlaHybridPolicy
        return policy_class(client, request["prompt"], output, PandaKinematics(asset))
    return AirVlaEndEffectorPolicy(client, request["prompt"], output,
                                  cameras=config["observations"]["cameras"])
