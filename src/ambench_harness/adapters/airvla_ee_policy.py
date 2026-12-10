"""Connect OpenPI policy protocols to the AIR-VLA MPC and physical judge runtime."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from scipy.spatial.transform import Rotation

from ..baselines import AIRVLA_HYBRID_ACTIONS
from .openpi_policy import OpenPiPolicy
from ..observations import AIR_VLA_ORIGINAL_CAMERAS


class AirVlaHybridPolicy(OpenPiPolicy):
    """Project AIR-VLA world deltas and Panda joint targets to the shared EE8 interface."""

    action_dim = 12

    def __init__(self, client, prompt, output, kinematics):
        super().__init__(client, prompt, output)
        self.cameras = AIR_VLA_ORIGINAL_CAMERAS
        self.kinematics = kinematics

    def _payload(self, robot, cameras):
        from openpi_client import image_tools

        missing = set(self.cameras) - cameras.keys()
        if missing:
            raise ValueError(f"Missing requested AIR-VLA cameras: {sorted(missing)}")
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
    request = json.loads(Path(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text(encoding="utf-8"))
    if scene != request["scene"] or instruction.replace("_", " ") != request["prompt"]:
        raise ValueError("AIR-VLA task does not match the evaluation request")
    return policy_from_request(request)


def policy_from_request(request):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    endpoint = urlsplit(request["config"]["policy_options"]["url"])
    client = WebsocketClientPolicy(host=endpoint.hostname, port=endpoint.port)
    config = request["config"]
    metadata = client.get_server_metadata()
    output = Path(request["output_dir"])
    if (
        metadata.get("action_semantics", AIRVLA_HYBRID_ACTIONS) != AIRVLA_HYBRID_ACTIONS
        or metadata.get("action_dim") != 12 or metadata.get("state_dim") != 8
        or metadata.get("action_frame") != "world" or metadata.get("control_hz") != 20
        or metadata.get("gripper_representation") != "single_finger_position_m"
        or set((metadata.get("camera_aliases") or {}).values()) != set(AIR_VLA_ORIGINAL_CAMERAS)
    ):
        raise ValueError("Expected the AIR-VLA OpenPI metadata: four RGB views, joint state, "
                         "20 Hz world deltas and single-finger metres")
    from amg_airvla.robots.airvla.kinematics import PandaKinematics

    asset = Path(config["air_vla"]["root"]) / "amg_generated" / "airvla_quad_panda.usda"
    return AirVlaHybridPolicy(client, request["prompt"], output, PandaKinematics(asset))
