"""Accept an OpenPI EE8 policy in the AIR-VLA MPC and physical judge runtime."""

from collections import deque
import json
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from .baselines import AIRVLA_EE_ACTIONS, DROID_ACTIONS


class AirVlaEndEffectorPolicy:
    """Send measured robot state and onboard images to an EE8 policy service."""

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
            if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("OpenPI requires a nonempty finite [horizon, 8] action chunk")
            self.actions.extend(self._validate(actions))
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

    def _validate(self, actions):
        if np.any(np.linalg.norm(actions[:, 3:7], axis=1) < 1e-9) or np.any(np.abs(actions[:, 7]) > 1):
            raise ValueError("AIR-VLA EE8 requires valid WXYZ quaternions and jaw commands in [-1, 1]")
        return actions

    def _command(self, action, robot):
        return action

    def close(self):
        (self.output / "harness_events.json").write_text(
            json.dumps({"events": self.events}, allow_nan=False), encoding="utf-8",
        )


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


def make_policy(scene, instruction):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    request = json.loads(Path(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text(encoding="utf-8"))
    if scene != request["scene"] or instruction.replace("_", " ") != request["prompt"]:
        raise ValueError("AIR-VLA task does not match the evaluation request")
    endpoint = urlsplit(request["config"]["policy_options"]["url"])
    client = WebsocketClientPolicy(host=endpoint.hostname, port=endpoint.port)
    config = request["config"]
    requested = config["policy_options"].get("action_semantics", AIRVLA_EE_ACTIONS)
    declared = client.get_server_metadata().get("action_semantics")
    if declared != requested and (declared is not None or requested == DROID_ACTIONS):
        raise ValueError(f"OpenPI action semantics {declared!r} do not match requested {requested!r}")
    output = Path(request["output_dir"])
    if requested == DROID_ACTIONS:
        from amg_airvla.robots.airvla.kinematics import PandaKinematics

        asset = Path(config["air_vla"]["root"]) / "amg_generated" / "airvla_quad_panda.usda"
        return AirVlaDroidPolicy(client, request["prompt"], output, PandaKinematics(asset))
    return AirVlaEndEffectorPolicy(client, request["prompt"], output,
                                  cameras=config["observations"]["cameras"])
