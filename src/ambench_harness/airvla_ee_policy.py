"""Accept an OpenPI EE8 policy in the AIR-VLA MPC and physical judge runtime."""

from collections import deque
import json
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np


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
            robot = observation["robot"]
            cameras = observation["cameras"]
            missing = set(self.cameras) - cameras.keys()
            if missing:
                raise ValueError(f"Missing requested AIR-VLA cameras: {sorted(missing)}")
            payload = {
                "prompt": self.prompt,
                "state": np.asarray(
                    np.r_[robot["tool_pos"], robot["tool_quat_wxyz"], robot["gripper_finger_m"] * 2],
                    dtype=np.float32,
                ),
                "images": {name: np.moveaxis(np.asarray(cameras[name]["rgb"]), -1, 0)
                           for name in self.cameras},
            }
            start = monotonic()
            reply = self.client.infer(payload)
            elapsed = monotonic() - start
            actions = np.asarray(reply["actions"], dtype=np.float64)
            if actions.ndim != 2 or actions.shape[1] != 8 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("AIR-VLA OpenPI requires a nonempty finite [horizon, 8] action chunk")
            if np.any(np.linalg.norm(actions[:, 3:7], axis=1) < 1e-9) or np.any(np.abs(actions[:, 7]) > 1):
                raise ValueError("AIR-VLA OpenPI requires valid WXYZ quaternions and jaw commands in [-1, 1]")
            self.actions.extend(actions)
            self.events.append({"kind": "vla", "stage": "inference", "backend": "openpi",
                                "duration_s": elapsed, "blocked_start_s": start - self.started,
                                "blocked_end_s": start + elapsed - self.started, "outcome": "ok"})
        return self.actions.popleft()

    def close(self):
        (self.output / "harness_events.json").write_text(
            json.dumps({"events": self.events}, allow_nan=False), encoding="utf-8",
        )


def make_policy(scene, instruction):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    request = json.loads(Path(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text(encoding="utf-8"))
    if scene != request["scene"] or instruction.replace("_", " ") != request["prompt"]:
        raise ValueError("AIR-VLA task does not match the evaluation request")
    endpoint = urlsplit(request["config"]["policy_options"]["url"])
    client = WebsocketClientPolicy(host=endpoint.hostname, port=endpoint.port)
    declared = client.get_server_metadata().get("action_semantics")
    if declared is not None and declared != "airvla_ee_absolute":
        raise ValueError(f"OpenPI server declares incompatible action semantics {declared!r}")
    return AirVlaEndEffectorPolicy(client, request["prompt"], Path(request["output_dir"]),
                                  cameras=request["config"]["observations"]["cameras"])
