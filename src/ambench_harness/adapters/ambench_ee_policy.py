"""Client for AM-Bench's OpenPI EE-local-relative service."""

import numpy as np

from pathlib import Path
from urllib.parse import urlsplit

from .openpi_policy import OpenPiPolicy

ZERO_SHOT = "pi05_zero_shot_ambench_ee"
FINETUNED = "pi05_ambench_lemon"
METHODS = (ZERO_SHOT, FINETUNED)
CONFIG = "pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative"
EXECUTED_CHUNK_STEPS = 8
POLICY_PERIOD_S = .05


class AmbenchEndEffectorPolicy(OpenPiPolicy):
    """Consume the service's decoded absolute EE8 actions without remapping."""

    def _payload(self, robot, cameras):
        return robot

    def _prepare_chunk(self, actions, robot):
        if actions.shape != (50, 8):
            raise ValueError(f"Expected 50 absolute EE8 actions, got {actions.shape}")
        if np.any(np.linalg.norm(actions[:, 3:7], axis=1) < 1e-9) or np.any(np.abs(actions[:, 7]) > 1):
            raise ValueError("AM-Bench EE8 requires valid WXYZ quaternions and jaw commands in [-1, 1]")
        return actions[:EXECUTED_CHUNK_STEPS]


def make_ambench_ee_policy(policy_url, prompt, output, *, checkpoint, fine_tuned):
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    endpoint = urlsplit(policy_url)
    if endpoint.scheme != "ws" or endpoint.hostname is None or endpoint.port is None:
        raise ValueError("Use an explicit AM-Bench OpenPI WebSocket host and port")
    client = WebsocketClientPolicy(host=endpoint.hostname, port=endpoint.port)
    metadata = client.get_server_metadata()
    if (metadata.get("checkpoint_id") != checkpoint
            or metadata.get("ambench_openpi_config") != CONFIG
            or metadata.get("action_representation") != "ee_local_relative"
            or metadata.get("fine_tuned_on_ambench") is not fine_tuned
            or not metadata.get("norm_stats_sha256")):
        raise ValueError(f"Expected {checkpoint} using AM-Bench EE-local-relative normalization")
    return AmbenchEndEffectorPolicy(client, prompt, Path(output)), metadata


def run_grasp(trial, env, dt, raw_observation, read_state, step, terminated, first_rgb):
    """Run 20 Hz policy targets through AM-Bench's native interpolation."""
    from collections import deque

    import torch
    from ambench_learn.data.action_resampling import interpolate_absolute_action_for_execution
    from ambench_learn.data.action_semantics import (
        EE_ABSOLUTE, canonicalize_absolute_action_quaternion_sign,
    )
    from ambench_learn.policies.pi.eval_utils import build_openpi_example

    stride = round(POLICY_PERIOD_S / dt)
    if stride <= 0 or abs(stride * dt - POLICY_PERIOD_S) > 1e-6:
        raise ValueError("AM-Bench simulation rate must be an integer multiple of 20 Hz")
    queued = deque()
    previous = torch.as_tensor(trial.command, dtype=torch.float32, device=env.device)
    for tick in range(round(trial.request["duration"] / dt)):
        measured, fruit = read_state()
        observation = None
        boundary = tick % stride == 0
        if boundary:
            payload = {}
            if not trial.vla.actions:
                payload = build_openpi_example(
                    raw_observation(), env, env_index=0, action_semantics=EE_ABSOLUTE,
                    prompt=trial.vla.prompt)
                payload.pop("am_bench/base_image", None)
                if first_rgb is not None:
                    payload["am_bench/ee_image"] = first_rgb
                    first_rgb = None
            observation = {"robot": payload, "cameras": {}}
        target = trial.advance(tick * dt, measured, fruit, terminated(), observation)
        if trial.done:
            break
        if boundary:
            goal = torch.as_tensor(target, dtype=torch.float32, device=env.device)
            goal = canonicalize_absolute_action_quaternion_sign(goal, env, reference_action=previous)
            queued.extend(interpolate_absolute_action_for_execution(previous, goal, stride))
            previous = goal
        if step(queued.popleft()):
            break
