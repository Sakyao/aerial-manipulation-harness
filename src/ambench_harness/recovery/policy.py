"""The agent boundary is JSON. No scene objects, simulator handles or scores."""

import base64
import io
import json
import socket

import numpy as np
from PIL import Image

from .skills import DIAGNOSES, SKILLS, validate


def _png(frame):
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _fields(obj, fields):
    if not isinstance(obj, dict) or obj.keys() != set(fields.split()):
        raise ValueError("Unexpected fields in recovery observation")


def _numbers(obj, **shapes):
    for name, shape in shapes.items():
        array = np.asarray(obj[name])
        if array.shape != shape or array.dtype.kind not in "ifu" or not np.isfinite(array).all():
            raise ValueError(f"Invalid recovery measurement {name}")


def _pixels(data, modes):
    if not isinstance(data, str):
        raise ValueError("Invalid recovery image")
    with Image.open(io.BytesIO(base64.b64decode(data, validate=True)), formats=["PNG"]) as frame:
        if frame.mode not in modes:
            raise ValueError("Invalid recovery image channels")
        return np.array(frame)


def public_packet(data):
    """Validate every nested field before passing it to a socket or vision model."""
    _fields(data, "instruction next_planned_skill planned_ee_wxyz remaining_s target_number "
            "target_count wrist robot history prior_actions skills diagnoses")
    if (not isinstance(data["instruction"], str) or data["next_planned_skill"] not in SKILLS
            or data["skills"] != list(SKILLS) or data["diagnoses"] != list(DIAGNOSES)
            or type(data["target_number"]) is not int or type(data["target_count"]) is not int
            or not 1 <= data["target_number"] <= data["target_count"]
            or not isinstance(data["history"], list) or not data["history"]
            or not isinstance(data["prior_actions"], list)):
        raise ValueError("Invalid recovery observation")
    _numbers(data, remaining_s=(), planned_ee_wxyz=(7,))
    _fields(data["robot"], "base_pos base_quat_wxyz arm_joint_pos")
    _numbers(data["robot"], base_pos=(3,), base_quat_wxyz=(4,), arm_joint_pos=(4,))
    for record in data["history"]:
        _fields(record, "ago_s tool_wxyz jaw_m command")
        _numbers(record, ago_s=(), jaw_m=(), tool_wxyz=(7,), command=(8,))
    for action in data["prior_actions"]:
        validate(action)
    camera = data["wrist"]
    _fields(camera, "rgb_png depth_mm_png intrinsics position_m optical_quat_wxyz")
    _numbers(camera, intrinsics=(3, 3), position_m=(3,), optical_quat_wxyz=(4,))
    rgb = _pixels(camera["rgb_png"], ("RGB",))
    depth = _pixels(camera["depth_mm_png"], ("I;16", "I"))
    if rgb.shape[:2] != depth.shape or not depth.any() or depth.min() < 0 or depth.max() > 65535:
        raise ValueError("Invalid wrist RGB-D pair")
    # Decode/re-encode pixels to discard PNG text chunks and trailing bytes.
    return dict(data, wrist=dict(camera, rgb_png=_png(rgb), depth_mm_png=_png(depth.astype(np.uint16))))


def packet(instruction, next_skill, plan, history, frame, robot, remaining, index, count, decisions):
    """Explicit allowlist. History is robot feedback only, relative to now."""
    depth = np.asarray(frame["depth_m"])
    valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
    mm = np.rint(np.where(valid, depth, 0.) * 1000).astype(np.uint16)
    if not np.any(mm):
        raise ValueError("Missing wrist depth")
    wrist = dict(rgb_png=_png(frame["rgb"]), depth_mm_png=_png(mm))
    for field in ("intrinsics", "position_m", "optical_quat_wxyz"):
        wrist[field] = np.asarray(frame[field]).tolist()
    return dict(instruction=instruction, next_planned_skill=next_skill,
                planned_ee_wxyz=plan[:7].tolist(), remaining_s=remaining,
                target_number=index+1, target_count=count, wrist=wrist,
                robot={k: np.asarray(robot[k]).tolist()
                       for k in ("base_pos", "base_quat_wxyz", "arm_joint_pos")},
                history=[dict(ago_s=round(history[-1][0]-t, 5), tool_wxyz=tool[:7].tolist(),
                              jaw_m=float(width), command=cmd.tolist()) for t, tool, width, cmd in history],
                prior_actions=[validate(action) for action in decisions],
                skills=list(SKILLS), diagnoses=list(DIAGNOSES))


def baseline(observation, feedback):
    """Two explicit policies that use exactly the public controller interface."""
    skill = observation["next_planned_skill"]
    action = dict(skill=skill, diagnosis="normal")
    if not feedback or observation["prior_actions"]:
        return action
    last = observation["history"][-1]
    if last["jaw_m"] >= .085:
        return dict(skill="reobserve", diagnosis="approach")
    if last["jaw_m"] <= .006:
        return dict(skill="reobserve", diagnosis="empty")
    error = np.subtract(observation["planned_ee_wxyz"][:3], last["command"][:3])
    if np.linalg.norm(error) > .025:
        return dict(skill="move", diagnosis="misaligned", delta_m=error.tolist())
    return action


def decide(observation, agent, endpoint=None):
    # The same serialization boundary is applied to both reference policies.
    observation = public_packet(observation)
    payload = json.dumps(observation, allow_nan=False, separators=(",", ":")).encode()
    if agent in ("continue", "feedback"):
        return baseline(json.loads(payload), agent == "feedback")
    if agent != "socket" or not endpoint:
        raise ValueError("Expected a local agent socket")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(60.)
        client.connect(str(endpoint))
        client.sendall(payload + b"\n")
        with client.makefile("rb") as stream:
            line = stream.readline(4097)
        if len(line) > 4096 or not line.endswith(b"\n"):
            raise ValueError("Expected one bounded JSON action")
    return json.loads(line)
