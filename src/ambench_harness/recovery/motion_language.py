"""Observation-only language decision and an optional, task-independent translation tool.

Both arms receive the same public instruction, RGB, action history and geometry.
The tool changes only the representation. It cannot issue a command.
"""
from base64 import b64decode
from io import BytesIO
from hashlib import sha256
import json
import numpy as np

MODES = ("direct", "tools")
CHOICES = {"C": ("normal", "continue"), "O": ("uncertain", "observe"),
           "R": ("deviation", "replan"), "S": ("uncertain", "stop")}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def signature(value):
    payload = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",",":")).encode()
    return sha256(payload).hexdigest()


def measurements(packet):
    """Recent TCP offsets from the same commanded endpoint. All coordinates in metres."""
    require(set(packet) == {"instruction","skills","next_skill","period_s","budget_s",
                            "command_delta_m","history","previous","wrist"}, "Unexpected decision fields")
    require(set(packet["wrist"]) == {"rgb_png","depth_mm_png","K","camera_to_world"},
            "Expected only public camera fields")
    history, previous = packet["history"], packet["previous"]
    require(len(history) >= 1 and all(set(p) == {"ago_s","tcp_xyz_xyzw","finger_travel_m"} for p in history)
            and all(set(p) == {"skill","diagnosis","valid","tcp_m"} for p in previous),
            "Unexpected measured history")
    require(set(packet["skills"]) == {v[1] for v in CHOICES.values()}
            and all(p["skill"] in packet["skills"] for p in previous), "Unknown motion options")
    delta = np.asarray(packet["command_delta_m"], float)
    now = np.asarray(history[-1]["tcp_xyz_xyzw"][:3], float)
    poses = np.asarray([p["tcp_m"] for p in previous]+[now], float)
    require(delta.shape == now.shape == (3,) and poses.shape == (len(previous)+1,3)
            and all(np.isfinite(x).all() for x in (delta,now,poses))
            and all(type(packet[k]) in (int,float) and 0 < packet[k] < np.inf for k in ("period_s","budget_s")),
            "Invalid translation history")
    return now-poses+delta


def tool(offsets, commands):
    """A distance change is a measurement, without an injected label or a recommended action."""
    distance = 1000*np.linalg.norm(offsets,axis=1)
    advance = -np.diff(distance)
    positive = [v for v,c in zip(advance[:-1],commands[:-1],strict=True) if c == "continue" and v > 0]
    typical = float(np.percentile(positive,75)) if positive else None
    return dict(remaining_mm=round(float(distance[-1]),1),
                recent_progress_mm=[round(float(x),1) for x in advance[-3:]],
                previous_positive_stride_mm=round(typical,1) if typical is not None else None)


def question(packet, mode):
    from PIL import Image
    require(mode in MODES, "Unknown decision ablation")
    offsets = measurements(packet)
    commands = [r["skill"] for r in packet["previous"]]
    instruction, action = packet["instruction"], packet["next_skill"]
    require(isinstance(instruction,str) and 0 < len(instruction) <= 260 and
            isinstance(action,str) and 0 < len(action) <= 40, "Bad instruction")
    frame = b64decode(packet["wrist"]["rgb_png"], validate=True)
    require(0 < len(frame) < 2**20, "Camera payload too large")
    with Image.open(BytesIO(frame)) as f:
        require(f.format == "PNG" and f.size == (384,384) and f.mode == "RGB", "Unexpected camera")
        image = np.array(f)
    text = (
        f"Goal: {instruction} Active operation: {action}. You control a moving gripper. "
        "Using its wrist image and measured motion, choose one next action. "
        "C = continue normally when progressing, starting, slowing near the endpoint, or already there. "
        "O = pause one interval to observe if motion appears stuck far from the endpoint. "
        "R = report deviation and request replanning if significant distance remains and motion has stalled. "
        "An observation pause itself is intentional. Avoid repeated replanning while moving or near the goal. "
        "S = stop for an unsafe situation. Do not assume a failure was injected. "
        f"Intervals {packet['period_s']:.2f} s, time left {packet['budget_s']:.2f} s. "
        f"Recent actions, oldest first: {commands[-5:]}. "
        f"Commanded endpoint minus measured position in mm, oldest to now: "
        f"{np.round(1000*offsets[-6:],1).tolist()}. "
    )
    if mode == "tools":
        summary = tool(offsets,commands)
        text += ("Motion tool: positive progress means approaching the endpoint. "
                 +json.dumps(summary,allow_nan=False,separators=(",",":"))+". ")
    text += "Reply with exactly one letter: C, O, R or S."
    require(len(text) <= 1600,"Decision prompt too long")
    return text,image


def decode(raw):
    require(isinstance(raw,str), "Expected raw text")
    key = raw.strip()
    if key not in CHOICES:
        return "invalid_choice"
    diagnosis, skill = CHOICES[key]
    return dict(diagnosis=diagnosis,skill=skill)
