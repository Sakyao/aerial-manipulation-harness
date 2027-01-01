"""Observation-only language decision and an optional, task-independent translation tool.

The original tools arm summarizes a longer public history than the direct
arm. The stride comparison uses identical inputs, normalization and prompts,
adding only explicit comparisons to the displayed thresholds. No tool acts.
"""
from base64 import b64decode
from io import BytesIO
from hashlib import sha256
import json
import numpy as np

from .progress import STALL_RATIO

MODES = ("direct", "tools")
COMPARISONS = {"basic": MODES, "stride": ("ratios", "relations")}
ALL_MODES = MODES + COMPARISONS["stride"]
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


def stride_evidence(offsets, commands):
    """Unitless, causal progress. Use the exact same lookback in both arms.

    No endpoint, nominal speed, failure time, object or controller state is
    known. Do not interpret a pause or a replanning request as an advance.
    """
    a = np.asarray(offsets,float)
    require(a.shape == (len(commands)+1,3) and np.isfinite(a).all()
            and all(c in {v[1] for v in CHOICES.values()} for c in commands), "Bad progress data")
    distance = np.linalg.norm(a, axis=1)
    advances = -np.diff(distance)
    positive = [v for v,c in zip(advances[:-1],commands[:-1],strict=True)
                if c == "continue" and v > 0]
    if not positive:
        return dict(remaining=None, latest=None, preceding=None)
    stride = float(np.percentile(positive,75))
    def ratio(x):
        # Saturate extreme ratios to keep prompts bounded. Comparisons only
        # use the displayed values, never precision hidden from the model.
        return round(float(np.clip(x/stride,-100.,100.)),3)
    return dict(remaining=ratio(distance[-1]), latest=ratio(advances[-1]),
                preceding=ratio(advances[-2]))


def _stride_text(packet, offsets, commands, annotate):
    measured = stride_evidence(offsets, commands)
    summary = json.dumps(measured, separators=(",",":"), allow_nan=False)
    if annotate and measured["remaining"] is not None:
        label = dict(range="far" if measured["remaining"] > 1 else "near",
                     **{k:"low" if measured[k] <= STALL_RATIO else "advancing" for k in ("latest","preceding")})
        summary += " Comparisons: "+json.dumps(label, separators=(",",":"))
    return (
        f"Goal: {packet['instruction']} Active operation: {packet['next_skill']}. Select the next gripper action. "
        f"One interval is {packet['period_s']:.2f} s. Time left {packet['budget_s']:.2f} s. "
        "Distances use a typical prior advance as one unit. Remaining > 1 is far, otherwise near. "
        f"Progress <= {STALL_RATIO} is low, otherwise advancing. Null means still calibrating. "
        "A deliberate observation pauses motion for one interval. "
        "C = continue when calibrating, near, advancing, or just replanned. "
        "O = pause to observe if far and the last continue made low progress. "
        "R = request replanning if far and the last two intervals were continue then observe with low progress in both. "
        "S = stop if unsafe. Do not assume any disturbance. "
        f"Actions oldest to latest: {commands[-2:]}. Motion in stride units: {summary}. "
        "Reply with exactly one letter: C, O, R or S."
    )


def question(packet, mode):
    from PIL import Image
    require(mode in ALL_MODES, "Unknown decision ablation")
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
    if mode in COMPARISONS["stride"]:
        text = _stride_text(packet, offsets, commands, mode == "relations")
        require(len(text) <= 1600,"Decision prompt too long")
        return text, image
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
