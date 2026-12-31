"""Stage selection and verified physical warm-up for continuous transfers."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import HZ
from .missions import PROTOCOL

STAGES = ("grasp", "transport", "place", "retreat")
START_PHASE = dict(transport="carry", place="lower", retreat="retreat")
# SI units. Compare a window, including relative motion, instead of one still frame.
TOLERANCE = dict(base_m=.005, tool_m=.005, object_m=.003, jaw_m=.002,
                 arm_rad=.02, base_rad=.02, tool_rad=.02, object_rad=.035,
                 relative_m=.003, object_speed_m_s=.03, base_speed_m_s=.03)


def selection(stages):
    if not stages:
        return list(STAGES)
    if stages == ["approach"]:
        return stages
    if stages[0] not in STAGES:
        raise ValueError("approach is an isolated pregrasp test")
    first = STAGES.index(stages[0])
    if list(STAGES[first:first + len(stages)]) != stages:
        raise ValueError("Select consecutive stages in order: " + " ".join(STAGES))
    return stages


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def arrays(trace):
    keys = ("time_s", "base_m", "tool_pose", "jaw_m", "object_m", "command",
            "arm_rad", "base_quat", "object_quat")
    return {name: np.asarray(col, dtype=float) for name, col in zip(keys, zip(*trace), strict=True)}


def _rotation(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def compare(expected, actual):
    """Maximum differences during the last 0.1 s of the control prefix."""
    def distance(x):
        return float(np.max(np.linalg.norm(x, axis=-1)))

    def angle(a, b):
        return float(np.max((_rotation(a).inv() * _rotation(b)).magnitude()))

    def relative(row):
        tool = row["tool_pose"]
        return _rotation(tool[:, 3:]).inv().apply(row["object_m"] - tool[:, :3])

    if any(not np.isfinite(x).all() for row in (actual, expected) for x in row.values()):
        raise ValueError("Nonfinite replay sample")
    a, b = actual, expected
    errors = {k: distance(a[k] - b[k]) for k in ("base_m", "object_m", "arm_rad")}
    errors.update(tool_m=distance(a["tool_pose"][:, :3] - b["tool_pose"][:, :3]),
                  jaw_m=float(np.max(np.abs(a["jaw_m"] - b["jaw_m"]))),
                  relative_m=distance(relative(a) - relative(b)),
                  tool_rad=angle(a["tool_pose"][:, 3:], b["tool_pose"][:, 3:]),
                  base_rad=angle(a["base_quat"], b["base_quat"]),
                  object_rad=angle(a["object_quat"], b["object_quat"]))
    for name in ("object", "base"):
        key = name + "_m"
        errors[name + "_speed_m_s"] = distance(np.diff(a[key] - b[key], axis=0)) * HZ
    return dict(errors=errors, limits=TOLERANCE, passed=all(errors[k] <= v for k, v in TOLERANCE.items()))


class Prefix:
    """Replay only commands before the requested boundary. No state injection."""

    def __init__(self, root, case, start):
        from ..tools.backends import GRASP_POSE_BACKENDS
        from .experts import SUPPORT

        source = json.loads((Path(root) / "manifest.json").read_text())
        method, = source["methods"]
        if (method not in (*GRASP_POSE_BACKENDS, SUPPORT) or method == "gpd_amg"
                or source.get("stage_eval", {}).get("grasp_retries")):
            raise ValueError("Expected one single-attempt method with a replayable EE history")
        directory = Path(root) / case["id"] / method
        row = json.loads((directory / "grasp.json").read_text())
        path = directory / "trajectory.npz"
        if (row["method"] != method or row["case_id"] != case["id"]
                or row.get("protocol") != PROTOCOL or row.get("attempts")
                or not row.get("eligible_starts", {}).get(start)
                or row.get("trajectory_sha256") != digest(path)):
            raise ValueError("Missing or invalid physical start trajectory")
        # Each event marks the final control tick of the preceding phase.
        phases = ("pick", "carry", "lower", "open", "retreat")
        self.ticks = {}
        for phase in phases[:phases.index(START_PHASE[start]) + 1]:
            time, = (e["time_s"] for e in row["phase_events"] if e["phase"] == phase)
            tick = round(time * HZ)
            if abs(time * HZ - tick) > 1e-6 or tick <= max(self.ticks.values(), default=-1):
                raise ValueError("Invalid stage boundary")
            self.ticks[phase] = tick
        self.tick = self.ticks[START_PHASE[start]]
        self.window = round(.1 * HZ) + 1
        with np.load(path, allow_pickle=False) as data:
            self.commands = data["command"][:self.tick + 1]
            if (self.tick < self.window or self.commands.shape != (self.tick + 1, 8)
                    or not np.isfinite(self.commands).all()
                    or data["time_s"][:self.tick + 1].shape != (self.tick + 1,)
                    or not np.allclose(data["time_s"][:self.tick + 1], np.arange(self.tick + 1)/HZ,
                                       atol=1e-8, rtol=0)):
                raise ValueError("Malformed physical replay prefix")
            self.expected = {k: data[k][self.tick+1-self.window:self.tick+1] for k in data.files}
            widths = dict(tool_pose=7, base_m=3, object_m=3, arm_rad=4, base_quat=4, object_quat=4)
            if (self.expected["jaw_m"].shape != (self.window,)
                    or any(self.expected[k].shape != (self.window, width) for k, width in widths.items())
                    or not all(np.isfinite(v).all() for v in self.expected.values())):
                raise ValueError("Malformed physical replay window")
        self.sha = row["trajectory_sha256"]
