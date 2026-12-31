"""Shared, parameterizable EE skills. Only commands are replayed, never states."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..tools.backends.grasp import quintic_blend
from ..unified import HZ

SKILLS = ("observe", "move", "reobserve", "pick", "transport", "place", "withdraw",
          "next", "finish", "abort")
DIAGNOSES = ("normal", "empty", "approach", "misaligned", "unknown")


def validate(action):
    if not isinstance(action, dict) or action.get("skill") not in SKILLS:
        raise ValueError("Invalid skill")
    if action.get("diagnosis", "unknown") not in DIAGNOSES:
        raise ValueError("Invalid diagnosis")
    allowed = {"skill", "diagnosis"}
    if action["skill"] == "move":
        allowed.update(("delta_m", "jaw", "yaw_rad"))
        delta = action.get("delta_m")
        if (not isinstance(delta, list) or len(delta) != 3 or
                any(type(v) not in (int, float) for v in delta)
                or not np.isfinite(delta).all() or np.linalg.norm(delta) > .30
                or action.get("jaw", "keep") not in ("keep", "open", "close")
                or type(action.get("yaw_rad", 0)) not in (int, float)
                or not abs(action.get("yaw_rad", 0)) <= np.pi):
            raise ValueError("Invalid relative movement")
    if action.keys() - allowed:
        raise ValueError("Unexpected action fields")
    return action


def _rotate(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def _transit(start, goal):
    """Quintic control references at 120 Hz with a short settling interval."""
    r0 = _rotate(start[3:7])
    dr = (_rotate(goal[3:7]) * r0.inv()).as_rotvec()
    dx = goal[:3] - start[:3]
    n = round(HZ * max(.25, 1.875 * np.linalg.norm(dx)/.15, 1.875 * np.linalg.norm(dr)/.75))
    t = quintic_blend(np.arange(1, n + 1) / n)[:, None]
    r = Rotation.from_rotvec(t * dr) * r0
    commands = np.c_[start[:3] + t * dx, np.roll(r.as_quat(), 1, axis=1), np.full(n, goal[-1])]
    return np.vstack((commands, np.tile(goal, (round(.35*HZ), 1))))


def _relative(segment, current):
    """Preserve the tracking offset. A placement never silently recentres a load."""
    path = segment.copy()
    path[:, :3] += current[:3] - segment[0, :3]
    if not np.array_equal(current[3:7], segment[0, 3:7]):
        rotation = _rotate(current[3:7]) * _rotate(segment[0, 3:7]).inv()
        path[:, 3:7] = np.roll((rotation * _rotate(segment[:, 3:7])).as_quat(), 1, axis=1)
    return path


def commands(cycle, action, current, *, previous=None):
    """Yield (phase, command) at the control rate for one explicit decision."""
    skill = validate(action)["skill"]
    ticks, demo = cycle.ticks, cycle.data["command"]
    if skill == "observe":
        path = np.tile(current, (round(.25*HZ), 1))
    elif skill == "move":
        goal = current.copy()
        goal[:3] += action["delta_m"]
        turn = Rotation.from_euler("z", action.get("yaw_rad", 0.))
        goal[3:7] = np.roll((turn * _rotate(current[3:7])).as_quat(), 1)
        goal[-1] = dict(open=1., close=-1., keep=current[-1])[action.get("jaw", "keep")]
        path = _transit(current, goal)
    elif skill == "reobserve":
        goal = demo[ticks["pick"]].copy()
        goal[-1] = 1.
        path = _transit(current, goal)
    elif skill == "next":
        # The last command of the previous cycle advances to the first
        # observation of the next one, without any reset or teleport.
        path = _relative(np.vstack((previous, demo[:ticks["pick"]])), current)
    else:
        a, b = {"pick": ("pick", "carry"), "transport": ("carry", "lower"),
                "place": ("lower", "retreat"), "withdraw": ("retreat", "finished")}[skill]
        path = _relative(demo[ticks[a]:ticks[b]], current)
    for i, command in enumerate(path):
        phase = {"transport": "carry", "withdraw": "retreat"}.get(skill, skill)
        if skill == "place":
            phase = "lower" if i < ticks["open"] - ticks["lower"] else "open"
        yield phase, command.copy()
