"""Third-person framing for AM-Bench replay and the Kit viewport."""

import numpy as np

from amg.benchmark.ambench_contract import as_numpy


OVERVIEW_WIDTH = 1280
OVERVIEW_HEIGHT = 720
OVERVIEW_FPS = 15.0
OVERVIEW_FOCAL_LENGTH = 15.5
OVERVIEW_APERTURE = 20.955
OVERVIEW_PRIM_PATH = "/World/envs/env_0/OverviewCamera"

_VIEW_SIDE = np.array((-0.55, 0.85, 0.45))
_VIEW_SIDE /= np.linalg.norm(_VIEW_SIDE)
_FORWARD = -_VIEW_SIDE
_RIGHT = np.cross(_FORWARD, (0.0, 0.0, 1.0))
_RIGHT /= np.linalg.norm(_RIGHT)
_UP = np.cross(_RIGHT, _FORWARD)
_CORNERS = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def _workspace(task: str, cfg, base: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Use authored workspace bounds, including the task's reset variations."""
    if task == "NDT":
        x, y, inspection_height = cfg.goal_position
        # Track the active section of the warehouse wall on the way up.
        z = np.clip(base[2] + 0.45, 0.7, inspection_height)
        return np.array((x, y, z)), (0.36, 0.62, 0.50)
    if task == "TossBall":
        center = np.array(cfg.container_object_cfg.init_state.pos) + (0.0, 0.0, 0.20)
        return center, (0.75, 0.70, 0.20)
    if task == "CabinetPickPlace":
        center = np.array(cfg.pulling_door_position) + (0.76, 0.0, 1.17)
        return center, (0.54, 0.73, 0.83)
    if task == "OpenDoor":
        center = np.array(cfg.door_position) + (0.27, 0.0, 0.92)
        return center, (0.75, 0.94, 0.83)
    if task == "FrameAssembly":
        center = np.array(cfg.wall_position) - (0.28, 0.0, 0.27)
        return center, (0.52, 0.70, 0.73)
    if task == "LemonHarvesting":
        return np.array(cfg.wall_position) - (0.39, 0.0, 0.0), (0.62, 0.87, 1.0)
    center = cfg.window_position if task == "WipeWindow" else cfg.wall_position
    return np.array(center) - (0.12, 0.0, 0.0), (0.27, 0.72, 0.52)


class OverviewFraming:
    """Keep the vehicle, wrist and active workspace inside a padded camera frustum."""

    def __init__(self, task: str, cfg):
        self.task = task
        self.cfg = cfg
        self.focus: np.ndarray | None = None
        self.distance = 0.0

    def pose(self, state: dict, origin: np.ndarray, elapsed_s: float) -> tuple[np.ndarray, np.ndarray]:
        base = as_numpy(state["base_pos"])
        wrist = as_numpy(state["ee_pos"])
        workspace, extent = _workspace(self.task, self.cfg, base)
        points = np.concatenate((
            base + (0.0, 0.0, 0.19) + _CORNERS * (0.64, 0.64, 0.59),
            wrist + _CORNERS * (0.30, 0.30, 0.33),
            workspace + _CORNERS * extent,
        ))
        focus = (points.min(axis=0) + points.max(axis=0)) / 2
        blend = -np.expm1(-elapsed_s / 0.38)
        if self.focus is None:
            self.focus = focus
        else:
            self.focus += blend * (focus - self.focus)
        offsets = points - self.focus
        depth = offsets @ _FORWARD
        tan_horizontal = 0.89 * OVERVIEW_APERTURE / (2 * OVERVIEW_FOCAL_LENGTH)
        tan_vertical = tan_horizontal * OVERVIEW_HEIGHT / OVERVIEW_WIDTH
        required = max(
            2.25,
            float(np.max(np.abs(offsets @ _RIGHT) / tan_horizontal - depth)),
            float(np.max(np.abs(offsets @ _UP) / tan_vertical - depth)),
        )
        self.distance = max(required, self.distance + blend * (required - self.distance))
        target = self.focus + origin
        return target + self.distance * _VIEW_SIDE, target
