"""Bounded wrist viewpoint search around the first unsuccessful observation."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from ..images import encode_jpeg
from .contracts import Step, ToolUnavailable


VIEWPOINT_SYSTEM = (
    "Choose one untried wrist viewpoint from context.tools to find context.target. "
    "The directions are relative to the initial wrist view. Use visible landmarks as clues. "
    "Earlier misses apply only to their viewpoints. If there is no useful visual clue, "
    "choose uncertain so the search can cover the remaining directions. Never report that "
    "the target has been found. Return one JSON object with tool and empty args."
)
_TILT_DEG = 24.
_DIRECTIONS = {
    "left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1),
}


@dataclass
class ViewpointSearch:
    anchor_pose: np.ndarray
    optical_axes: np.ndarray
    anchor_rgb: Image.Image | None
    attempts: dict[str, str] = field(default_factory=dict)
    last_reached: str = "initial"

    @classmethod
    def begin(cls, pose, view, *, use_vlm):
        axes = np.asarray(view.optical_to_local)
        if (axes.shape != (3, 3) or not np.isfinite(axes).all()
                or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-3)
                or not np.isfinite(pose).all() or np.linalg.norm(pose[3:7]) < 0.99):
            raise ToolUnavailable("invalid wrist calibration or end-effector pose")
        image = _image(view.rgb) if use_vlm else None
        return cls(pose.copy(), axes.copy(), image)

    def remaining(self):
        return {name: f"Look {name} of the initial wrist view." for name in _DIRECTIONS if name not in self.attempts}

    def coverage_choice(self):
        visited = [np.zeros(2), *[np.asarray(_DIRECTIONS[key]) for key in self.attempts]]
        # Prioritize directions far from views that have already been attempted.
        return max(self.remaining(), key=lambda name: sum(
            np.linalg.norm(np.asarray(_DIRECTIONS[name]) - other) for other in visited
        ))

    def goal(self, direction, jaw):
        x, y = _DIRECTIONS[direction]
        right, down = self.optical_axes[:, 0], self.optical_axes[:, 1]
        tilt = Rotation.from_rotvec(np.deg2rad(_TILT_DEG) * (x * down - y * right))
        anchor = Rotation.from_quat(np.roll(self.anchor_pose[3:7], -1))
        return np.r_[self.anchor_pose[:3], np.roll((tilt * anchor).as_quat(), 1), jaw]

    def decision_image(self, view):
        if not self.attempts:
            return encode_jpeg(self.anchor_rgb)
        current = _image(view.rgb)
        anchor = self.anchor_rgb
        canvas = Image.new("RGB", (anchor.width + current.width, max(anchor.height, current.height) + 18))
        canvas.paste(anchor, (0, 18))
        canvas.paste(current, (anchor.width, 18))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 2), "Initial wrist view", fill="white")
        draw.text((anchor.width + 4, 2), "Latest wrist view", fill="white")
        return encode_jpeg(canvas)


def _image(rgb):
    image = rgb.copy().convert("RGB") if isinstance(rgb, Image.Image) else Image.fromarray(rgb).convert("RGB")
    image.thumbnail((512, 384))
    return image


def _look(args, context):
    # The waypoint comes from the calibrated, bounded candidates in ViewpointSearch.
    yield Step(np.asarray(args["goal"], dtype=float), 0.15, 0.04, 0.2)


def register(registry):
    registry.register("search", "coverage", "Cover untried wrist viewing directions.", _look)
    registry.register("search", "vlm_viewpoint", "Choose a wrist viewing direction using visual clues.", _look)
