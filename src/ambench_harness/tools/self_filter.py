"""Mask-safe robot subtraction from a measured cloud, never from camera depth."""
import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import ToolUnavailable
from .gripper import CalibratedGripper


def without_current_gripper(scene, target_mask, view, observation, gripper, *, conservative=False):
    rotation = Rotation.from_quat(np.roll(observation.pose[3:7], -1)).as_matrix()
    tip = observation.pose[:3] + rotation @ gripper.tip_offset
    local = (scene @ view.optical_to_local.T + view.origin - tip) @ rotation
    fraction = (observation.jaw_width - gripper.closed_width) / (gripper.open_width - gripper.closed_width)
    fingers = gripper.fingers(2 * fraction - 1.)
    self_points = np.zeros(len(scene), dtype=bool)
    for i, box in enumerate(np.concatenate((fingers, gripper.palm[None]))):
        if not conservative:
            self_points |= np.all((local >= box[0] - .001) & (local <= box[1] + .001), axis=1)
            continue
        # Undilated broad phase, then a thin measured shell on the convex hull.
        ids = np.flatnonzero(np.all((local >= box[0]) & (local <= box[1]), axis=1) & ~target_mask)
        planes = gripper.hulls[i]
        relative = local[ids] - box[0]
        for start in range(0, len(ids), 512):
            block = relative[start:start+512]
            gap = (block @ planes[:, :3].T + planes[:, 3]).max(axis=1)
            self_points[ids[start:start+512]] = (gap >= -.001) & (gap <= 1e-7)
    return ~self_points | target_mask


def scene_keep(scene, target, view, context, backend):
    mode = getattr(context, "execution", {}).get("self_filter", "legacy")
    apply = mode == "robot_geometry" or (mode == "legacy" and backend == "geometry")
    keep = np.ones(len(scene), dtype=bool)
    if apply:
        if mode == "robot_geometry" and not getattr(context.gripper, "hulls", ()):
            raise ToolUnavailable("missing_self_filter_geometry")
        if not isinstance(context.gripper, CalibratedGripper):
            raise ToolUnavailable("self_filter_requires_calibrated_gripper")
        state = context.observation
        if mode == "robot_geometry":
            for reading in getattr(context, "target_observations", {}).values():
                if reading.view is view and getattr(reading, "captured_robot", None) is not None:
                    state = reading.captured_robot
                    break
        keep = without_current_gripper(scene, np.asarray(target, dtype=bool), view, state, context.gripper,
                                       conservative=mode == "robot_geometry")
    context.diagnostics.update(self_gripper_points_removed=int((~keep).sum()),
                               self_filter_mode=mode, self_filter_target_points=int(target.sum()))
    return keep
