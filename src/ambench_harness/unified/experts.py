"""One reproducible full-run demonstration per job, outside baseline scoring."""

from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from .assembly import BENCH, FEED, SHOULDER_H, SUPPORT_Z

# Selected successful demonstrations. Never select a backend/seed on benchmark runs.
SUPPORT = "support_88"
EXPERTS = {
    "K1": ("geometry", 101),
    "K2": ("geometry", 101),
    "K3": ("geometry", 35167),
    "A1": ("geometry", 101),
    "A2": ("geometry", 101),
    "A3": ("geometry", 35021),
    "I1": ("ggcnn", 101),
    "I2": (SUPPORT, 101),
    "I3": (SUPPORT, 101),
}


def support_grasp(args, context):
    """Industrial demo only. Estimate XY from wrist depth and use known support heights."""
    from ..tools.backends.grasp import cloud_from_view, plan_ranked_grasps

    started = monotonic()
    target = context.target_observations[args["target"]]
    view = target.view
    cloud, rows, cols = cloud_from_view(view)
    surface = cloud[target.mask[rows, cols].astype(bool)] @ view.optical_to_local.T + view.origin
    xy = (surface[:, :2].min(axis=0) + surface[:, :2].max(axis=0)) / 2
    on_feed = np.all(np.abs(xy - FEED[:2]) <= .045)
    support = SUPPORT_Z if on_feed else BENCH
    # The jaws must close on the handle, clear of the wider seating flange.
    grip_start = support + (SHOULDER_H if on_feed else 0.)
    hand = context.gripper
    tip = np.r_[xy, grip_start + .008 + (hand.front - hand.tip_offset[0])]
    axes = view.optical_to_local.T @ Rotation.from_euler("y", 88., degrees=True).as_matrix()
    point = view.optical_to_local.T @ (tip - view.origin)
    context.diagnostics["expert"] = dict(visible_center_xy_m=xy.tolist(), support_m=support,
                                         grip_start_m=grip_start, clearance_m=.008, pitch_deg=88.)
    candidate = np.r_[point, axes.ravel(), 1., np.nan]
    return plan_ranked_grasps([candidate], view, context, "wrist", SUPPORT, monotonic() - started,
                              predicts_width=False)


def register(registry):
    registry.register("grasp_pose", SUPPORT, "Industrial workcell demonstration only", support_grasp)
