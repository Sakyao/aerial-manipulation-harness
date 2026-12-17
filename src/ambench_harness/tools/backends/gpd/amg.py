"""Port of amg_ambench_migration/experiments/upper_workspace/continuous.py.

Order *rows* by the smaller of two angular distances, then all IK branches
of that row by arm travel plus base translation. Do not fix the flip before
checking the branches. The path is a feasibility proxy, never an MPC command.
"""
from collections import Counter
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ..grasp import PREGRASP_M, FAR_APPROACH_M, FAR_APPROACH_THRESHOLD_M

FLIP = np.diag([1., -1., -1.])
RESOLUTION = .002  # UpperWorkspace.path_resolution
JOINT_MARGIN = np.deg2rad(1.)  # select_live, joint_operating_margin_1deg


def rotation_cost(initial, rotation):
    relative = initial.T @ rotation
    return min(Rotation.from_matrix(r).magnitude() for r in (relative, relative @ FLIP))


def branch_cost(q, base, q0, start):
    return float(np.linalg.norm(q - q0) + np.linalg.norm(base[:3, 3] - start[:3, 3]))


def ordered_rows(raw, axes, initial, dimensions):
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite GPD row")
    rows = []
    for i, row in enumerate(raw):
        if row[12] <= 0 or not dimensions["min_aperture"] <= row[13] <= dimensions["max_aperture"]:
            continue
        r = Rotation.from_matrix(axes @ row[3:12].reshape(3, 3)).as_matrix()
        rows.append((rotation_cost(initial, r), i, r))
    # Stable, preserving the original detector order for an identical angle.
    return sorted(rows, key=lambda item: item[0])


def _transition(start, end, n):
    for t in np.linspace(0., 1., n):
        yield start + (end - start) * (t**3 * (10. - 15.*t + 6.*t*t))


def approach_check(bot, endpoint, start, q0, current, goal, base, q, links):
    from .model import tf

    # ContinuousReference.posture, using the actual Harness staging distances.
    direction = goal[:3, 0]
    distance = PREGRASP_M
    if np.linalg.norm(current[:3, 3] - (goal[:3, 3] - distance*direction)) > FAR_APPROACH_THRESHOLD_M:
        distance += FAR_APPROACH_M
    pre = base[:3, 3] - distance*direction
    x0 = np.r_[start[:3, 3], Rotation.from_matrix(start[:3, :3]).as_euler("xyz"), q0]
    x1 = np.r_[pre, Rotation.from_matrix(base[:3, :3]).as_euler("xyz"), q]
    displacement = np.linalg.norm(pre - start[:3, 3]) + 1.5 * np.abs(x1[3:] - x0[3:]).sum()
    count = max(2, int(np.ceil(displacement/RESOLUTION)) + 1)

    def transition(n):
        for p in _transition(x0, x1, n):
            pose = tf(Rotation.from_euler("xyz", p[3:6]).as_matrix(), p[:3])
            if endpoint.collision(bot, pose, bot.fk(p[6:])[1]):
                return False
        return True

    if not transition(9):
        return "transition_coarse", 0
    # Check the open-hand approach through contact. The common executor owns
    # closing, withdrawal and lift. No object pose or post-contact model is used.
    samples = int(np.ceil(distance / RESOLUTION)) + 1
    for offset in np.linspace(distance, 0., samples):
        pose = base.copy()
        pose[:3, 3] -= offset * direction
        if endpoint.collision(bot, pose, links):
            return "grasp_path", 0
    if not transition(count):
        return "transition", 0
    return None, count + samples


def select_live(bot, B, q0, view, points, mask, raw, dimensions, front, endpoint):
    from .model import tf

    started = monotonic()
    current = B @ bot.fk(q0)[0]
    rows = ordered_rows(raw, view.optical_to_local, current[:3, :3], dimensions)
    failures = Counter()
    report = dict(count=len(raw), selected=None, eligible=len(rows), rejections=failures,
                  initial_tool=current.tolist(), ordered_indices=[i + 1 for _, i, _ in rows])
    for order, (angle, i, r) in enumerate(rows, 1):
        tcp = view.origin + view.optical_to_local @ raw[i, :3] - front*r[:, 0]
        branches = []
        for flip, rotation in enumerate((r, r @ FLIP)):
            goal = tf(rotation, tcp)
            for q, base, links in endpoint.inverse.solve(goal):
                branches.append((branch_cost(q, base, q0, B), q, base, links, goal, flip))
        if not branches:
            failures["no_ik"] += 1
        for cost, q, base, links, goal, flip in sorted(branches, key=lambda b: b[0]):
            if monotonic() - started > 120.:
                report["reason"] = "planning_wall_time_budget_exhausted"
                return report
            if np.any(q < bot.limits[:, 0] + JOINT_MARGIN) or np.any(q > bot.limits[:, 1] - JOINT_MARGIN):
                failures["joint_operating_margin_1deg"] += 1
                continue
            if endpoint.collision(bot, base, links):
                failures["grasp_geometry"] += 1
                continue
            reason, samples = approach_check(bot, endpoint, B, q0, current, goal, base, q, links)
            if reason:
                failures[reason] += 1
                continue
            report["selected"] = dict(
                rank=i + 1, flip=bool(flip), raw=raw[i].tolist(), goal=goal.tolist(),
                base=base.tolist(), q=q.tolist(), order=order, min_turn_rad=float(angle),
                actual_goal_turn_rad=float(Rotation.from_matrix(current[:3, :3].T @ goal[:3, :3]).magnitude()),
                joint_distance_rad=float(np.linalg.norm(q - q0)),
                base_distance_m=float(np.linalg.norm(base[:3, 3] - B[:3, 3])),
                branch_cost=cost, checked_path_samples=samples,
            )
            return report
    report["reason"] = "no_safe_branch" if rows else "no_positive_class"
    return report
