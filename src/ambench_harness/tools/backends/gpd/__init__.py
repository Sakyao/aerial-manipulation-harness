"""One live GPD detector, two independently registered grasp selectors."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ...contracts import ToolUnavailable
from ...gripper import CalibratedGripper
from .detector import Gpd, native_dimensions
from ..grasp import (
    cloud_from_view,
    plan_ranked_grasps,
    register_grasp_backend,
    require_target_depth,
)


def full_config(text):
    # Remove only the export truncation. No change in sampling or classification.
    new, n = re.subn(r"(?m)^\s*num_selected\s*=\s*\d+", "num_selected = 10000", text)
    if n != 1:
        raise ValueError("Expected one GPD output count")
    return new


def execute_choice(report, context, landmark, seen, elapsed):
    hand = context.gripper
    d = context.diagnostics
    key = report["selector"]
    d[key] = {k: v for k, v in report.items() if k != "variants"}
    d.update(
        candidate_count=report["count"],
        candidate_generation_wall_s=elapsed,
        gpd_sampling="upstream_explicit_samples",
    )
    win = report["selected"]
    if win is None:
        raise ToolUnavailable(key + "_" + report["reason"])
    row = np.array(win["raw"], dtype=float)
    frame = row[3:12].reshape(3, 3)
    if win["flip"]:
        frame[:, 1:] *= -1
    delta = float(hand.front - hand.tip_offset[0])
    row[:3] -= delta * frame[:, 0]
    d["gpd_tip_to_reference_m"] = -delta
    steps = plan_ranked_grasps(
        row[None], seen.view, context, landmark.camera, "gpd", elapsed, target_mask=seen.mask
    )
    selected = d["selected_grasp"]
    cmd = selected["ee_goal_local"]
    goal = np.asarray(win["goal"])
    rot = Rotation.from_quat(np.roll(cmd[3:7], -1)).as_matrix()
    if not (
        np.allclose(cmd[:3], goal[:3, 3], rtol=0, atol=2.0e-6)
        and np.allclose(rot, goal[:3, :3], rtol=0, atol=2.0e-6)
    ):
        raise ValueError("Executed GPD TCP differs from IK selection")
    selected.update(detector_rank=win["rank"], antipodal_roll_flipped=win["flip"])
    d["candidate_count"] = report["count"]
    return steps


def register(registry, name, options, device, seed):
    platform = options["platform"]
    if platform not in ("fa_hexa", "quad_panda") or options.get("hand_geometry", "robot") != "robot":
        raise ValueError("GPD needs a calibrated platform")
    if name not in ("gpd", "gpd_amg") or "_choices" in options:
        raise ValueError("GPD requires a live detector and a registered selector")
    detector = Gpd(options)
    if detector.trace_dir:
        detector.trace_dir.mkdir(parents=True, exist_ok=True)

    def plan(args, context):
        from .solver import solve

        started = monotonic()
        if context.robot_state is None or not isinstance(context.gripper, CalibratedGripper):
            raise ToolUnavailable(name + "_missing_robot_state_or_calibration")
        if context.execution.get("orientation", "legacy") != "legacy":
            raise ValueError("Cannot rerank GPD symmetry after selection")
        target = args["target"]
        seen = context.target_observations[target]
        landmark = context.landmarks[target]
        view = seen.view
        points, y, x = cloud_from_view(view)
        if seen.mask is None:
            x0, y0, x1, y1 = landmark.box
            mask = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
        else:
            mask = seen.mask[y, x].astype(bool)
        samples = require_target_depth(points, mask, context)
        dims = native_dimensions(context.gripper)
        context.diagnostics["gpd_hand_geometry"] = dims
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.cfg"
            cfg = full_config(detector.config.read_text())
            path.write_text(cfg)
            raw = Gpd(dict(options, config=path, cwd=detector.cwd)).detect(points, samples, dims)
        if len(raw) >= 10000:
            raise RuntimeError("Truncated GPD export")
        elapsed = monotonic() - started
        voxel = float(re.search(r"(?m)^voxel_size\s*=\s*([0-9.eE+-]+)", cfg)[1])
        removed = 0
        if name == "gpd_amg":
            # select_live checks the path starting at the observed hand. The
            # detector still saw every point, including both visible fingers.
            from ...self_filter import scene_keep, without_current_gripper

            if context.execution.get("historical") is True:
                captured = getattr(seen, "captured_robot", None) or context.observation
                keep = without_current_gripper(points, mask, view, captured, context.gripper)
            else:
                keep = scene_keep(points, mask, view, context, name)
            if not keep[mask].all():
                raise ValueError("AMG self subtraction removed a target sample")
            removed = int((~keep).sum())
            points, mask = points[keep], mask[keep]
        report = solve(platform, context.robot_state, view, points, mask, raw, dims,
                       context.gripper.front, voxel, selector=name)
        if name == "gpd_amg":
            report["path_self_points_removed"] = removed
        report.update(detector_wall_s=elapsed, selection_wall_s=monotonic() - started - elapsed)
        return execute_choice(report, context, landmark, seen, monotonic() - started)

    description = "GPD Eq. (1)" if name == "gpd" else "GPD with AMG select_live ordering"
    register_grasp_backend(registry, name, description, plan)
