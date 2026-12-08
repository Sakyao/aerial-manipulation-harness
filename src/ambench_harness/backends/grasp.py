"""Feed scene XYZ and masked samples to the upstream GPD detector."""

import os
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from ..tools import Step, ToolUnavailable
from ..tools._native import has_target


def cloud_from_view(view):
    depth = view.depth
    row, col = np.where(np.isfinite(depth) & (depth > 0))
    z = depth[row, col]
    intrinsic = view.intrinsic
    return np.c_[(col - intrinsic[0, 2]) * z / intrinsic[0, 0],
                 (row - intrinsic[1, 2]) * z / intrinsic[1, 1], z], row, col


class Gpd:
    def __init__(self, options):
        self.binary = Path(options["executable"])
        self.config = Path(options["config"])
        self.cwd = Path(options.get("cwd", self.config.parent))
        self.timeout = options.get("timeout_s", 30)
        trace_dir = options.get("_trace_dir")
        self.trace_dir = Path(trace_dir) if trace_dir else None
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK) or not self.config.is_file():
            raise RuntimeError("GPD requires an executable exporter and an upstream configuration")

    def plan(self, args, context):
        target = args["target"]
        landmark = context.landmarks[target]
        seen = context.target_observations[target]
        view = seen.view
        points, rows, cols = cloud_from_view(view)
        if seen.mask is None:
            x0, y0, x1, y1 = landmark.box
            foreground = (x0 <= cols) & (cols <= x1) & (y0 <= rows) & (rows <= y1)
        else:
            foreground = seen.mask[rows, cols]
        foreground = require_target_depth(points, foreground, context)
        started = monotonic()
        raw = self.detect(points, foreground)
        return plan_ranked_grasps(raw, view, context, landmark.camera, "gpd", monotonic() - started)

    def detect(self, points, samples):
        with TemporaryDirectory(prefix="ambench-gpd-", dir=self.trace_dir) as temporary:
            directory = Path(temporary)
            cloud = directory / "image.pcd"
            selected = directory / "samples.xyz"
            candidates = directory / "grasps.csv"
            config = directory / "headless.cfg"
            cloud.write_bytes(_pcd_header(len(points)) + np.asarray(points, dtype="<f4").tobytes())
            np.savetxt(selected, samples, fmt="%.8f")
            lines = self.config.read_text().splitlines()
            config.write_text("\n".join(
                key.strip() + " = 0" if separator and key.strip().startswith("plot") else line
                for line in lines for key, separator, _ in [line.partition("=")]
            ) + "\n")
            try:
                result = subprocess.run([self.binary, config, cloud, candidates, selected], cwd=self.cwd,
                                        text=True, capture_output=True, check=True, timeout=self.timeout)
            except subprocess.TimeoutExpired as error:
                raise ToolUnavailable("gpd_inference_timeout") from error
            if self.trace_dir is not None:
                report = self.trace_dir / str(int(monotonic() * 1e6))
                report.mkdir()
                copyfile(candidates, report / candidates.name)
                (report / "gpd.log").write_text(result.stdout + result.stderr)
            if candidates.stat().st_size == 0:
                return np.empty((0, 14))
            return np.loadtxt(candidates, delimiter=",", ndmin=2)


def require_target_depth(scene_points, foreground, context):
    target_points = scene_points[foreground]
    context.diagnostics.update(operation_point_mode="direct_grasp_pose",
                               scene_points=len(scene_points), target_depth_samples=len(target_points))
    if not len(target_points):
        raise ToolUnavailable("no_target_depth")
    return target_points


def plan_ranked_grasps(raw, view, context, camera, backend, elapsed):
    """Apply the same score ordering, gripper check and motion to each pose backend."""
    context.diagnostics.update(candidate_count=len(raw), candidate_generation_wall_s=elapsed)
    for rank, grasp in enumerate(sorted(raw, key=lambda entry: entry[12], reverse=True), start=1):
        if not np.isfinite(grasp).all():
            continue
        frame = grasp[3:12].reshape(3, 3)
        if not np.allclose(frame.T @ frame, np.eye(3), atol=0.02) or np.linalg.det(frame) <= 0:
            continue
        if context.gripper.closed_width <= grasp[13] <= context.gripper.open_width:
            steps = grasp_steps(grasp[:3], frame, view, context)
            context.diagnostics["selected_grasp"] = {
                "detector_rank": rank,
                "score": float(grasp[12]),
                "predicted_width_m": float(grasp[13]),
                "camera": camera,
                "tip_camera_m": grasp[:3].tolist(),
                "rotation_camera": frame.tolist(),
                "ee_goal_local": steps[-1].goal.tolist(),
            }
            context.diagnostics["preclose_waypoints"] = len(steps) - 1
            return steps
    raise ToolUnavailable(f"no_compatible_{backend}_grasp")


def grasp_steps(tip, frame, view, context):
    rotation = Rotation.from_matrix(view.optical_to_local @ frame)
    position = view.origin + view.optical_to_local @ tip - rotation.apply(context.gripper.tip_offset)
    quat = np.roll(rotation.as_quat(), 1)
    forward = rotation.apply([1., 0., 0.])
    pregrasp = position - 0.065 * forward
    steps = []
    if np.linalg.norm(context.observation.pose[:3] - pregrasp) > 0.27:
        steps.append(Step(np.r_[pregrasp - 0.175 * forward, quat, 1.], 0.48, tolerance=0.045))
    steps.extend((
        Step(np.r_[pregrasp, quat, 1.], 0.25),
        Step(np.r_[position, quat, 1.], 0.13, tolerance=0.016),
        Step(np.r_[position, quat, -1.], 0.13, tolerance=0.022, hold_seconds=0.38),
    ))
    return steps


def _pcd_header(size):
    return (
        "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {size}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {size}\nDATA binary\n"
    ).encode("ascii")


def register(registry, name, options, device, seed):
    adapter = Gpd(options)
    if adapter.trace_dir is not None:
        adapter.trace_dir.mkdir(parents=True, exist_ok=True)
    registry.register("grasp_pose", name, "Upstream GPD score-ordered grasps.", adapter.plan,
                      available=lambda args, ctx: not ctx.holding and has_target(args, ctx)
                      and args["target"] in ctx.target_observations)
