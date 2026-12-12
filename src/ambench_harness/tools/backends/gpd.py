"""Feed scene XYZ and masked samples to the upstream GPD detector."""

import os
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..contracts import ToolUnavailable
from ..gripper import CalibratedGripper
from .grasp import cloud_from_view, plan_ranked_grasps, register_grasp_backend, require_target_depth


def native_dimensions(hand):
    """GPD models two rectangular jaws projecting beyond the front of the palm."""
    boxes = hand.fingers_open
    width = float((boxes[:, 1, 1] - boxes[:, 0, 1]).max())
    depth = float(boxes[:, 1, 0].min() - max(hand.palm[1, 0], boxes[:, 0, 0].max()))
    if depth <= 0 or hand.aperture(1.) <= 0:
        raise ToolUnavailable("invalid_gpd_hand_geometry")
    return dict(finger_width=width, hand_outer_diameter=hand.aperture(1.) + 2*width,
                hand_depth=depth, hand_height=float(np.abs(boxes[:, :, 2]).max()),
                min_aperture=hand.aperture(-1.), max_aperture=hand.aperture(1.))


def configure_native(lines, cwd, directory, dimensions):
    """Override geometry only, preserving upstream init_bite and detector settings."""
    fields = {"finger_width", "hand_outer_diameter", "hand_depth", "hand_height"}
    original = next((v.split("#")[0].strip() for k, sep, v in (s.partition("=") for s in lines)
                     if sep and k.strip() == "hand_geometry_filename"), "0")
    source = lines if original == "0" else (cwd / original).read_text().splitlines()

    def override(text, values):
        remaining = values.copy()
        result = []
        for line in text:
            key = line.partition("=")[0].strip()
            if key in remaining:
                line = f"{key} = {remaining.pop(key)}"
            result.append(line)
        return result + [f"{k} = {v}" for k, v in remaining.items()]

    path = directory / "hand_geometry.cfg"
    path.write_text("\n".join(override(source, {k: v for k, v in dimensions.items() if k in fields})) + "\n")
    return override(lines, dict(hand_geometry_filename=path.resolve(),
                                min_aperture=dimensions["min_aperture"],
                                max_aperture=dimensions["max_aperture"]))


class Gpd:
    def __init__(self, options):
        self.hand_geometry = options.get("hand_geometry", "robot")
        if self.hand_geometry not in ("robot", "upstream"):
            raise ValueError("gpd.hand_geometry must be robot or upstream")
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
            foreground = (x0 <= cols) & (cols < x1) & (y0 <= rows) & (rows < y1)
        else:
            foreground = seen.mask[rows, cols]
        from ..self_filter import scene_keep
        keep = scene_keep(points, foreground, view, context, "gpd")
        foreground = require_target_depth(points, foreground, context)
        points = points[keep]
        started = monotonic()
        # GPD's public CloudSamples interface takes scene geometry and search
        # samples separately. Keep the background in the collision cloud.
        context.diagnostics["gpd_sampling"] = "upstream_explicit_samples"
        hand = context.gripper
        calibrated = isinstance(hand, CalibratedGripper) and hand.band is not None
        robot = calibrated and getattr(self, "hand_geometry", "robot") == "robot"
        dimensions = native_dimensions(hand) if robot else None
        raw = self.detect(points, foreground, dimensions)
        # The C++ exporter returns the distal tip, not our legacy tip reference.
        delta = float(hand.front - hand.tip_offset[0]) if robot else 0.
        context.diagnostics.update(gpd_hand_geometry=dimensions or "upstream",
                                   gpd_tip_to_reference_m=-delta)
        if robot and len(raw):
            raw = raw.copy()
            raw[:, :3] -= delta * raw[:, 3:12].reshape(-1, 3, 3)[:, :, 0]
        return plan_ranked_grasps(raw, view, context, landmark.camera, "gpd", monotonic() - started,
                                  target_mask=seen.mask)

    def detect(self, points, samples, dimensions=None):
        with TemporaryDirectory(prefix="ambench-gpd-", dir=self.trace_dir) as temporary:
            directory = Path(temporary)
            cloud = directory / "image.pcd"
            selected = directory / "samples.xyz"
            candidates = directory / "grasps.csv"
            config = directory / "headless.cfg"
            cloud.write_bytes(_pcd_header(len(points)) + np.asarray(points, dtype="<f4").tobytes())
            np.savetxt(selected, samples, fmt="%.8f")
            lines = self.config.read_text().splitlines()
            if dimensions is not None:
                lines = configure_native(lines, self.cwd, directory, dimensions)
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
                if dimensions is not None:
                    copyfile(directory / "hand_geometry.cfg", report / "hand_geometry.cfg")
                copyfile(candidates, report / candidates.name)
                (report / "gpd.log").write_text(result.stdout + result.stderr)
            if candidates.stat().st_size == 0:
                return np.empty((0, 14))
            return np.loadtxt(candidates, delimiter=",", ndmin=2)


def _pcd_header(size):
    return (
        "VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {size}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {size}\nDATA binary\n"
    ).encode("ascii")


def register(registry, name, options, device, seed):
    adapter = Gpd(options)
    if adapter.trace_dir is not None:
        adapter.trace_dir.mkdir(parents=True, exist_ok=True)
    register_grasp_backend(registry, name, "Upstream GPD score-ordered grasps.", adapter.plan)
