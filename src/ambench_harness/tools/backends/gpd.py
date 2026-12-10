"""Feed scene XYZ and masked samples to the upstream GPD detector."""

import os
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..contracts import ToolUnavailable
from .grasp import cloud_from_view, plan_ranked_grasps, register_grasp_backend, require_target_depth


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
            foreground = (x0 <= cols) & (cols < x1) & (y0 <= rows) & (rows < y1)
        else:
            foreground = seen.mask[rows, cols]
        foreground = require_target_depth(points, foreground, context)
        started = monotonic()
        # GPD's public CloudSamples interface takes scene geometry and search
        # samples separately. Keep the background in the collision cloud.
        context.diagnostics["gpd_sampling"] = "upstream_explicit_samples"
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
