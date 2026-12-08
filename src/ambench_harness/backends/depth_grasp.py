"""Targeted depth-image grasp baselines with the same execution as GPD."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import ndimage

from ..tools import ToolUnavailable
from ..tools._native import has_target
from .grasp import plan_ranked_grasps

_IMAGE_SIZE = 300
# The depth models predict an in-plane grasp. Its approach is along the camera ray axis.
_APPROACH = np.array([0., 0., 1.])


class DepthGrasp:
    def __init__(self, name, options, device):
        self.name = name
        self.network = None
        self.device = device
        if name == "ggcnn":
            import torch

            root = Path(options["cwd"])
            checkpoint = Path(options["checkpoint"])
            source = root / "models" / "ggcnn.py"
            if not source.is_file() or not checkpoint.is_file():
                raise RuntimeError("GG-CNN requires the upstream source and Cornell state dictionary")
            spec = spec_from_file_location("upstream_ggcnn", source)
            model = module_from_spec(spec)
            spec.loader.exec_module(model)
            self.network = model.GGCNN().to(device)
            self.network.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
            self.network.eval()

    def plan(self, args, context):
        target = args["target"]
        reading = context.target_observations[target]
        landmark = context.landmarks[target]
        started = monotonic()
        depth = reading.view.depth
        foreground = np.zeros(depth.shape, dtype=bool)
        if reading.mask is None:
            x0, y0, x1, y1 = landmark.box
            foreground[y0:y1, x0:x1] = True
        else:
            foreground = reading.mask.astype(bool)
        valid = np.isfinite(depth) & (depth > 0)
        foreground &= valid
        context.diagnostics.update(operation_point_mode="direct_grasp_pose",
                                   scene_points=int(valid.sum()), target_depth_samples=int(foreground.sum()))
        if not foreground.any():
            raise ToolUnavailable("no_target_depth")
        if self.network is None:
            candidates = self.geometry(reading.view, foreground)
        else:
            candidates = self.ggcnn(reading.view, foreground, valid)
        return plan_ranked_grasps(candidates, reading.view, context, landmark.camera,
                                  self.name, monotonic() - started)

    @staticmethod
    def geometry(view, foreground):
        rows, cols = np.nonzero(foreground)
        if len(rows) < 3:
            return []
        pixels = np.c_[cols, rows]
        centre = np.median(pixels, axis=0)
        index = np.argmin(np.sum((pixels - centre) ** 2, axis=1))
        col, row = pixels[index]
        z = view.depth[row, col]
        fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
        plane = pixels / [fx, fy] * z
        _, _, directions = np.linalg.svd(plane - plane.mean(axis=0), full_matrices=False)
        closing = directions[-1]
        extent = np.percentile(plane @ closing, [2, 98])
        angle = np.arctan2(-closing[1] * fy, closing[0] * fx)
        return [candidate(view, row, col, angle, extent[1] - extent[0], 1.)]

    def ggcnn(self, view, foreground, valid):
        import torch

        rows, cols = np.nonzero(foreground)
        # Keep the same square 300px input as the Cornell checkpoint, centred on the target.
        size = min(_IMAGE_SIZE, *view.depth.shape)
        row0 = int(np.clip(np.median(rows) - size // 2, 0, view.depth.shape[0] - size))
        col0 = int(np.clip(np.median(cols) - size // 2, 0, view.depth.shape[1] - size))
        crop = np.s_[row0:row0 + size, col0:col0 + size]
        measured = valid[crop]
        patch = view.depth[crop]
        if not measured.all():
            nearest = ndimage.distance_transform_edt(~measured, return_distances=False, return_indices=True)
            patch = patch[tuple(nearest)]
        scale = _IMAGE_SIZE / size
        if size != _IMAGE_SIZE:
            patch = ndimage.zoom(patch, scale, order=1)
        patch = np.clip(patch - patch.mean(), -1, 1).astype(np.float32)
        with torch.inference_mode():
            quality, cos, sin, widths = [
                array[0, 0].cpu().numpy()
                for array in self.network(torch.from_numpy(patch).to(self.device)[None, None])
            ]
        quality = ndimage.gaussian_filter(quality, 2)
        angles = ndimage.gaussian_filter(np.arctan2(sin, cos) / 2, 2)
        widths = ndimage.gaussian_filter(widths * 150., 1)
        inside = (rows >= row0) & (rows < row0 + size) & (cols >= col0) & (cols < col0 + size)
        mask = np.zeros_like(quality, dtype=bool)
        r = np.rint((rows[inside] - row0) * scale).astype(int)
        c = np.rint((cols[inside] - col0) * scale).astype(int)
        mask[r, c] = True
        peaks = mask & (quality >= 0.2) & (quality == ndimage.maximum_filter(quality, size=11))
        r, c = np.nonzero(peaks)
        poses = []
        fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
        for i in np.argsort(-quality[r, c], kind="stable")[:10]:
            rr, cc = r[i], c[i]
            row = row0 + int(round(rr / scale))
            col = col0 + int(round(cc / scale))
            if not foreground[row, col]:
                continue
            angle = angles[rr, cc]
            meters_per_pixel = view.depth[row, col] * np.hypot(np.cos(angle) / fx, np.sin(angle) / fy)
            width = widths[rr, cc] * meters_per_pixel / scale
            poses.append(candidate(view, row, col, angle, width, quality[rr, cc]))
        return poses


def candidate(view, row, col, angle, width, score):
    fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
    z = float(view.depth[row, col])
    point = np.array([(col - view.intrinsic[0, 2]) * z / fx,
                      (row - view.intrinsic[1, 2]) * z / fy, z])
    # The depth sample is on the visible surface. One fixed approach inset is shared
    # by the two planar baselines so that the jaws reach below that surface.
    point += 0.015 * _APPROACH
    closing = np.array([np.cos(angle) / fx, -np.sin(angle) / fy, 0.])
    closing /= np.linalg.norm(closing)
    rotation = np.column_stack((_APPROACH, closing, np.cross(_APPROACH, closing)))
    return np.r_[point, rotation.ravel(), score, width]


def register(registry, name, options, device, seed):
    backend = DepthGrasp(name, options, device)
    description = "Author GG-CNN depth checkpoint." if name == "ggcnn" else "Geometry from target RGB-D."
    registry.register("grasp_pose", name, description, backend.plan,
                      available=lambda args, ctx: not ctx.holding and has_target(args, ctx)
                      and args["target"] in ctx.target_observations)
