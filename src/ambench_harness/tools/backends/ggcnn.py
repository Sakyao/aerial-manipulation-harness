"""GG-CNN Cornell PyTorch weights with the author's Kinova open-loop perception."""

from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .depth_grasp import load_upstream_module, planar_candidate, register_depth_backend
from .planar_crop import CropWindow, crop_mode as resolve_crop_mode, record_prediction

_INPUT_SIZE = 300


def official_candidates(view, target, valid, *, network, device, crop_mode, diagnostics, trace_dir=None):
    import cv2
    import torch

    # The Kinova demo crops 400 pixels from a 480-pixel short side. Preserve
    # that coverage with a different RGB-D resolution and map back to its K.
    height, width = view.depth.shape
    crop_size = round(min(height, width) * (400 / 480))
    window = CropWindow.create(target, crop_size, _INPUT_SIZE, crop_mode)
    region = window.region
    diagnostics.update(window.metadata())
    if not valid[region].any():
        return []
    depth = np.where(valid[region], view.depth[region], np.nan).astype(np.float32)
    depth = cv2.resize(depth, (_INPUT_SIZE, _INPUT_SIZE))
    missing = ~np.isfinite(depth)
    depth[missing] = 0
    depth = cv2.copyMakeBorder(depth, 1, 1, 1, 1, cv2.BORDER_DEFAULT)
    scale = depth.max()
    if scale <= 0:
        return []
    depth = cv2.inpaint(depth / scale, (depth == 0).astype(np.uint8), 1, cv2.INPAINT_NS)[1:-1, 1:-1] * scale
    network_depth = np.clip(depth - depth.mean(), -1., 1.)
    with torch.inference_mode():
        quality, cos, sin, widths = (
            plane[0, 0].cpu().numpy()
            for plane in network(torch.from_numpy(network_depth[None, None]).to(device))
        )
    quality[missing] = 0
    quality = gaussian_filter(quality, 5.)
    angle = gaussian_filter(np.arctan2(sin, cos) / 2, 2.)
    row, col = np.unravel_index(quality.argmax(), quality.shape)
    # ALWAYS_MAX=True is the author's open-loop selection.
    first = row, col
    widths_px = widths * 150.
    record_prediction(view, target, window, diagnostics, trace_dir,
                      network_depth[None], quality, angle, widths_px, first)
    return planar_candidate(view, target, valid, window, first, angle[first],
                            widths_px[first], quality[first], diagnostics)


def register(registry, name, options, device, seed):
    import torch

    root = Path(options["cwd"])
    checkpoint = Path(options["checkpoint"])
    source = root / "models" / "ggcnn.py"
    if not source.is_file() or not checkpoint.is_file():
        raise RuntimeError("GG-CNN requires the upstream source and Cornell state dictionary")
    model = load_upstream_module(source, "upstream_ggcnn")
    network = model.GGCNN().to(device)
    network.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    network.eval()

    generate = partial(official_candidates, network=network, device=device)
    register_depth_backend(registry, name, "Author GG-CNN Kinova open-loop grasp inference.", generate,
                           predicts_width=False, preshape=True,
                           crop_mode=resolve_crop_mode(options), trace_dir=options.get("_crop_trace_dir"))
