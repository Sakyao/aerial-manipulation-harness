"""GR-ConvNet v2 inference and projection from the author's Baxter demo."""

from functools import partial
from pathlib import Path
import sys

import numpy as np

from .depth_grasp import load_upstream_module, planar_candidate, register_depth_backend
from .planar_crop import CropWindow, crop_mode as resolve_crop_mode, record_prediction

_INPUT_SIZE = 224
_BAXTER_DEMO_Z_OFFSET_M = 0.04


def projection_depth_mode(options):
    mode = options.get("projection_depth", "surface")
    if mode not in ("surface", "baxter"):
        raise ValueError("grconvnet_v2.projection_depth must be surface or baxter")
    return mode


def official_candidates(view, target, valid, *, network, device, image_type, post_process, detect_grasps,
                        crop_mode, diagnostics, trace_dir=None, projection_depth_offset=0.):
    import torch

    height, width = view.depth.shape
    if min(height, width) < _INPUT_SIZE:
        return []
    window = CropWindow.create(target, _INPUT_SIZE, _INPUT_SIZE, crop_mode)
    start = (window.row, window.col)
    end = (window.row + window.size, window.col + window.size)
    # The author's RealSense driver has already scaled depth to metres.
    depth_m = np.where(valid, view.depth, 0).astype(np.float32)
    depth = image_type(depth_m[..., None])
    rgb = image_type(view.rgb)
    for image in (depth, rgb):
        image.crop(top_left=start, bottom_right=end)
        image.normalise()
    channels = np.concatenate((depth.img, rgb.img), axis=-1).transpose(2, 0, 1)
    with torch.inference_mode():
        prediction = network.predict(torch.from_numpy(channels[None]).to(device))
        quality, angle, widths = post_process(*(prediction[key] for key in ("pos", "cos", "sin", "width")))
    grasps = detect_grasps(quality, angle, widths)
    first = tuple(grasps[0].center) if grasps else None
    record_prediction(view, target, window, diagnostics, trace_dir, channels, quality, angle, widths, first)
    if first is None:
        diagnostics["rejected"] = "no_first_candidate"
        return []
    # Keep the author's selected candidate, without trying non-first grasps.
    return planar_candidate(view, target, valid, window, first, grasps[0].angle, widths[first],
                            quality[first], diagnostics, depth_offset=projection_depth_offset)


def register(registry, name, options, device, seed):
    import torch

    root = Path(options["cwd"])
    checkpoint = Path(options["checkpoint"])
    if not (root / "inference" / "models" / "grconvnet3.py").is_file() or not checkpoint.is_file():
        raise RuntimeError("GR-ConvNet v2 requires the author's source and converted Cornell weights")
    sys.path.insert(0, str(root))
    try:
        from inference.models.grconvnet3 import GenerativeResnet
    finally:
        sys.path.remove(str(root))
    network = GenerativeResnet(input_channels=4, channel_size=32).to(device)
    network.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    network.eval()

    image = load_upstream_module(root / "utils/dataset_processing/image.py", "grconvnet_upstream_image")
    grasp = load_upstream_module(root / "utils/dataset_processing/grasp.py", "grconvnet_upstream_grasp")
    post = load_upstream_module(root / "inference/post_process.py", "grconvnet_upstream_post")
    depth_mode = projection_depth_mode(options)
    depth_offset = _BAXTER_DEMO_Z_OFFSET_M if depth_mode == "baxter" else 0.
    generate = partial(official_candidates, projection_depth_offset=depth_offset, network=network, device=device, image_type=image.Image,
                       post_process=post.post_process_output, detect_grasps=grasp.detect_grasps)
    # The Baxter demo passes XYZ and yaw to its executor and does not gate on predicted width.
    register_depth_backend(registry, name, "Author GR-ConvNet v2 Baxter grasp inference.", generate,
                           predicts_width=False, crop_mode=resolve_crop_mode(options),
                           trace_dir=options.get("_crop_trace_dir"))
