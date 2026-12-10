"""GR-ConvNet v2 inference and projection from the author's Baxter demo."""

from functools import partial
from pathlib import Path
import sys

import numpy as np

from .depth_grasp import candidate, load_upstream_module, register_depth_backend

_INPUT_SIZE = 224
_BAXTER_DEMO_Z_OFFSET_M = 0.04


def official_candidates(view, foreground, valid, *, network, device, image_type, post_process, detect_grasps):
    import torch

    height, width = view.depth.shape
    if min(height, width) < _INPUT_SIZE:
        return []
    row0, col0 = (height - _INPUT_SIZE) // 2, (width - _INPUT_SIZE) // 2
    end = (row0 + _INPUT_SIZE, col0 + _INPUT_SIZE)
    start = (row0, col0)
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
    if not grasps:
        return []
    grasp = grasps[0]
    row, col = grasp.center
    # The author's demo picks the top candidate; do not substitute another
    # candidate if it belongs to a different benchmark target.
    if not foreground[row0 + row, col0 + col]:
        return []
    surface = float(view.depth[row0 + row, col0 + col])
    z = surface - _BAXTER_DEMO_Z_OFFSET_M
    if z <= 0:
        return []
    fx, fy = view.intrinsic[0, 0], view.intrinsic[1, 1]
    width_m = widths[row, col] * surface * np.hypot(np.cos(grasp.angle) / fx, np.sin(grasp.angle) / fy)
    return [candidate(view, row0 + row, col0 + col, grasp.angle, width_m, quality[row, col],
                      projection_depth=z)]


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
    generate = partial(official_candidates, network=network, device=device, image_type=image.Image,
                       post_process=post.post_process_output, detect_grasps=grasp.detect_grasps)
    # The Baxter demo passes XYZ and yaw to its executor and does not gate on predicted width.
    register_depth_backend(registry, name, "Author GR-ConvNet v2 Baxter grasp inference.", generate,
                           predicts_width=False)
