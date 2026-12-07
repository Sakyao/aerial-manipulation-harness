"""Estimate metric depth from a selected RGB camera."""

from pathlib import Path


class MetricDepth:
    def __init__(self, checkpoint, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device
        checkpoint = Path(checkpoint)
        self.processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
        if getattr(self.model.config, "depth_estimation_type", None) != "metric":
            raise ValueError("Wrist RGB evaluation requires a metric depth checkpoint")
        self.frames = {}

    def __call__(self, rgb, frame):
        camera, identity = frame
        last = self.frames.get(camera)
        if last is None or identity != last[0]:
            with self.torch.inference_mode():
                pixels = self.processor(images=rgb, return_tensors="pt").pixel_values.to(self.device)
                prediction = self.model(pixel_values=pixels).predicted_depth
                depth = self.torch.nn.functional.interpolate(
                    prediction[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=False,
                )[0, 0]
            last = (identity, depth.float().cpu().numpy())
            self.frames[camera] = last
        return last[1]
