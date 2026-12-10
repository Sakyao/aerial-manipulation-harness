"""Square crop geometry and diagnostic images for planar grasp inference."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

PLANAR_BACKENDS = ("ggcnn", "grconvnet_v2")
CROP_MODES = ("image_center", "target_center")
DEFAULT_CROP_MODE = "target_center"


def crop_mode(options):
    mode = options.get("crop_mode", DEFAULT_CROP_MODE)
    if mode not in CROP_MODES:
        raise ValueError(f"crop_mode must be one of {', '.join(CROP_MODES)}")
    return mode


@dataclass(frozen=True)
class CropWindow:
    row: int
    col: int
    size: int
    input_size: int
    target_center: tuple[float, float] | None

    @classmethod
    def create(cls, target, size, input_size, mode):
        height, width = target.shape
        if not 0 < size <= min(height, width):
            raise ValueError("Crop must fit entirely inside the input image")
        rows, cols = np.nonzero(target)
        center = (float(rows.mean()), float(cols.mean())) if rows.size else None
        row, col = (height - size) // 2, (width - size) // 2
        if mode == "target_center":
            if center is None:
                raise ValueError("target_center requires a nonempty target mask")
            half = (size - 1) / 2
            row = int(np.clip(np.floor(center[0] - half + .5), 0, height - size))
            col = int(np.clip(np.floor(center[1] - half + .5), 0, width - size))
        return cls(row, col, size, input_size, center)

    @property
    def region(self):
        return np.s_[self.row:self.row + self.size, self.col:self.col + self.size]

    @property
    def scale(self):
        return self.size / self.input_size

    def source_pixel(self, row, col):
        # OpenCV's bilinear resize aligns pixel centres, with an isotropic scale.
        offset = np.floor((np.asarray([row, col]) + .5) * self.scale).astype(int)
        np.clip(offset, 0, self.size - 1, out=offset)
        return self.row + int(offset[0]), self.col + int(offset[1])

    def input_mask(self, mask):
        source = np.floor((np.arange(self.input_size) + .5) * self.scale).astype(int)
        return mask[np.ix_(self.row + source, self.col + source)]

    def metadata(self):
        return {
            "crop_xyxy": [self.col, self.row, self.col + self.size, self.row + self.size],
            "target_center_rc": self.target_center,
            "input_size": self.input_size,
            "source_pixels_per_input_pixel": self.scale,
        }


def record_prediction(view, target, window, diagnostics, output, network_input, quality, angle, widths,
                      first=None):
    """Record the author's first choice whether or not target validation passes."""
    diagnostics.update(window.metadata(), first_candidate=first is not None, first_target_owned=False)
    if first is not None:
        row, col = first
        source_row, source_col = window.source_pixel(row, col)
        width = widths[row, col]
        yaw = angle[row, col]
        diagnostics.update(
            first_network_rc=[int(row), int(col)], first_image_rc=[source_row, source_col],
            first_target_owned=bool(target[source_row, source_col]),
            predicted_width_network_px=float(width) if np.isfinite(width) else None,
            predicted_width_image_px=float(width * window.scale) if np.isfinite(width) else None,
            angle_rad=float(yaw) if np.isfinite(yaw) else None,
        )
    if output is not None:
        diagnostics["artifacts"] = _write_artifacts(
            view, target, window, Path(output), network_input, quality, angle, widths, first)


def _write_artifacts(view, target, window, output, network_input, quality, angle, widths, first):
    from PIL import Image, ImageDraw

    parent = output / "grasp_crops"
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="crop-", dir=parent))
    rgb = Image.fromarray(view.rgb[..., :3].astype(np.uint8))
    mask = Image.fromarray(target.astype(np.uint8) * 255)
    roi = tuple(window.metadata()["crop_xyxy"])
    rgb.save(directory / "original_rgb.png")
    mask.save(directory / "target_mask.png")
    rgb.crop(roi).save(directory / "crop_rgb.png")
    mask.crop(roi).save(directory / "crop_mask.png")
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((roi[0], roi[1], roi[2] - 1, roi[3] - 1), outline="yellow", width=2)
    if window.target_center is not None:
        y, x = window.target_center
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="cyan")
    if first is not None:
        row, col = first
        y, x = window.source_pixel(row, col)
        yaw = angle[row, col]
        span = widths[row, col] * window.scale
        if np.isfinite([span, yaw]).all() and span > 0:
            long = np.array([np.cos(yaw), -np.sin(yaw)]) * span / 2
            short = np.array([-long[1], long[0]]) / 2
            corners = [tuple(np.array([x, y]) + a * long + b * short)
                       for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            color = "lime" if target[y, x] else "red"
            draw.line([*corners, corners[0]], fill=color, width=2)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    overlay.save(directory / "crop_and_first_grasp.png")
    _preview(view.depth[window.region]).save(directory / "crop_depth.png")
    _preview(network_input[0]).save(directory / "network_depth.png")
    _preview(quality).save(directory / "quality.png")
    network_mask = window.input_mask(target)
    Image.fromarray(network_mask.astype(np.uint8) * 255).save(directory / "network_mask.png")
    if network_input.shape[0] == 4:
        _preview(network_input[1:].transpose(1, 2, 0)).save(directory / "network_rgb.png")
    np.savez_compressed(directory / "network_arrays.npz",
                        original_depth_m=view.depth, intrinsics=view.intrinsic,
                        crop_depth_m=view.depth[window.region], network_mask=network_mask,
                        network_input=network_input, quality=quality, angle_rad=angle,
                        width_network_px=widths)
    return str(directory.relative_to(output))


def _preview(values):
    from PIL import Image

    finite = np.isfinite(values)
    pixels = np.zeros(values.shape, dtype=np.uint8)
    if finite.any():
        low, high = values[finite].min(), values[finite].max()
        if high > low:
            pixels[finite] = ((values[finite] - low) / (high - low) * 255).astype(np.uint8)
    return Image.fromarray(pixels)
