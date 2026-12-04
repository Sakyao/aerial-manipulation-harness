"""RGB-D measurements and target observations for active grasping."""

from dataclasses import dataclass, replace
import re

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation


OPTICAL = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
# The bundled robot USD has two consecutive +1 cm transforms (link4 -> ee -> ee_tool).
WRIST_PARENT_TOOL_OFFSET = 0.020
COLORS = {
    "red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1],
    "yellow": [1, 1, 0], "orange": [1, 0.50, 0], "purple": [0.65, 0, 1],
}


def from_wxyz(quat):
    return Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])


def camera_pose(position, quat, offset, rotation):
    parent = from_wxyz(quat)
    return np.asarray(position) + parent.apply(offset), parent * Rotation.from_quat(rotation) * OPTICAL


def array_from_sim(value):
    return getattr(value, "torch", value).detach().cpu().numpy()


@dataclass
class Frame:
    name: str
    rgb: np.ndarray
    depth: np.ndarray
    origin: np.ndarray
    rotation: Rotation
    intrinsics: np.ndarray

    def project(self, points):
        optical = self.rotation.inv().apply(points - self.origin)
        z = optical[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = optical[:, :2] / z[:, None]
        k = self.intrinsics
        return xy * [k[0, 0], k[1, 1]] + k[:2, 2], z

    def backproject(self, rows, cols, depth):
        k = self.intrinsics
        xyz = np.column_stack(((cols - k[0, 2]) * depth / k[0, 0],
                               (rows - k[1, 2]) * depth / k[1, 1], depth))
        return self.origin + self.rotation.apply(xyz)

    def points(self, stride):
        rows, cols = np.mgrid[:self.depth.shape[0]:stride, :self.depth.shape[1]:stride]
        depth = self.depth[rows, cols]
        ok = np.isfinite(depth) & (depth > 0.09) & (depth < 5.0)
        return self.backproject(rows[ok], cols[ok], depth[ok])


def read_frames(scene, robot, camera, wrist_offset=None):
    base_pos, base_quat = robot.getBasePose()
    tool_offset = WRIST_PARENT_TOOL_OFFSET if wrist_offset is None else robot.kin.toolOffset
    ee, ee_quat, _ = robot.getEEPose(toolOffset=tool_offset)
    for name, position, quat, offset, mount in (
        ("front", base_pos, base_quat, camera.frontOffset, camera.frontRot),
        ("wrist", ee, ee_quat, camera.wristOffset if wrist_offset is None else wrist_offset, camera.wristRot),
    ):
        data = scene[name].data
        rgb = array_from_sim(data.output["rgb"] if "rgb" in data.output else data.output["rgba"])[0, ..., :3]
        if rgb.dtype != np.uint8:
            rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
        # Isaac Lab 3.0 publishes the z-depth under "distance_to_image_plane"; "depth" is the
        # key AMG's own scene used. Both are along the optical axis, which is what the pinhole
        # back-projection below expects.
        depth_key = "depth" if "depth" in data.output else "distance_to_image_plane"
        depth = array_from_sim(data.output[depth_key])[0]
        if depth.ndim == 3:
            depth = depth[..., 0]
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"{name} RGB and depth are not aligned")
        if not hasattr(data, "intrinsic_matrices"):
            focal = getattr(camera, name + "FocalLength") / camera.aperture * rgb.shape[1]
            k = np.array([[focal, 0, rgb.shape[1] / 2], [0, focal, rgb.shape[0] / 2], [0, 0, 1]])
        else:
            k = array_from_sim(data.intrinsic_matrices)[0]
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError(f"{name} has invalid camera intrinsics")
        origin, rotation = camera_pose(position, quat, offset, mount)
        yield Frame(name, rgb.copy(order="C"), depth.copy(order="C"), origin, rotation, k.copy())


def outside_robot(points, spheres, margin=0.010):
    empty = np.ones(len(points), dtype=bool)
    for sphere in spheres:
        empty &= np.sum((points - sphere[:3]) ** 2, axis=1) > (sphere[3] + margin) ** 2
    return empty


def color_pixels(rgb, description):
    words = set(re.findall(r"[a-z]+", description.lower()))
    color = next((key for key in COLORS if key in words), None)
    if color is None:
        return None
    pixels = rgb.astype(float) / 255.0
    low = pixels.min(axis=-1, keepdims=True)
    chroma = pixels - low
    chroma /= np.maximum(chroma.max(axis=-1, keepdims=True), 1e-6)
    return (np.linalg.norm(chroma - COLORS[color], axis=-1) < 0.57) & (
        (pixels.max(axis=-1) - low[..., 0]) > 0.10
    )


@dataclass
class Observation:
    center: np.ndarray
    height: float
    width: float
    origin: np.ndarray
    camera: str
    box: tuple
    crop: np.ndarray
    pixels: int
    foreground: np.ndarray | None = None
    foreground_box: tuple | None = None


@dataclass(frozen=True)
class TargetDepth:
    in_frame: float = 0.0
    projected: int = 0
    matched: int = 0
    robot_blocked: int = 0
    other_blocked: int = 0
    inconsistent: int = 0
    shift: np.ndarray | None = None
    surface: np.ndarray | None = None

    @property
    def target_absent(self):
        return (self.in_frame >= 0.70 and self.projected >= 12
                and self.inconsistent >= 0.65 * self.projected)

    @property
    def self_occluded(self):
        return (self.in_frame >= 0.80 and self.projected >= 8
                and self.robot_blocked >= 0.60 * self.projected
                and self.other_blocked + self.inconsistent <= 0.15 * self.projected)


def measure_target_depth(frame, observation, description, spheres):
    """Compare today's RGB-D with the previously verified target surface."""
    points = observation.foreground
    if frame is None or points is None or len(points) < 8:
        return TargetDepth()
    uv, expected_depth = frame.project(points)
    h, w = frame.depth.shape
    inside = ((expected_depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1)
              & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1))
    in_frame = float(inside.mean())
    pixels, inverse = np.unique(np.rint(uv[inside]).astype(int), axis=0, return_inverse=True)
    projected = len(pixels)
    if projected < 8:
        return TargetDepth(in_frame=in_frame, projected=projected)
    # Several old surface samples can project onto a single pixel. Compare the
    # nearest expected surface along that ray and count the pixel just once.
    expected = np.full(projected, np.inf)
    np.minimum.at(expected, inverse, expected_depth[inside])
    cols, rows = pixels.T
    depth = frame.depth[rows, cols]
    valid = np.isfinite(depth) & (depth > 0.07) & (depth < 5.0)
    rows, cols, depth, expected = rows[valid], cols[valid], depth[valid], expected[valid]
    hits = frame.backproject(rows, cols, depth)
    scene = outside_robot(hits, spheres)
    delta = depth - expected
    closer = delta < -0.030
    close = scene & (np.abs(delta) <= 0.020)
    inconsistent = scene & (delta > 0.030)
    colors = frame.rgb[rows, cols]
    color = color_pixels(colors, description)
    if color is not None:
        # Dark or desaturated pixels alone do not disprove a color match.
        inconsistent |= close & ~color & (np.ptp(colors, axis=1) >= 30)
        close &= color

    matched = int(close.sum())
    other_blocked = int((scene & closer).sum())
    conflicts = int(inconsistent.sum())
    result = TargetDepth(in_frame=in_frame, projected=projected, matched=matched,
                         robot_blocked=int((~scene & closer).sum()), other_blocked=other_blocked,
                         inconsistent=conflicts)
    if (matched < max(8, 0.20 * projected) or other_blocked + conflicts > 0.25 * projected
            or min(np.ptp(rows[close]), np.ptp(cols[close])) < 2):
        return result

    # A partly visible patch constrains depth locally. Keep the verified extent
    # and bound the correction rather than estimating a new center from a sliver.
    surface = hits[close]
    anchors = frame.backproject(rows[close], cols[close], expected[close])
    shift = np.median(surface - anchors, axis=0)
    length = np.linalg.norm(shift)
    if length > 0.012:
        shift *= 0.012 / length
    return replace(result, shift=shift, surface=surface)


def candidate_from_box(frame, box, description, spheres=(), diagnostic=None,
                       width_range=(0.013, 0.105), height_range=(0.016, 0.22)):
    """Recover a surface patch and estimate an upright object's center from its visible extent."""
    def reject(reason, **values):
        if diagnostic is not None:
            diagnostic.update(reason=reason, **values)
        return None

    h, w = frame.depth.shape
    x0, y0, x1, y1 = np.round(box).astype(int)
    if not (0 <= x0 < x1 < w and 0 <= y0 < y1 < h) or min(x1 - x0, y1 - y0) < 5:
        return reject("invalid_box")
    crop = frame.rgb[y0:y1 + 1, x0:x1 + 1]
    depth = frame.depth[y0:y1 + 1, x0:x1 + 1]
    color = color_pixels(crop, description)
    if color is not None:
        components, count = label(color)
        counts = np.bincount(components.ravel(), minlength=count + 1)
        counts[0] = 0
        component = int(counts.argmax())
        if counts[component] < max(12, 0.07 * depth.size):
            return reject("insufficient_color", pixels=int(counts[component]))
        valid = components == component
    else:
        valid = np.zeros_like(depth, dtype=bool)
        # The center subsection reduces background in a box without a color cue.
        dy, dx = np.maximum(np.asarray(depth.shape) // 5, 1)
        valid[dy:-dy, dx:-dx] = True
    valid &= np.isfinite(depth) & (depth > 0.17) & (depth < 4.0)
    if valid.sum() < 8:
        return reject("insufficient_depth", pixels=int(valid.sum()))
    # Keep the dominant depth surface, with a band wide enough for curved containers.
    values = depth[valid]
    bins = np.floor(values / 0.025).astype(int)
    mode = (int(np.bincount(bins).argmax()) + 0.5) * 0.025
    valid &= np.abs(depth - mode) < 0.045
    rows, cols = np.nonzero(valid)
    points = frame.backproject(rows + y0, cols + x0, depth[rows, cols])
    keep = outside_robot(points, spheres)
    points = points[keep]
    rows, cols = rows[keep], cols[keep]
    if len(points) < 8:
        return reject("insufficient_foreground_depth", pixels=len(points))
    surface = np.median(points, axis=0)
    viewing = surface[:2] - frame.origin[:2]
    horizontal_distance = np.linalg.norm(viewing)
    if horizontal_distance < 0.08:
        return reject("target_too_close")
    viewing /= horizontal_distance
    side = np.array([-viewing[1], viewing[0]])
    lo, hi = np.quantile(points[:, :2] @ side, [0.04, 0.96])
    if color is None:
        # Use the full detected box for the width prior, rather than only the inner depth crop.
        side_center = (lo + hi) / 2
        half_width = 0.5 * (x1 - x0) * mode / frame.intrinsics[0, 0]
        lo, hi = side_center - half_width, side_center + half_width
    width = float(hi - lo)
    # The priors describe a graspable object. A receptacle is neither: callers that look
    # for one pass their own ranges instead of being rejected for being the wrong size.
    if not width_range[0] < width < width_range[1]:
        return reject("invalid_width", width_m=width)
    height_lo, height_hi = np.quantile(points[:, 2], [0.04, 0.96])
    height = float(height_hi - height_lo)
    if color is None:
        height = max(height, (y1 - y0) * mode / frame.intrinsics[1, 1] * 0.8)
    if not height_range[0] < height < height_range[1]:
        return reject("invalid_height", height_m=height)
    center = np.r_[surface[:2] + viewing * (0.50 * width), (height_lo + height_hi) / 2]
    center[:2] += side * ((lo + hi) / 2 - center[:2] @ side)
    ty0, ty1 = y0 + int(rows.min()), y0 + int(rows.max())
    tx0, tx1 = x0 + int(cols.min()), x0 + int(cols.max())
    if color is not None and np.ptp(rows) >= 8 and np.ptp(cols) >= 4:
        crop = frame.rgb[max(0, ty0 - 1):ty1 + 2, max(0, tx0 - 1):tx1 + 2]
    return Observation(center, height, width, frame.origin.copy(), frame.name, tuple(box), crop.copy(),
                       len(points), points, (tx0, ty0, tx1, ty1))
