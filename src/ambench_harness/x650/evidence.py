"""Free-space evidence from calibrated X650 wrist images of a stationary target."""
import numpy as np
from scipy.spatial import cKDTree

from ..tools.backends.geometry_search import CLEARANCE_M, MIN_SIDE_PIXELS, SEARCH_STEP_M


def validate_outline(sample, profile, anchor, axes, hand):
    """A clipped corner is tolerable only with four measured, interior face edges."""
    if not sample.clipped:
        return None
    if profile not in ("lid", "flat"):
        raise ValueError("geometry_search_unknown: clipped curved target")
    local = (sample.points - anchor) @ axes
    rows, cols = sample.pixels
    h, w = sample.view.depth.shape
    border = np.minimum.reduce([rows, cols, h-1-rows, w-1-cols])
    # The clipped boundary must not run across the actual closing region.
    half_pad = np.abs(hand.fingers_open[:, :, 2]).max()
    if np.any((border == 0) & (np.abs(local[:, 2]) <= half_pad + CLEARANCE_M)):
        raise ValueError("geometry_search_unknown: clipped closing region")
    face = np.abs(local[:, 0]) <= (SEARCH_STEP_M if profile == "lid" else CLEARANCE_M)
    if not np.any(face):
        raise ValueError("geometry_search_unknown: clipped face")
    counts = []
    for axis in (1, 2):
        for side in (-1, 1):
            values = side * local[:, axis]
            measured = face & (border >= 2) & (values >= values[face].max() - CLEARANCE_M)
            tangent = local[measured, 3-axis]
            if len(tangent) < MIN_SIDE_PIXELS or np.ptp(tangent) < SEARCH_STEP_M:
                raise ValueError("geometry_search_unknown: clipped extent needs another view")
            # A diagonal cut can leave four extrema but bias the estimated
            # yaw. Both closing edges must span the actual finger width.
            if axis == 1 and (tangent.min() > -half_pad or tangent.max() < half_pad):
                raise ValueError("geometry_search_unknown: clipped pad support")
            if axis == 2 and np.abs(tangent).min() > SEARCH_STEP_M:
                raise ValueError("geometry_search_unknown: clipped end support")
            counts.append(int(measured.sum()))
    return counts


def _rays(sample, optical):
    """Project onto measured pixels. Neither self-occlusion nor depth holes certify free space."""
    x, y, z = optical.T
    view = sample.view
    k = view.intrinsic
    h, w = view.depth.shape
    front = z > 0.
    inv_z = np.divide(1., z, out=np.zeros_like(z), where=front)
    u = np.rint(k[0, 0] * x * inv_z + k[0, 2])
    v = np.rint(k[1, 1] * y * inv_z + k[1, 2])
    inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    index = v.clip(0, h-1).astype(int), u.clip(0, w-1).astype(int)
    depth = view.depth[index]
    self_mask = inside & sample.hand_pixels[index]
    valid = inside & np.isfinite(depth) & (depth > 0.) & ~self_mask
    clear = valid & (depth >= z + CLEARANCE_M)
    return clear, valid, sample.mask[index], self_mask, inside, depth


def _in_camera(sample, world):
    return (world - sample.view.origin) @ sample.view.optical_to_local


def _agreement(source, other, profile, axes):
    """Reject inconsistent projections in either direction before transferring any free rays."""
    points = source.points
    if profile in ("flat", "lid"):
        # Grazing vertical sidewalls can shift by a centimetre in depth
        # within one pixel. Register the same upper layer as the grasp fit.
        band = CLEARANCE_M if profile == "flat" else SEARCH_STEP_M
        points = points[np.abs(points[:, 2] - np.quantile(points[:, 2], .95)) <= band]
    optical = _in_camera(other, points)
    clear, valid, target, _, inside, depth = _rays(other, optical)
    # A face occluded in the other view supplies no evidence of motion.
    visible = valid & (depth >= optical[:, 2] - 2 * CLEARANCE_M)
    common = visible & target
    if common.sum() < max(12, .25 * min(len(source.points), len(other.points))):
        raise ValueError("geometry_search_unknown: insufficient target overlap")
    distances = cKDTree(other.points).query(points[visible])[0]
    # Pixel quantization at a silhouette can reproject onto the background.
    # Require nearby 3-D support and tolerate only sparse raster outliers.
    contradicted = clear[visible] & (distances > 2 * CLEARANCE_M)
    if np.median(distances) > CLEARANCE_M or contradicted.mean() > .005:
        raise ValueError("geometry_search_unknown: inconsistent target registration")
    bounds = np.quantile(points[inside] @ axes, [.005, .995], axis=0)
    return dict(overlap=int(common.sum()), contradicted=int(contradicted.sum()),
                median_error_m=float(np.median(distances))), bounds


class DepthEvidence:
    """Other-view returns can block the hand or certify missing distal samples."""

    def __init__(self, current, previous, profile, axes):
        self.current, self.previous = current, previous
        self.previous_cloud = None
        self.info = dict(sources=["current"], clipped=current.clipped)
        if previous is not None:
            a, now = _agreement(current, previous, profile, axes)
            b, old = _agreement(previous, current, profile, axes)
            # On a broad planar face nearest neighbours alone cannot detect
            # lateral slip when the surrounding depth is missing in both frames.
            extent_error = float(np.abs(now - old).max())
            if profile in ("flat", "lid") and extent_error > 2 * CLEARANCE_M:
                raise ValueError("geometry_search_unknown: inconsistent target extent")
            self.info.update(sources=["current", "previous"], previous_clipped=previous.clipped,
                             current_to_previous=a, previous_to_current=b, extent_error_m=extent_error,
                             previous_hand_removed=int((~previous.keep).sum()))
            old = previous.scene[previous.keep] @ previous.view.optical_to_local.T + previous.view.origin
            self.previous_cloud = _in_camera(current, old), previous.target[previous.keep]

    def __call__(self, optical):
        """Classify grid samples after both clouds have passed the collision tests."""
        clear, valid, target, hand, inside, _ = _rays(self.current, optical)
        added = np.zeros_like(clear)
        if self.previous is not None and not clear.all():
            view = self.current.view
            world = optical @ view.optical_to_local.T + view.origin
            prior_clear = _rays(self.previous, _in_camera(self.previous, world))[0]
            # A new non-target occluder may have moved into the scene. Never
            # use an old ray to see through one. Static target occlusion is
            # eligible only after passing both registration checks above.
            added = ~clear & (~valid | target) & prior_clear
        unknown = ~(clear | added)
        return dict(state="unknown" if unknown.any() else "observed_clear",
                    samples=len(clear), current=int(clear.sum()), previous_only=int(added.sum()),
                    unknown=int(unknown.sum()), current_occluded=int((valid & ~clear).sum()),
                    current_missing=int((inside & ~valid & ~hand).sum()), current_hand=int(hand.sum()),
                    current_outside=int((~inside).sum()))
