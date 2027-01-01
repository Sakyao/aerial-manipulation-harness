"""One click and RGB-D to a compact visible surface. No scene metadata or saved masks."""
from hashlib import sha256
import re

import numpy as np
from scipy.ndimage import binary_dilation, label

from . import point_region


def segment(rgb, depth, K, point, *, opening):
    """Recover a raised region or a range-connected surface at the requested pixel.

    Search coarse to fine over depth changes in units of pixel footprint. A
    component reaching the whole shelf is not cropped to a convenient jaw size.
    Only a compact component that already contains the click is eligible.
    """
    if not 0. < opening < np.inf:
        raise ValueError("Expected calibrated full jaw travel")
    planar = point_region.segment(rgb, depth, K, point)
    x, y = point
    z = np.asarray(depth)
    shape = z.shape
    empty = np.zeros(shape, dtype=bool)
    if not 0 <= y < shape[0] or not 0 <= x < shape[1]:
        return empty
    distance = float(z[y, x])
    if not .10 < distance < 3.:
        return empty
    footprint = distance / min(K[0,0], K[1,1])
    maximum = 2.*opening

    def compact(region):
        j, i = np.nonzero(region)
        if len(j) < 24:
            return False
        width, height = np.ptp(i)+1, np.ptp(j)+1
        return bool(max(width, height)*footprint <= maximum
                    and np.ptp(z[j,i]) <= maximum and len(j) >= width*height*.24)

    if planar[y,x] and compact(planar):
        return planar
    valid = np.isfinite(z) & (z > 0.)
    values = np.where(valid, z, 0.)
    dx = np.abs(np.diff(values, axis=1))
    dy = np.abs(np.diff(values, axis=0))
    for ratio in (10., 6., 4., 3., 2.5, 2., 1.5, 1.):
        slope = ratio*footprint
        core = valid.copy()
        core[:, 1:] &= dx < slope
        core[:, :-1] &= dx < slope
        core[1:, :] &= dy < slope
        core[:-1, :] &= dy < slope
        if not core[y,x]:
            break
        groups, _ = label(core)
        mask = binary_dilation(groups == groups[y,x]) & valid & (abs(values-distance) < maximum)
        if compact(mask):
            return mask
    return empty


def parse(raw, width, height):
    """Accept exactly one integer pair, with either both square brackets or neither."""
    if not isinstance(raw, str) or len(raw) > 4096:
        return "invalid", None
    text = raw.strip()
    if text == "NOT_VISIBLE":
        return "not_visible", None
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    match = re.fullmatch(r"(0|[1-9][0-9]{0,3})\s*,\s*(0|[1-9][0-9]{0,3})", text)
    if match:
        x, y = map(int, match.groups())
        if x <= 1000 and y <= 1000:
            # Nearest original pixel, half ties towards the larger index.
            return "point", [(x*(width-1)+500)//1000, (y*(height-1)+500)//1000]
    return "invalid", None


def predict(sensor, raw, opening):
    """Only public camera arrays and a raw point answer cross this interface."""
    if set(sensor) != {"rgb", "K", "depth", "camera_to_world"} or not isinstance(raw, str):
        raise ValueError("Unexpected pointing inputs")
    rgb, z, k = (sensor[key] for key in ("rgb", "depth", "K"))
    status, xy = parse(raw, *z.shape[::-1])
    region = (np.zeros(z.shape, dtype=bool) if xy is None else
              segment(rgb, z, k, xy, opening=opening))
    region_hash = sha256(np.ascontiguousarray(region).tobytes()).hexdigest()
    return dict(sensor, mask=region), dict(status=status, pixel=xy, raw=raw,
                region_sha256=region_hash, pixels=int(region.sum()))
