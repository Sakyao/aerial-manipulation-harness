"""Contact strips in calibrated tool coordinates. All distances are in metres.

The only inputs are measured target points and the gripper envelope. A strip
is a proposal, never evidence of collision clearance or of a successful hold.
"""
import numpy as np

from . import grasp_safety as safety

POLICY = "observed_parallel_strips_v1"
EPS = safety.CLEARANCE
COARSE_YAW = np.deg2rad(5.)


def parallel_band(points, pad):
    """Find the longest run of similar opposing edges and front depths.

    Partition the transverse axis at a quarter of the pad width. The run must
    cover more than the pad, with room to move slightly in either direction.
    Missing bands separate patches; a neck cannot join two wider surfaces.
    """
    lo, hi = np.quantile(points[:, 2], [.005, .995])
    count = min(64, int((hi-lo)/(pad/4)))
    if count < 6:
        return None
    edges = np.linspace(lo, hi, count+1)
    bins = np.searchsorted(edges, points[:, 2], side="right")-1
    profile = np.full((count, 3), np.nan)
    for i in range(count):
        part = points[bins == i]
        if len(part) < 2*safety.MIN_SIDE_PIXELS:
            continue
        left, right = np.quantile(part[:, 1], [.01, .99])
        profile[i] = left, right, np.quantile(part[:, 0], .02)
    best = None
    for start in range(count-5):
        for stop in range(start+6, count+1):
            band = profile[start:stop]
            if not np.isfinite(band).all() or np.max(np.ptp(band, axis=0)) > 2*EPS:
                break
            width = np.median(band[:, 1]-band[:, 0])
            if width <= 2*EPS:
                continue
            # Prefer long, wide patches with consistent support and no taper.
            rank = (stop-start, width, -np.std(band[:, 2]))
            if best is None or rank > best[0]:
                best = rank, (edges[start]+edges[stop])/2, np.median(band[:, 2])
    return best[1:] if best is not None else None


def prefer_band(local, hand, band, *, free_yaw):
    """Preserve central grasps unless the band or angular resolution matters.

    A shift smaller than one profile bin is not reliable. With free yaw, a
    coarse angular step can also move the edge farther than the available
    clearance, even on a symmetric object.
    """
    if band is None:
        return False
    gap = safety.capture_region(hand)
    radius = min(-gap[0, 2], gap[1, 2])
    low, high = np.quantile(local[:, 2], [.005, .995])
    if abs(band[0]-(low+high)/2) > radius/2:
        return True
    if not free_yaw:
        return False
    strip = local[np.abs(local[:, 2]-band[0]) <= radius]
    if len(strip) < 2*safety.MIN_SIDE_PIXELS:
        return False
    margin = (hand.aperture(1.)-np.ptp(strip[:, 1]))/2-EPS
    return (high-low)*np.sin(COARSE_YAW)/2 > margin


def proposals(local, hand, yaw_error, band):
    """Refine depth including shallow captures where distal rays hit a silhouette."""
    gap = safety.capture_region(hand)
    half = min(-gap[0, 0], gap[1, 0])
    radius = min(-gap[0, 2], gap[1, 2])
    if band is None:
        return
    middle, front = band
    # Sweep progressively shallower placements. Require at least one quarter
    # of the full finger length beyond the measured surface.
    for shift in (0., -radius/2, radius/2):
        z = middle+shift
        strip = local[np.abs(local[:, 2]-z) <= radius]
        if len(strip) < 2*safety.MIN_SIDE_PIXELS:
            continue
        for depth in np.arange(half-EPS, -half/2-EPS/2, -2*EPS):
            x = front+depth
            capture = strip[np.abs(strip[:, 0]-x) <= half]
            if len(capture) < 2*safety.MIN_SIDE_PIXELS:
                continue
            left, right = np.min(capture[:, 1]), np.max(capture[:, 1])
            if right-left >= hand.aperture(1.)-2*EPS:
                continue
            cost = abs(shift)+abs(yaw_error)*radius+half-depth
            yield np.array([x, (left+right)/2, z]), float(cost)


def headings(primary, initial):
    """Fine angular samples around the observed short axis, modulo jaw symmetry."""
    for angle in (0., -1., 1., -2., 2.):
        yield initial+(primary-initial+np.deg2rad(angle)+np.pi/2) % np.pi-np.pi/2
