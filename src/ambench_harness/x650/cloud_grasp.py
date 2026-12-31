"""Class-independent two-finger grasping from one calibrated depth image.

The public entry points accept only camera geometry, a target mask, scene
depth (or optical XYZ) and a robot calibration. A grasp is a proposal.
Before executing it, check the actual path with grasp_safety.validate_motion.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from . import cloud_strips, grasp_safety as safety
from .grasp_safety import CLEARANCE, STEP, Refusal, require
from .wrist_geometry import _reading, _wrist_shell, calibrated_hand

POLICIES = {"stable": cloud_strips.POLICY, "cloud": "observed_geometry_v1", "midpoint": "observed_midpoint_v1"}
INPUTS = ("depth", "mask", "K", "camera_to_world")
MIN_POINTS = 48


@dataclass(frozen=True)
class Observation:
    """Optical Z in metres, binary foreground and world-from-optical transform."""
    depth: np.ndarray
    mask: np.ndarray
    K: np.ndarray
    camera_to_world: np.ndarray

    @classmethod
    def capture(cls, frame):
        # Read exactly four fields. Do not forward a simulator dictionary.
        return cls(*(np.array(frame[k], copy=True) for k in INPUTS))

    @classmethod
    def from_points(cls, xyz, mask, K, camera_to_world):
        """Z-buffer optical-frame scene points into the mask camera.

        Points can be ordered H×W×3 or unordered N×3. Preserve holes,
        foreground occlusions and all measured non-target obstacles.
        """
        xyz, mask, k = np.asarray(xyz, float), np.asarray(mask), np.asarray(K, float)
        if (mask.ndim != 2 or min(mask.shape) < 2 or k.shape != (3, 3)
                or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                or not (xyz.shape == (*mask.shape, 3) or (xyz.ndim == 2 and xyz.shape[1] == 3))):
            raise ValueError("Expected scene XYZ and the mask-camera calibration")
        xyz = xyz.reshape(-1, 3)
        points = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
        px = np.rint((points @ k[:2].T) / points[:, 2:3])
        h, w = mask.shape
        inside = np.all((px >= 0) & (px < [w, h]), axis=1)
        u, v = px[inside].astype(int).T
        depth = np.full((h, w), np.inf)
        np.minimum.at(depth, (v, u), points[inside, 2])
        depth[~np.isfinite(depth)] = 0.
        return cls(depth, mask.copy(), k.copy(), np.asarray(camera_to_world, float).copy())


def measure(model, observation):
    """Calibrate once. All downstream code receives numeric arrays, never the model."""
    hand = calibrated_hand(model)
    mask = np.asarray(observation.mask)
    depth = np.asarray(observation.depth)
    if (mask.ndim != 2 or min(mask.shape) < 2 or mask.shape != depth.shape
            or mask.dtype.kind not in 'buif' or not np.isin(mask, [0, 1, 255]).all()
            or depth.dtype.kind not in 'uif'):
        raise ValueError("Invalid depth or binary target mask")
    require(mask.any(), "no_target")
    require(np.count_nonzero(mask.astype(bool) & np.isfinite(depth) & (depth > 0))
            >= max(MIN_POINTS, .8*np.count_nonzero(mask)), "insufficient_target_depth")
    reading = _reading(model, hand, depth, mask, observation.K,
                       observation.camera_to_world, evidence=True)
    _wrist_shell(model, reading)
    return safety.Scene.measured(reading, hand)


def attitude(tcp):
    """Recover the X650 fixed-pitch arm frame and its base heading.

    The arm has no independent roll. A change in base yaw rotates the
    fingers about gravity, including when the arm faces downwards.
    """
    y = tcp[:3, 1]
    require(np.linalg.norm(y[:2]) > .99, "unsupported_wrist_roll")
    yaw = float(np.arctan2(-y[0], y[1]))
    forward = tcp[:3, 0]
    pitch = np.arctan2(-forward[2], np.linalg.norm(forward[:2]))
    # The two existing expert postures are gravity aligned. Suppress tracking
    # noise at those endpoints. Intermediate pitch stays continuous.
    nearest = np.rint(pitch/(np.pi/2)) * np.pi/2
    if abs(pitch-nearest) < np.deg2rad(2):
        pitch = nearest
    return Rotation.from_euler("y", pitch).as_matrix(), yaw


def _headings(points, initial_yaw, neutral, single):
    """A calibrated approach constrains rotation, independent of the target."""
    # For a horizontal insertion the heading is coupled to the approach.
    # The expert adapter currently executes fixed-direction straight entries.
    # About a vertical tool axis the same yaw rotates only the closing axis.
    if abs(neutral[2, 0]) < 1.-1.e-6:
        return [initial_yaw]
    centered = points[:, :2] - points[:, :2].mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, 0]
    theta = np.arctan2(-axis[0], axis[1])
    if values[-1] <= 1.01*values[0]:
        theta = initial_yaw
    delta = (theta-initial_yaw+np.pi/2) % np.pi - np.pi/2
    primary = initial_yaw+delta
    if single:
        return [primary]
    alternatives = (primary, initial_yaw, primary+np.deg2rad(5), primary-np.deg2rad(5))
    return list(dict.fromkeys(initial_yaw + (a-initial_yaw+np.pi/2) % np.pi - np.pi/2
                              for a in alternatives))


def _anchors(points, hand, single):
    """Search the visible volume in pad-width strips. No back face is assumed."""
    lo, hi = np.quantile(points, [.005, .995], axis=0)
    mid = (lo+hi)/2
    gap = safety.capture_region(hand)
    half_length = min(-gap[0, 0], gap[1, 0])
    half_pad = min(-gap[0, 2], gap[1, 2])
    if single:
        yield mid, 0.
        return
    # Spread candidate bands across the full visible target. Large masks
    # cannot cause an unbounded Cartesian product of candidate locations.
    dz = max(STEP, half_pad)
    z_count = min(13, 1+int((hi[2]-lo[2])/dz))
    levels = np.linspace(lo[2]+half_pad, hi[2]-half_pad, z_count) if z_count > 2 else []
    for z in dict.fromkeys([mid[2], *levels]):
        strip = points[np.abs(points[:, 2]-z) <= half_pad]
        if len(strip) < 2*safety.MIN_SIDE_PIXELS:
            continue
        front, rear = np.quantile(strip[:, 0], [.005, .995])
        # Sample axial positions using only pad length and visible span.
        # A flat surface and a deep contour receive the same pad overlap test.
        dx = rear-front
        xs = np.linspace(front, rear, min(17, 2+int(dx/STEP)))
        lead = front + half_length - CLEARANCE
        for x in dict.fromkeys([(front+rear)/2, lead, rear, *xs]):
            capture = strip[np.abs(strip[:, 0]-x) <= half_length]
            if len(capture) < 2*safety.MIN_SIDE_PIXELS:
                continue
            left, right = np.min(capture[:, 1]), np.max(capture[:, 1])
            if right-left >= hand.aperture(1.)-2*CLEARANCE:
                continue
            # Prefer an approximately central opposing band and seat a
            # visible edge away from the distal end of the fingers.
            y = (left+right)/2
            displacement = abs(z-mid[2]) + abs(y-mid[1])
            insertion = min(x-front, half_length)
            cost = displacement + .5*abs(x-mid[0]) - insertion
            yield np.array([x, y, z]), float(cost)


def candidates(scene, *, method="cloud", reference_yaw=None):
    """Deterministic ranking without scene identifiers or goal coordinates."""
    if method not in POLICIES:
        raise ValueError("Unknown proposal method")
    require(not scene.sensor.clipped, "incomplete_contour")
    neutral, initial = attitude(scene.sensor.tcp)
    if reference_yaw is not None:
        if not np.isfinite(reference_yaw) or abs(reference_yaw-initial) > np.deg2rad(2):
            raise Refusal("unexpected_initial_heading")
        initial = float(reference_yaw)
    single = method == "midpoint"
    origin = scene.sensor.tcp[:3, 3]
    points = scene.target-origin
    angles = _headings(points, initial, neutral, single)
    pool = []
    for yaw in angles:
        axes = Rotation.from_euler("z", yaw).as_matrix() @ neutral
        local = points @ axes
        for center, cost in _anchors(local, scene.hand, single):
            pool.append((cost, float(yaw), axes, center, local))
    pool.sort(key=lambda a: a[0])
    if method == "stable":
        from . import cloud_strips
        # A fixed horizontal posture has one feasible heading. Vertical
        # grasps can refine yaw without tilting the approach axis.
        free_yaw = abs(neutral[2, 0]) >= 1.-1.e-6
        refined = cloud_strips.headings(angles[0], initial) if free_yaw else angles
        gap = safety.capture_region(scene.hand)
        pad = 2*min(-gap[0, 2], gap[1, 2])
        extra = []
        for index, yaw in enumerate(refined):
            axes = Rotation.from_euler("z", yaw).as_matrix() @ neutral
            local = points @ axes
            error = (yaw-angles[0]+np.pi/2) % np.pi-np.pi/2
            band = cloud_strips.parallel_band(local, pad)
            if index == 0:
                prefer = cloud_strips.prefer_band(local, scene.hand, band, free_yaw=free_yaw)
            for center, cost in cloud_strips.proposals(local, scene.hand, error, band):
                extra.append((cost, float(yaw), axes, center, local))
        # Keep the original measured search for irregular surfaces. Both
        # pools pass the very same pose and trajectory checks.
        extra.sort(key=lambda a: a[0])
        pool = extra + pool if prefer else pool + extra
    require(pool, "no_candidate_in_aperture")
    # Cache the expensive projection only for headings examined.
    neighbors = {}
    seen = set()
    errors = Counter()
    for cost, yaw, axes, center, local in pool:
        key = (yaw, *np.round(center, 6))
        if key in seen:
            continue
        seen.add(key)
        if yaw not in neighbors:
            neighbors[yaw] = (scene.obstacles-origin) @ axes
        position = origin+axes @ center
        try:
            relative = local-center
            # Pruning keeps every point that might touch the hand. The
            # longer motion is checked separately before any command.
            obstacle = neighbors[yaw]
            near = obstacle[np.abs(obstacle[:, 0]-center[0]) <=
                            np.max(np.abs(safety.tool_boxes(scene.hand)[:, :, 0])) + CLEARANCE]
            checked = safety.check_pose(scene, position, axes, relative, near-center)
        except Refusal as error:
            errors[str(error)] += 1
            continue
        diag = dict(**checked, method=POLICIES[method], target_samples=len(local),
                    candidate_rank=len(seen), rejections=dict(errors), cost_m=cost,
                    approach_world=axes[:, 0].tolist(), closing_world=axes[:, 1].tolist())
        yield dict(center=position, yaw=yaw, width=checked["contact_span_m"], diagnostics=diag)
    if not seen or sum(errors.values()) == len(seen):
        raise Refusal("no_feasible_pose: "+str(dict(errors)))


def propose(model, observation, *, method="cloud"):
    """Standalone pose proposal. Execution requires a path check as well."""
    return next(candidates(measure(model, observation), method=method))
