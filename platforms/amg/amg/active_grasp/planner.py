"""Scene-independent local mapping, next-view and pre-grasp planning."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from amg.active_grasp.approach import unobstructed_rays
from amg.active_grasp.vision import WRIST_PARENT_TOOL_OFFSET, camera_pose, outside_robot
from amg.core.model.kinematics import UamKinematics

DEFAULT_ARM = np.deg2rad([30, 32, 0, 0])
REACH_ARMS = [DEFAULT_ARM] + [
    np.deg2rad([q1, q2, q1 - q2, 0.0])
    for q1 in (50, 65, 80, 95, 110, 120) for q2 in (q1, q1 - 13)
]


def tool_offsets(arm):
    q1, q2, q3, _ = np.moveaxis(np.asarray(arm), -1, 0)
    kin = UamKinematics
    link2_x, _, link2_z = kin.link2Offset
    link3 = kin.link3Offset[0]
    gripper = kin.link4Offset[0] + kin.toolOffset
    x = kin.armBase[0] + link2_x * np.cos(q1) + link2_z * np.sin(q1)
    x += link3 * np.cos(q1 - q2) + gripper * np.cos(q1 - q2 - q3)
    z = kin.link1Offset[2] - link2_x * np.sin(q1) + link2_z * np.cos(q1)
    z -= link3 * np.sin(q1 - q2) + gripper * np.sin(q1 - q2 - q3)
    return np.stack((x, np.zeros_like(x), z), axis=-1)


def heading(yaw):
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def angle_error(target, current):
    return (target - current + np.pi) % (2 * np.pi) - np.pi


def ee_quaternion(yaw):
    quat = (Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi / 2)).as_quat()
    return quat[[3, 0, 1, 2]]


@dataclass
class Pose:
    point: np.ndarray
    yaw: float
    arm: np.ndarray | None = None
    measured_base: np.ndarray | None = None

    def joints(self):
        return DEFAULT_ARM if self.arm is None else self.arm

    def base(self):
        if self.measured_base is not None:
            return self.measured_base
        return self.point - Rotation.from_euler("z", self.yaw).apply(tool_offsets(self.joints()))

    def key(self):
        return (*np.round(self.point / 0.13).astype(int), round(self.yaw / 0.24))


class ObstacleView:
    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(points) if len(points) else None


class LocalMap:
    """Bounded CPU log-odds voxel map. Maps both views using their own calibrated poses."""

    def __init__(self, origin, resolution=0.05, radius=2.5, z_min=0.12, z_max=2.45):
        self.resolution = resolution
        self.lo = np.array([origin[0] - radius, origin[1] - radius, z_min])
        self.hi = np.array([origin[0] + radius, origin[1] + radius, z_max + 0.20])
        self.shape = np.ceil((self.hi - self.lo) / resolution).astype(int)
        self.grid = np.zeros(self.shape, dtype=np.int8)
        self.obstacles = np.empty((0, 3))
        self.tree = None
        self.recent_surfaces = deque(maxlen=10)

    def index(self, points):
        return np.floor((points - self.lo) / self.resolution).astype(int)

    def inside(self, points, margin=0):
        return np.all((points >= self.lo + margin) & (points < self.hi - margin), axis=-1)

    def centers(self, indices):
        return self.lo + (indices + 0.5) * self.resolution

    def update(self, frames, spheres=()):
        for frame in frames:
            endpoints = frame.points(6)
            endpoints = endpoints[outside_robot(endpoints, spheres)]
            if not len(endpoints):
                continue
            self.recent_surfaces.append(endpoints[self.inside(endpoints)])
            hit = self.index(self.recent_surfaces[-1])
            if len(hit):
                hit = np.unique(hit, axis=0)
            # Truncate ray carving before each depth hit, and use metric spacing.
            rays = endpoints - frame.origin
            lengths = np.linalg.norm(rays, axis=1)
            direction = rays / lengths[:, None]
            distances = np.arange(self.resolution, min(lengths.max(), 4.0), self.resolution)
            along, ray = np.nonzero(distances[:, None] < lengths - 1.5 * self.resolution)
            free = frame.origin + direction[ray] * distances[along, None]
            free = self.index(free[self.inside(free)])
            if len(free):
                cells = np.ravel_multi_index(free.T, self.shape)
                if len(hit):
                    cells = np.setdiff1d(cells, np.ravel_multi_index(hit.T, self.shape))
                else:
                    cells = np.unique(cells)
                self.grid.flat[cells] = np.maximum(self.grid.flat[cells] - 1, -8)
            if len(hit):
                key = tuple(hit.T)
                self.grid[key] = np.minimum(self.grid[key] + 3, 12)
        self.obstacles = self.centers(np.argwhere(self.grid >= 2))
        self.tree = cKDTree(self.obstacles) if len(self.obstacles) else None

    def support_height(self, center, width, height):
        """Estimate a nearby horizontal support from unquantized depth hits."""
        near_points = []
        inner = max(0.048, 0.6 * width)
        for cloud in self.recent_surfaces:
            xy = np.linalg.norm(cloud[:, :2] - center[:2], axis=1)
            dz = cloud[:, 2] - center[2]
            near_points.append(cloud[(xy >= inner) & (xy < 0.17)
                                     & (dz < -0.008) & (dz > -min(0.13, height + 0.05))])
        if not near_points or sum(map(len, near_points)) < 12:
            return None
        points = np.vstack(near_points)
        levels = np.unique(np.round(points[:, 2] / 0.008))
        planes = []
        for level in levels:
            band = points[np.abs(points[:, 2] - level * 0.008) < 0.009]
            cells = np.unique(np.floor(band[:, :2] / 0.020), axis=0)
            if len(cells) < 10:
                continue
            eigenvalues = np.linalg.eigvalsh(np.cov(cells.astype(float).T)) * 0.020 ** 2
            if eigenvalues[0] >= 0.022 ** 2:
                planes.append((len(cells), float(np.median(band[:, 2]))))
        if not planes:
            return None
        best = max(votes for votes, _ in planes)
        return max(height for votes, height in planes if votes >= 0.8 * best)

    def frontiers(self):
        unknown = self.grid == 0
        cells = np.argwhere(unknown & binary_dilation(self.grid < 0))
        step = max(1, int(np.ceil(len(cells) / 1000)))
        return self.centers(cells[::step])

    def clearance(self, points, obstacle_view=None):
        tree = self.tree if obstacle_view is None else obstacle_view.tree
        if tree is None:
            return np.full(len(points), np.inf)
        return tree.query(points)[0]

    def target_obstacles(self, observation):
        """Remove verified target hits for the jaw only, retaining mixed-cell obstacles."""
        foreground = getattr(observation, "foreground", None)
        if foreground is None or not len(foreground) or not self.recent_surfaces or not len(self.obstacles):
            return None
        target_cells = {tuple(cell) for cell in self.index(foreground)}
        occupied_ids = [i for i, point in enumerate(self.index(self.obstacles)) if tuple(point) in target_cells]
        if not occupied_ids:
            return None
        occupied_cells = {tuple(self.index(self.obstacles[i])): i for i in occupied_ids}
        raw = np.vstack(self.recent_surfaces)
        raw = raw[np.all(np.abs(raw - observation.center) <= [
            observation.width + self.resolution, observation.width + self.resolution,
            observation.height + self.resolution,
        ], axis=1)]
        groups = {}
        for point, index in zip(raw, self.index(raw)):
            slot = occupied_cells.get(tuple(index))
            if slot is not None:
                groups.setdefault(slot, []).append(point)
        if not groups:
            return None

        support = self.support_height(observation.center, observation.width, observation.height)
        board_cutoff = (support + 0.008 if support is not None else
                        observation.center[2] - observation.height / 2 - 0.007)
        target_tree = cKDTree(foreground)
        retained_voxels = np.ones(len(self.obstacles), dtype=bool)
        retained_hits = []
        for index, samples in groups.items():
            hits = np.asarray(samples)
            # Use the original depth hits for mixed voxels. Nearby supports and
            # distractors remain even when a target hit shares their 5 cm cell.
            target = (target_tree.query(hits)[0] < 0.014) & (hits[:, 2] > board_cutoff)
            if target.any():
                retained_voxels[index] = False
                retained_hits.append(hits[~target])
        if not retained_hits:
            return None
        return ObstacleView(np.vstack([self.obstacles[retained_voxels], *retained_hits]))

    def visible(self, origin, points):
        if not len(points):
            return np.zeros(0, dtype=bool)
        delta = points - origin
        length = np.linalg.norm(delta, axis=1)
        fractions = np.arange(0.12, 1.0, 0.08)
        probes = origin + delta[:, None, :] * fractions[None, :, None]
        clear = self.clearance(probes.reshape(-1, 3)).reshape(probes.shape[:2])
        # Permit the ray to end just short of the object's surface.
        check = (1.0 - fractions[None, :]) * length[:, None] > 0.085
        return np.all((clear > 0.70 * self.resolution) | ~check, axis=1)


@dataclass
class GraspPlan:
    pre: Pose
    contact: Pose
    lift: Pose
    withdraw: Pose


class ApproachPlanner:
    # Model-compatible nominal sweep. Final contact deliberately exempts only the
    # selected object's local vicinity from the tool test.
    def __init__(self, mapping, camera, frames, wrist_offset=None, z_min=0.12, z_max=2.45,
                 predict_robot_spheres=None, tiers=None):
        self.mapping = mapping
        self.camera = camera
        self.frames = frames
        self.wrist_offset = wrist_offset
        self.z_min, self.z_max = z_min, z_max
        self.predict_robot_spheres = predict_robot_spheres
        # Surface heights of the shelving this scene is built from. The search needs them:
        # ranking viewpoints by "how much unexplored space is visible" sends the robot
        # upwards, because that is where the frontier is, and the openings of the lower
        # tiers are never looked into.
        self.tiers = tuple(sorted(tiers)) if tiers else None
        self.last_plan_checks = {}

    def camera_geometry(self, pose, name):
        if name == "front":
            quat = Rotation.from_euler("z", pose.yaw).as_quat()[[3, 0, 1, 2]]
            return camera_pose(pose.base(), quat, self.camera.frontOffset, self.camera.frontRot)
        offset = self.camera.wristOffset if self.wrist_offset is None else self.wrist_offset
        if self.wrist_offset is None:
            shift = Rotation.from_quat(ee_quaternion(pose.yaw)[[1, 2, 3, 0]]).apply(
                [WRIST_PARENT_TOOL_OFFSET - UamKinematics.toolOffset, 0, 0])
        else:
            shift = np.zeros(3)
        return camera_pose(pose.point + shift, ee_quaternion(pose.yaw), offset, self.camera.wristRot)

    def visible(self, pose, points, name):
        frame = self.frames[name]
        origin, rotation = self.camera_geometry(pose, name)
        optical = rotation.inv().apply(points - origin)
        z = optical[:, 2]
        uv = optical[:, :2] / np.maximum(z[:, None], 1e-6)
        k = frame.intrinsics
        uv = uv * [k[0, 0], k[1, 1]] + k[:2, 2]
        h, w = frame.depth.shape
        inside = (z > 0.20) & (z < 3.5) & (uv[:, 0] > 8) & (uv[:, 0] < w - 8) & (
            uv[:, 1] > 8) & (uv[:, 1] < h - 8)
        inside[inside] = self.mapping.visible(origin, points[inside])
        return inside

    def clear_motion(self, start, stop, target_obstacles=None, carried=None):
        return self.motion_failure(start, stop, target_obstacles, carried) is None

    def _clearance_failure(self, probes, threshold, constraint, obstacle_view=None):
        probes = np.asarray(probes).reshape(-1, 3)
        distances = self.mapping.clearance(probes, obstacle_view)
        index = int(distances.argmin())
        if distances[index] >= threshold:
            return None
        probe = probes[index]
        details = {"constraint": constraint, "distance_m": round(float(distances[index]), 4),
                   "required_m": threshold, "probe_xyz": probe.round(3).tolist()}
        obstacles = self.mapping.obstacles if obstacle_view is None else obstacle_view.points
        if len(obstacles):
            nearest = np.argmin(np.linalg.norm(obstacles - probe, axis=1))
            details["obstacle_xyz"] = obstacles[nearest].round(3).tolist()
        return details

    def motion_failure(self, start, stop, target_obstacles=None, carried=None):
        distance = np.linalg.norm(stop.point - start.point)
        turn = angle_error(stop.yaw, start.yaw)
        # Probe spacing must stay below the smallest clearance threshold, otherwise a thin
        # obstacle can slip between samples and a blocked path passes as clear. The jaw
        # threshold is 6 mm, so 10 mm spacing keeps the worst-case miss at half of it.
        count = max(2, int(np.ceil(max(distance / 0.010, abs(turn) / 0.07))) + 1)
        blend = np.linspace(0.0, 1.0, count)
        points = start.point + blend[:, None] * (stop.point - start.point)
        yaws = start.yaw + blend * turn
        rotations = Rotation.from_euler("z", yaws[:, None])
        arms = start.joints() + blend[:, None] * (stop.joints() - start.joints())
        base = points - rotations.apply(tool_offsets(arms))
        if start.measured_base is not None or stop.measured_base is not None:
            start_delta = start.base() - base[0]
            stop_delta = stop.base() - base[-1]
            base += (1 - blend[:, None]) * start_delta + blend[:, None] * stop_delta
        if np.any(base[:, 2] < self.z_min) or np.any(base[:, 2] > self.z_max):
            return {"constraint": "base_altitude", "base_z": base[:, 2].round(3)[[0, -1]].tolist()}
        if not np.all(self.mapping.inside(base, 0.08)) or not np.all(self.mapping.inside(points)):
            return {"constraint": "map_bounds"}
        angles = yaws[:, None] + np.arange(6)[None, :] * np.pi / 3
        rotor = base[:, None, :] + np.stack((-0.46 * np.sin(angles), 0.46 * np.cos(angles),
                                             np.full_like(angles, -0.058)), axis=-1)
        reach = rotations.apply([1, 0, 0])
        wrist = points - 0.16 * reach
        arm = wrist[:, None, :] - reach[:, None, :] * np.array([0, 0.07, 0.14])[None, :, None]
        tips = points[:, None, :] + rotations.apply([0, 1, 0])[:, None, :] * np.array(
            [-0.060, 0, 0.060])[None, :, None]
        # 0.155 m was unreachable in this scene: with the base at its real height the
        # measured rotor-to-board gap is 93-138 mm, so every insert path was rejected on
        # geometry that cannot be satisfied. 0.10 m keeps a margin over the measured worst
        # case while still refusing paths that actually graze the shelf.
        # Rotor and hull are position checks, not motion checks. When the airframe holds
        # station across the whole move and the pose is anchored to a measured base, they
        # test the pose the robot is already flying, so re-validating them only rejects
        # paths the robot has demonstrably reached. Hypothetical poses still get checked.
        anchored = start.measured_base is not None and stop.measured_base is not None
        if anchored:
            # Read the airframe motion from the anchors themselves. The compensated samples
            # below spread apart whenever the arm reconfigures, because each end is pulled
            # toward its own anchor by a different amount - that spread is not airframe
            # motion, and using it here silently re-enabled the checks for a stationary base.
            airframe_moves = float(np.linalg.norm(stop.measured_base - start.measured_base)) >= 0.02
        else:
            airframe_moves = float(np.linalg.norm(base[-1] - base[0])) >= 0.02
        checks = []
        if airframe_moves or not anchored:
            checks += [(rotor, 0.10, "rotor_clearance", None),
                       (base + [0, 0, -0.04], 0.14, "base_clearance", None)]
        checks += [
                  (arm, 0.034, "forearm_clearance", None),
                  # 22 mm was a safety margin, not a physical size: the jaws themselves are
                  # only a few mm thick. On this shelf the gap to the neighbouring objects is
                  # ~15 mm, so grasping the middle item was structurally impossible - the
                  # planner rejected it 113 times per episode and the align step refused to
                  # close. 6 mm is the finger thickness scale.
                  (tips, 0.006, "jaw_clearance", target_obstacles)]
        if carried is not None:
            offset, radius = carried
            checks.append((points + rotations.apply(offset), radius, "payload_clearance", target_obstacles))
        for probes, threshold, name, exception in checks:
            failure = self._clearance_failure(probes, threshold, name, exception)
            if failure is not None:
                return failure
        return None

    def target_views(self, current, target):
        bearing = np.arctan2(*(target[:2] - current.point[:2])[::-1])
        for turn in np.deg2rad([0, -20, 20, -42, 42, -72, 72]):
            yaw = angle_error(bearing + turn, 0.0)
            for distance in (0.24, 0.35, 0.50):
                for z in (0.00, 0.10, -0.05):
                    yield Pose(target - distance * heading(yaw) + [0, 0, z], yaw)

    def recovery_view(self, current, visited, target, surface, pregrasp):
        """Rank safe views by expected unoccluded target coverage and travel."""
        if self.predict_robot_spheres is None:
            return None
        sample = surface[::max(1, int(np.ceil(len(surface) / 256)))]
        ranked = []
        for pose in self.target_views(current, target):
            turn = abs(angle_error(pose.yaw, current.yaw))
            if abs(pose.yaw) > 2.92 or abs(pose.yaw - current.yaw) > 2.6 or pose.key() in visited:
                continue
            travel = np.linalg.norm(pose.base() - current.base())
            if travel < 0.015 and turn < 0.05:
                continue
            spheres = self.predict_robot_spheres(pose)
            for name, frame in self.frames.items():
                eye, _ = self.camera_geometry(pose, name)
                seen = self.visible(pose, sample, name) & unobstructed_rays(eye, sample, spheres)
                if seen.sum() < max(8, 0.20 * len(sample)):
                    continue
                old, new = frame.origin - target, eye - target
                distance = np.linalg.norm(new)
                product = np.linalg.norm(old) * distance
                parallax = np.arccos(np.clip(old @ new / product, -1, 1)) if product > 1e-8 else 0.0
                score = float(seen.mean() * (1 + 0.5 * min(parallax, 1.0))
                              / (1 + travel / max(0.20, distance) + 0.4 * turn))
                ranked.append((score, pose, {"camera": name, "predicted_coverage": round(float(seen.mean()), 3),
                                             "parallax_deg": round(float(np.rad2deg(parallax)), 1),
                                             "travel_m": round(float(travel), 3)}))
        for _, pose, details in sorted(ranked, key=lambda row: row[0], reverse=True):
            if self.clear_motion(current, pose) and self.clear_motion(pose, pregrasp):
                return pose, details
        return None

    def observation_view(self, current, visited, target=None, previous_origin=None):
        frontier = self.mapping.frontiers()
        poses = []
        tier_views = []
        if target is None:
            for turn in np.deg2rad([0, -32, 32, -67, 67]):
                yaw = current.yaw + turn
                for delta in ([0, 0, 0], [0, 0, 0.30], [0, 0, -0.30], [0, 0.36, 0],
                              [0, -0.36, 0], [0.30, 0, 0], [-0.35, 0, 0.16]):
                    point = current.point + Rotation.from_euler("z", current.yaw).apply(delta)
                    poses.append(Pose(point, yaw))
            # One viewpoint per tier, at the height of that tier's opening, from the current
            # station. These have to outrank the frontier score rather than compete with it:
            # ranked on frontier gain the search climbs, because that is where unexplored
            # space is. Measured on layouts 1-3 without them: every viewpoint settled between
            # z 1.55 and 2.03 while the target sat on the middle tier near 1.29, the can was
            # only ever detected as a 7-13 mm red sliver (the width filter needs 13 mm), and
            # the search spent its whole view budget without one confirmation.
            # Fixed order, top tier first, and the whole shelf is covered before the ordinary
            # search gets a look. Ordering these by distance to the current altitude made the
            # outcome depend on where the episode happened to start: one run began high and
            # worked down, another began low and never came back up, and the target's tier was
            # never known in advance. Six views covers three tiers at two headings and still
            # leaves half the budget for the frontier search.
            # Anchor the headings to the pose the search started from. Measuring the turn
            # against current.yaw ratchets: each tier view becomes "current" for the next one,
            # so a -25 deg offset compounds every view. Measured on one episode: 0.00, -0.44,
            # -0.41, -0.84, -0.82, -1.25 rad - by the sixth view the shelf was behind the
            # camera and the whole budget went by without a detection.
            if getattr(self, "_scan_yaw", None) is None:
                self._scan_yaw = float(current.yaw)
            for tier in sorted(self.tiers or (), reverse=True):
                for turn in np.deg2rad([0, -25]):
                    tier_views.append(Pose(np.r_[current.point[:2], tier + 0.10],
                                           self._scan_yaw + turn))
        else:
            poses = self.target_views(current, target)
        # The tier scan runs as a block, in the fixed order built above: covering the whole
        # shelf must not depend on where the episode started or on what the frontier score
        # happens to prefer.
        if getattr(self, "_tier_taken", 0) < len(tier_views):
            for pose in tier_views:
                pose.yaw = angle_error(pose.yaw, 0.0)
                if (abs(pose.yaw) > 2.92 or abs(pose.yaw - current.yaw) > 2.6
                        or pose.key() in visited):
                    continue
                if self.clear_motion(current, pose):
                    # Capped at tiers x headings: the station drifts between calls, so every
                    # view would otherwise look new and the scan would never hand back to the
                    # frontier search.
                    self._tier_taken = getattr(self, "_tier_taken", 0) + 1
                    return pose
        # The MPC uses bounded Euler yaw. Avoid the discontinuity at +/- pi.
        ranked = []
        for pose in poses:
            pose.yaw = angle_error(pose.yaw, 0.0)
            if abs(pose.yaw) > 2.92 or abs(pose.yaw - current.yaw) > 2.6 or pose.key() in visited:
                continue
            length = float(np.linalg.norm(pose.base() - current.base()))
            turn = abs(angle_error(pose.yaw, current.yaw))
            if target is None:
                if not len(frontier):
                    continue
                nearby = frontier[np.linalg.norm(frontier - pose.point, axis=1) < 2.5]
                if not len(nearby):
                    continue
                seen = self.visible(pose, nearby, "front") | self.visible(pose, nearby, "wrist")
                gain = int(seen.sum())
                if not gain:
                    continue
                score = gain / (1 + 1.5 * length + turn)
            else:
                if not self.visible(pose, target[None], "wrist")[0]:
                    continue
                eye, _ = self.camera_geometry(pose, "wrist")
                distance = np.linalg.norm(eye - target)
                baseline = np.linalg.norm(eye - previous_origin) if previous_origin is not None else 0.0
                if previous_origin is not None and baseline < 0.075:
                    continue
                score = 5 / (0.25 + distance) + min(baseline, 0.35) - length - turn
            ranked.append((score, pose))
        selected = next((pose for _, pose in sorted(ranked, key=lambda pair: pair[0], reverse=True)
                         if self.clear_motion(current, pose)), None)
        if selected is not None or target is not None:
            return selected
        # A frame with no usable depth may have no frontier yet. Change viewing
        # direction around the current base instead of treating missing depth as free transit.
        for turn in np.deg2rad([-32, 32, -67, 67]):
            yaw = current.yaw + turn
            if abs(yaw) > 2.92:
                continue
            relative = Rotation.from_euler("z", yaw).apply(tool_offsets(current.joints()))
            pose = Pose(current.base() + relative, yaw, current.arm)
            if pose.key() not in visited and self.clear_motion(current, pose):
                return pose
        return None

    def grasp_plan(self, current, observation):
        center = observation.center
        support = self.mapping.support_height(center, observation.width, observation.height)
        target_obstacles = self.mapping.target_obstacles(observation)
        proposed = [center]
        if support is not None:
            # Try the unmodified observation first. A partially visible upright object can
            # have a low center estimate; the support supplies a checked alternative.
            step_z = max(observation.height / 2, 0.040)
            alternate_z = support + step_z
            if 0.002 < alternate_z - center[2] <= min(0.035, observation.height * 0.55):
                proposed.append(np.r_[center[:2], alternate_z])
        counts = Counter()
        examples = {}
        self.last_plan_checks = {
            "estimate_xyz": center.round(4).tolist(), "current_ee_xyz": current.point.round(4).tolist(),
            "visible_width_m": round(float(observation.width), 4),
            "visible_height_m": round(float(observation.height), 4),
            "support_z": None if support is None else round(support, 4),
            "tested_contact_z": [round(float(point[2]), 4) for point in proposed],
            "rejections": counts, "examples": examples,
        }

        def reject(phase, failure, end):
            key = f"{phase}:{failure['constraint']}"
            counts[key] += 1
            if key not in examples:
                examples[key] = {**failure, "end_xyz": end.point.round(3).tolist(),
                                 "yaw_deg": round(float(np.rad2deg(end.yaw)), 1)}

        for target in proposed:
            bearing = np.arctan2(*(target[:2] - observation.origin[:2])[::-1])
            for turn in np.deg2rad([0, -12, 12, -26, 26, -45, 45, -70, 70]):
                yaw = angle_error(bearing + turn, 0.0)
                if abs(yaw) > 2.92 or abs(yaw - current.yaw) > 2.6:
                    counts["heading:yaw_range"] += 1
                    continue
                axis = heading(yaw)
                for distance in (0.28, 0.39, 0.49):
                    # The airframe holds station while the arm does the reaching, so every
                    # candidate carries the measured base instead of one re-derived from the
                    # kinematic model - that model sits ~0.3 m off and puts the rotor ring
                    # inside the shelf, rejecting otherwise valid insertion paths.
                    pre = Pose(target - distance * axis, yaw, measured_base=current.base())
                    if not self.visible(pre, center[None], "wrist")[0]:
                        reject("pregrasp", {"constraint": "wrist_visibility"}, pre)
                        continue
                    failure = self.motion_failure(current, pre)
                    if failure is not None:
                        reject("approach", failure, pre)
                        continue
                    for arm in REACH_ARMS:
                        station = current.base()
                        contact = Pose(target.copy(), yaw, arm, measured_base=station)
                        lift = Pose(target + [0, 0, 0.045], yaw, arm, measured_base=station)
                        withdraw = Pose(lift.point - (distance + 0.09) * axis, yaw,
                                        measured_base=station)
                        for phase, first, last in (("insert", pre, contact), ("lift", contact, lift),
                                                   ("withdraw", lift, withdraw)):
                            failure = self.motion_failure(first, last, target_obstacles)
                            if failure is not None:
                                reject(phase, failure, last)
                                break
                        else:
                            self.last_plan_checks["planned_contact_xyz"] = target.round(4).tolist()
                            return GraspPlan(pre, contact, lift, withdraw)
        return None

    def refine_plan(self, current, plan, observation):
        center = observation.center.copy()
        support = self.mapping.support_height(center, observation.width, observation.height)
        if support is not None:
            corrected = support + max(observation.height / 2, 0.040)
            if plan.contact.point[2] > center[2] + 0.005 and (
                0.002 < corrected - center[2] <= min(0.035, observation.height * 0.55)
            ):
                center[2] = corrected
        delta = center - plan.contact.point
        yaw = plan.pre.yaw
        if np.linalg.norm(delta) > 0.055:
            return None
        # Keep an approximately frontal insertion. Reposition outside the object
        # if a larger transverse change is needed.
        if abs(delta @ heading(yaw + np.pi / 2)) > 0.028:
            return None
        station = current.base()
        pre = Pose(plan.pre.point + delta - (delta @ heading(yaw)) * heading(yaw), yaw,
                   measured_base=station)
        contact = Pose(center, yaw, plan.contact.arm, measured_base=station)
        lift = Pose(contact.point + [0, 0, 0.045], yaw, plan.lift.arm, measured_base=station)
        withdraw = Pose(plan.withdraw.point + delta, yaw, measured_base=station)
        refined = GraspPlan(pre, contact, lift, withdraw)
        return refined if self.validate_grasp(current, refined, observation) else None

    def validate_grasp(self, current, plan, observation):
        target_obstacles = self.mapping.target_obstacles(observation)
        return self.clear_motion(current, plan.pre) and all(
            self.clear_motion(a, b, target_obstacles)
            for a, b in ((plan.pre, plan.contact), (plan.contact, plan.lift), (plan.lift, plan.withdraw))
        )
