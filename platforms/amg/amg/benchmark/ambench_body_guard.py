"""Sample local PhysX collision planes for the AMG airframe MPC."""

import os
from dataclasses import dataclass
from itertools import product

import numpy as np


# Projected bounds of the six rotor colliders in the converted AMG USD.
# Each rotor is conservatively covered by a disk of this radius in XY.
_ROTOR_XY = np.array([
    (0.342, 0.159), (-0.034, 0.375), (-0.309, 0.217),
    (-0.309, -0.217), (-0.034, -0.375), (0.342, -0.159),
])
_ROTOR_RADIUS = 0.166
_BODY_Z = (-0.17, 0.05)
_SCAN_RANGE = 1.05
_SCAN_PERIOD = 0.04
_INACTIVE_DISTANCE = 3.0

def _body_rays() -> tuple[np.ndarray, np.ndarray]:
    origins, directions = [], []
    for axis, sign, lateral, height in product((0, 1), (-1, 1), (-0.30, 0.0, 0.30), (-0.10, 0.025)):
        origin = np.zeros(3)
        origin[1 - axis], origin[2] = lateral, height
        origins.append(origin)
        directions.append(sign * np.eye(3)[axis])
    for xy, sign in product(np.vstack((np.zeros((1, 2)), _ROTOR_XY)), (-1, 1)):
        origins.append([*xy, -0.058])
        directions.append([0.0, 0.0, sign])
    return np.asarray(origins), np.asarray(directions)


_RAY_ORIGINS, _RAY_DIRECTIONS = _body_rays()


def airframe_support(direction_b: np.ndarray, hull_scale: float = 1.0) -> float:
    """Outer extent of the airframe along a unit vector in the base frame."""
    planar = (
        np.max(_ROTOR_XY @ direction_b[:2])
        + _ROTOR_RADIUS * np.linalg.norm(direction_b[:2])
    )
    return float(
        hull_scale * planar
        + max(_BODY_Z[0] * direction_b[2], _BODY_Z[1] * direction_b[2])
    )


@dataclass(frozen=True)
class CollisionPlane:
    point_w: np.ndarray
    normal_w: np.ndarray
    hull_extent: float


class AmgBodyGuard:
    """Protect the base and rotor envelope independently of the wrist reference."""

    def __init__(self, margin_m: float, robot_path: str):
        self.margin_m = margin_m
        self.robot_path = robot_path
        self.hull_scale = float(os.environ.get("AMG_GUARD_HULL_SCALE", "1.0"))
        if not np.isfinite(self.hull_scale) or self.hull_scale <= 0:
            raise ValueError("AMG_GUARD_HULL_SCALE must be finite and positive.")
        self.reset()

    def reset(self) -> None:
        self._planes: list[CollisionPlane] = []
        self._last_scan_s = -np.inf
        self.active_solves = 0
        self.min_clearance_m: float | None = None

    def refresh(self, time_s: float, position_w: np.ndarray, rotation_w: np.ndarray) -> None:
        if time_s - self._last_scan_s < _SCAN_PERIOD:
            return
        self._last_scan_s = time_s
        self._planes = self._scan(position_w, rotation_w)

    def _scan(self, position_w: np.ndarray, rotation_w: np.ndarray) -> list[CollisionPlane]:
        # Imports stay within the running Kit worker. The benchmark uses PhysX.
        import carb
        from omni.physx import get_physx_scene_query_interface

        query = get_physx_scene_query_interface()
        origins = position_w + _RAY_ORIGINS @ rotation_w.T
        directions = _RAY_DIRECTIONS @ rotation_w.T
        planes = []
        for origin, direction in zip(origins, directions, strict=True):
            nearest = None

            def report(hit):
                nonlocal nearest
                paths = (str(hit.rigid_body), str(hit.collision))
                if any(path == self.robot_path or path.startswith(self.robot_path + "/") for path in paths):
                    return True
                if np.isfinite(hit.distance) and (nearest is None or hit.distance < nearest[0]):
                    nearest = float(hit.distance), np.asarray(tuple(hit.normal), dtype=float)
                return True

            query.raycast_all(carb.Float3(*origin.tolist()), carb.Float3(*direction.tolist()), _SCAN_RANGE, report)
            if nearest is None:
                continue
            distance, normal = nearest
            length = np.linalg.norm(normal)
            if not np.isfinite(length) or length < 1e-6 or normal @ direction >= -1e-6:
                normal = -direction
            else:
                normal = normal / length
            planes.append(CollisionPlane(
                origin + distance * direction,
                normal,
                airframe_support(-rotation_w.T @ normal, self.hull_scale),
            ))
        return planes

    def mpc_terms(
        self, base_refs: np.ndarray, base_w: np.ndarray, velocity_w: np.ndarray
    ) -> dict[str, np.ndarray]:
        count = len(base_refs)
        base_terms = np.zeros((count, 4))
        base_terms[:, 0] = _INACTIVE_DISTANCE
        tool_terms = base_terms.copy()
        if self._planes:
            normals = np.stack([plane.normal_w for plane in self._planes])
            points = np.stack([plane.point_w for plane in self._planes])
            extents = np.array([plane.hull_extent for plane in self._planes])
            offsets = np.sum(points * normals, axis=1) + extents
            measured = float(np.min(normals @ base_w - offsets))
            if self.min_clearance_m is None or measured < self.min_clearance_m:
                self.min_clearance_m = measured
            closing = np.maximum(0.0, -normals @ velocity_w)
            braking = np.minimum(0.20, 0.10 * closing + closing**2 / 4.0)
            distances = base_refs @ normals.T - offsets - braking
            nearest = distances.argmin(axis=1)
            base_terms[:, 0] = distances[np.arange(count), nearest]
            base_terms[:, 1:] = normals[nearest]
            self.active_solves += int(
                measured < self.margin_m or np.any(base_terms[:, 0] < self.margin_m)
            )
        return {
            "esdfBase": base_terms,
            "esdfEe": tool_terms,
            "clearance": np.full(count, self.margin_m),
        }

    def summary(self) -> dict:
        return {
            "body_guard_source": "physx_collision_geometry",
            "body_guard_hull_scale": self.hull_scale,
            "body_guard_margin_m": self.margin_m,
            "body_guard_active_solves": self.active_solves,
            "min_sampled_body_clearance_m": self.min_clearance_m,
        }
