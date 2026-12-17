"""Grasp Pose Detection in Point Clouds, Eq. (1), pp. 12–13."""

from dataclasses import dataclass
from math import dist, hypot, isfinite

Vector = tuple[float, ...]


@dataclass(frozen=True)
class Candidate:
    source_id: int
    aperture_m: float
    paper_axis: Vector  # minus x of F(h), in the same coordinates as gravity
    hand_height_m: float  # relative to tabletop
    solutions: tuple[Vector, ...] | None


@dataclass(frozen=True)
class Choice:
    source_id: int
    joints: Vector
    direction_factor: float
    joint_factor: float
    height_factor: float

    @property
    def score(self):
        return self.direction_factor * self.joint_factor * self.height_factor


def unit(v):
    if len(v) != 3 or not all(map(isfinite, v)) or abs(hypot(*v) - 1) > 1e-5:
        raise ValueError("Expected a unit vector")
    return tuple(x / hypot(*v) for x in v)


def hinge(x):
    return max(1 - x, 0.0)


def select(accepted, *, gravity, nominal_joints, joint_diameter, width_limits):
    """Return all exact maximizers, without inventing a tie breaker.
    Enumerate every supplied collision-free solution, retaining source IDs.
    For a paper reproduction use all accepted candidates. A saved shortlist only tests conditional selection.
    Inputs require a common table reference, positive max height and radian joints.
    """
    g = unit(gravity)
    lo, hi = width_limits
    if not (
        0 <= lo < hi
        and joint_diameter > 0
        and len(nominal_joints) > 0
        and all(map(isfinite, (lo, hi, joint_diameter, *nominal_joints)))
    ):
        raise ValueError("Invalid robot reference inputs")
    feasible = []
    seen = set()
    for c in accepted:
        if c.source_id in seen or not isfinite(c.aperture_m):
            raise ValueError("Duplicate ID or missing width")
        seen.add(c.source_id)
        if not lo <= c.aperture_m <= hi:
            continue
        if c.solutions is None:
            raise ValueError("Reachability and collision checks required")
        if not c.solutions:
            continue
        if not isfinite(c.hand_height_m):
            raise ValueError("Missing tabletop-relative hand height")
        axis = unit(c.paper_axis)
        direction = hinge(0.5 * (1 + sum(x * y for x, y in zip(axis, g))))
        for q in c.solutions:
            if len(q) != len(nominal_joints) or not all(map(isfinite, q)):
                raise ValueError("Invalid joint solution")
            feasible.append((c, q, direction, hinge(dist(q, nominal_joints) / joint_diameter)))
    if not feasible:
        return ()
    zmax = max(c.hand_height_m for c, *_ in feasible)
    if zmax <= 0:
        raise ValueError("Paper requires a positive tabletop height reference")
    choices = [
        Choice(c.source_id, q, d, j, hinge((zmax - c.hand_height_m) / (10 * zmax)))
        for c, q, d, j in feasible
    ]
    top = max(x.score for x in choices)
    return tuple(x for x in choices if x.score == top)
