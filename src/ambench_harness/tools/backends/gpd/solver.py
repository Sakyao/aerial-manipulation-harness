"""Endpoint IK with level flight, observed obstacles, and two jaw symmetries."""

from functools import lru_cache

import os
from pathlib import Path

import coal
import numpy as np
from scipy.spatial.transform import Rotation

from .model import ROOT, Robot, pose, tf
from .score import Candidate, select

PROFILES = {
    "fa_hexa": {
        "asset": "benchmarks/ambench/source/ambench/ambench/assets/robots/hexa_scorpion.usd",
        "joint_limit_deg": 180,
        "position_min": [-1, -5, 0],
        "position_max": [1.2, 2, 4],
        "height": "floor",
    },
    "quad_panda": {
        "asset": "benchmarks/air_vla/amg_generated/airvla_quad_panda.usda",
        "height": "observed_table",
    },
}


def chassis(asset):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(asset))
    cache = UsdGeom.XformCache()
    B = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath("/AirVla/Geometry/chassis"))).T
    models = []
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetTypeName() not in ("Sphere", "Cylinder"):
            continue
        x = np.linalg.inv(B) @ np.array(cache.GetLocalToWorldTransform(p)).T
        magn = np.linalg.norm(x[:3, :3], axis=0)
        assert np.ptp(magn) < 1e-4
        x[:3, :3] /= magn
        r = p.GetAttribute("radius").Get() * magn[0]
        if p.GetTypeName() == "Cylinder":
            assert p.GetAttribute("axis").Get() == "Z"
            obj = coal.Cylinder(r, p.GetAttribute("height").Get() * magn[0])
        else:
            obj = coal.Sphere(r)
        models.append((str(p.GetPath()).split("/")[-3], obj, x))
    assert len(models) == 9
    return models


@lru_cache(maxsize=2)
def robot(platform):
    cfg = PROFILES[platform]
    bot = Robot(platform, cfg)
    if not bot.hexa:
        bot.chassis = chassis(bot.asset)
    return bot


def prepare(platform, state, view, points, mask, raw, dimensions, front, voxel=0.003, *, endpoint, select_impl):
    """Return the original row and symmetry, or a logged abstention."""
    bot = robot(platform)
    cfg = PROFILES[platform]
    B = pose(state[0])
    q0 = np.asarray(state[1], dtype=float)
    if q0.shape != (len(bot.limits),) or not np.isfinite(q0).all():
        raise ValueError("Bad measured arm state")
    axes = view.optical_to_local
    cloud = points @ axes.T + view.origin
    endpoint.start(bot, q0, B, cfg, cloud, voxel)
    return select_impl(bot, B, q0, view, points, mask, raw, dimensions, front, endpoint)


def paper(bot, B, q0, view, points, mask, raw, dimensions, front, endpoint):
    axes = view.optical_to_local
    cloud = points @ axes.T + view.origin
    cfg = PROFILES["fa_hexa" if bot.hexa else "quad_panda"]
    limits = dimensions["min_aperture"], dimensions["max_aperture"]
    height0 = 0.0 if cfg["height"] == "floor" else float(np.median(cloud[~mask, 2]))
    if not np.isfinite(height0):
        raise ValueError("Missing support height")
    tool, links = bot.fk(q0)
    fixed = {n: np.linalg.inv(tool) @ links[n] for n in bot.names[-3:]}
    items = []
    details = []
    solutions = {}
    diameter = float(np.linalg.norm(bot.limits[:, 1] - bot.limits[:, 0]))
    report = {
        "count": len(raw),
        "height_reference_m": height0,
        "joint_diameter": diameter,
        "variants": details,
        "selected": None,
    }
    for i, row in enumerate(raw):
        if not np.isfinite(row).all():
            raise ValueError("Nonfinite GPD row")
        if row[12] <= 0 or not limits[0] <= row[13] <= limits[1]:
            continue
        rot = Rotation.from_matrix(axes @ row[3:12].reshape(3, 3)).as_matrix()
        tcp = view.origin + axes @ row[:3] - front * rot[:, 0]
        for flip in (False, True):
            goal = tf(rot @ np.diag([1, -1, -1]) if flip else rot, tcp)
            uid = 2 * i + int(flip)
            info = {"rank": i + 1, "flip": flip, "ik": 0, "clear": 0, "score": float(row[12])}
            details.append(info)
            hit = endpoint.checker.hit({n: goal @ m for n, m in fixed.items()})
            if hit:
                info["hand_hit"] = hit
                continue
            qs = []
            branches = endpoint.inverse.solve(goal)
            for q, base, links in branches:
                info["ik"] += 1
                hits = endpoint.collision(bot, base, links)
                if hits:
                    info.setdefault("collisions", []).append(hits)
                    continue
                qs.append(tuple(q))
                solutions[uid, tuple(q)] = (base, goal)
            info["clear"] = len(qs)
            items.append(
                Candidate(uid, float(row[13]), tuple(-rot[:, 0]), float(tcp[2] - height0), tuple(qs))
            )
    heights = [c.hand_height_m for c in items if c.solutions]
    report["feasible_variants"] = len(heights)
    if not heights:
        report["reason"] = "no_positive_class" if not details else "no_collision_free_solution_found"
        return report
    report["zmax_m"] = max(heights)
    w = select(items, gravity=(0, 0, -1), nominal_joints=q0, joint_diameter=diameter, width_limits=limits)[
        0
    ]
    idx, flip = divmod(w.source_id, 2)
    base, goal = solutions[w.source_id, w.joints]
    report["selected"] = {
        "rank": idx + 1,
        "flip": bool(flip),
        "raw": raw[idx].tolist(),
        "goal": goal.tolist(),
        "base": base.tolist(),
        "q": list(w.joints),
        "direction": w.direction_factor,
        "joint": w.joint_factor,
        "height": w.height_factor,
        "product": w.score,
    }
    return report


class Endpoint:
    def __init__(self):
        from .collision import Checker

        self.root = Path(os.environ.get("GPD_OPENRAVE_ROOT", ROOT / "external/gpd-openrave"))
        if not self.root.is_absolute():
            raise ValueError("GPD_OPENRAVE_ROOT must be absolute")
        self.checker = Checker(self.root)

    def start(self, bot, q0, base, cfg, cloud, voxel):
        from .kinematics import Inverse

        self.inverse = Inverse(self.root / "bin", bot, q0, base, cfg)
        self.checker.start(bot, cloud, voxel)

    def collision(self, bot, base, links):
        poses = {n: base @ links[n] for n in bot.mesh}
        poses.update({n: base @ t for n, _, t in getattr(bot, "chassis", ())})
        hit = self.checker.hit(poses)
        return [hit] if hit else []


def solve(*args, selector, **kwargs):
    if selector == "gpd":
        select_impl = paper
    elif selector == "gpd_amg":
        from .amg import select_live
        select_impl = select_live
    else:
        raise ValueError(selector)
    engine = Endpoint()
    try:
        report = prepare(*args, **kwargs, endpoint=engine, select_impl=select_impl)
        report.update(ik="IKFast Rotation3D + level-base FK", collision="OpenRAVE ODE + point containment",
                      obstacle_cube_m=0., free_grid="measured + 15 Sobol", selector=selector)
        return report
    finally:
        engine.checker.close()
