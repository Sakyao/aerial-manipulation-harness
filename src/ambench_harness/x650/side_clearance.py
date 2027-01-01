"""Offline distances from recorded X650 joint poses to side-task colliders.

MuJoCo supplies a signed primitive-distance query only. No dynamics are stepped,
no contacts or forces are inferred, and the task outcome is not recomputed.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .flight import HZ
from .model import ARM_JOINTS, GRIPPER_JOINTS, TILT_JOINTS, ROTOR_JOINTS, X650Model, _origin

DOOR = "/World/SlidingDoor"
PULL = DOOR + "/Pull"
TOL = 1.e-9


@dataclass
class Shape:
    name: str
    group: str
    kind: str
    size: np.ndarray  # box half-extents or cylinder radius and half-height
    pose: np.ndarray  # static (4,4) or measured (n,4,4)

    def bounds(self):
        if self.kind == "box":
            half = np.abs(self.pose[..., :3, :3]) @ self.size
        elif self.kind == "cylinder":
            axis = self.pose[..., :3, 2]
            half = self.size[0]*np.sqrt(np.maximum(0., 1.-axis**2)) + self.size[1]*np.abs(axis)
        else:
            raise ValueError(f"Unsupported primitive {self.kind}")
        return self.pose[..., :3, 3], half


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pose(a, name):
    q = a[name]
    _require(q.shape == (len(a["t"]), 7) and np.isfinite(q).all() and
             np.allclose(np.linalg.norm(q[:, 3:], axis=1), 1., atol=1.e-5, rtol=0), f"Invalid {name} pose")
    T = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    T[:, :3, :3] = Rotation.from_quat(q[:, 3:]).as_matrix()
    T[:, :3, 3] = q[:, :3]
    return T


def _links(model, a):
    """Vectorized URDF FK. Keep the separate measured left and right travels."""
    frames = {"base_link": _pose(a, "base")}
    q = {}
    for field, names in (("arm", ARM_JOINTS), ("tilt", TILT_JOINTS), ("fingers", GRIPPER_JOINTS)):
        data = a[field]
        _require(data.shape == (len(a["t"]), len(names)) and np.isfinite(data).all(), f"Invalid {field}")
        q.update(zip(names, data.T))
    for name, parent, child, origin, kind, axis in model._chain:
        T = frames[parent] @ origin
        if kind == "prismatic":
            T[:, :3, 3] += (T[:, :3, :3] @ axis)*q[name][:, None]
        elif name in ROTOR_JOINTS:
            # Rotation about the symmetry axis of the URDF rotor disk is immaterial.
            _require(np.allclose(np.abs(axis), [0., 0., 1.]), "Unknown rotor spin axis")
        elif kind in ("revolute", "continuous"):
            T[:, :3, :3] = T[:, :3, :3] @ Rotation.from_rotvec(q[name][:, None]*axis).as_matrix()
        elif kind != "fixed":
            raise ValueError(f"Unknown joint type {kind}")
        frames[child] = T
    return frames


def _robot(model, frames):
    for link in ET.parse(model.path).findall("link"):
        name = link.get("name")
        for part in link.findall("collision"):
            label = part.get("name", name)
            origin = _origin(part)
            shape = part.find("geometry")[0]
            if shape.tag == "box":
                size = np.fromstring(shape.get("size"), sep=" ")/2
            elif shape.tag == "cylinder":
                size = np.array([float(shape.get("radius")), float(shape.get("length"))/2])
            else:
                raise ValueError(f"Unknown URDF shape {shape.tag}")
            if name.startswith("rotor_"):
                _require(shape.tag == "cylinder" and np.allclose(origin[:2, 2:], 0.), "Non-axial rotor")
                group = "rotor"
            elif label.startswith("skid_"):
                group = "skid"
            elif name.startswith("gripper_finger"):
                group = "finger"
            elif name == "arm_wrist_link":
                group = "wrist"
            elif name.startswith("arm_link"):
                group = "arm"
            else:
                group = "airframe"
            yield Shape(label, group, shape.tag, size, frames[name] @ origin)


def _stage(case, report):
    """Rebuild only the fixture hierarchy with the same native USD generators."""
    from pxr import Usd, UsdGeom
    from ..unified import interiors, kitchen, missions

    job = case["job"]
    _require(case["platform"] == "x650_tilt" and case["seed"] == report["seed"], "Platform or seed mismatch")
    if job.startswith("I"):
        from . import high_lamp
        high_lamp.check_report(case, report)
        return high_lamp.build(case)
    _require(job in ("K2", "K3", "A2", "A3") and case["mode"] == "native", "Unsupported native case")
    order = missions.order_for(case)
    _require(case["family"] == report["family"] and case["zone"] == missions.JOBS[job][0] and
             report["receiver"] == order.receiver and list(order.destination) == report["destination"]
             == case["destination"], "Scene and case disagree")
    _require(set(report["objects"]) == {"/World/"+key for key in case["layout"]}, "Object list mismatch")
    for key, row in case["layout"].items():
        dims = 3 if job.startswith("A") else 2
        _require(np.allclose(report["objects"]["/World/"+key][:dims], row[:dims], atol=1.e-6, rtol=0),
                 "Scene layout mismatch")
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    kit = interiors.Set(stage)
    if job.startswith("K"):
        wood = Path(__file__).resolve().parents[3] / (
            "benchmarks/ambench/source/ambench/ambench/assets/objects/configuration/materials/light-wood.png")
        kitchen.kitchen(kit, wood, job=job, initial=case.get("initial_open_m", 0.))
        interiors.pantry(kit)
    else:
        interiors.shell(kit, case["zone"])
        extras = interiors.orchard(kit, case["seed"], *[p[:3] for p in case["layout"].values()])
        _require(not extras, "Unsupported extra citrus colliders")
    missions.build_receiver(kit, order)
    return stage


def _fixtures(stage, case, a):
    from pxr import UsdGeom, UsdPhysics

    door = _pose(a, "SlidingDoor") if case["job"] == "K3" else None
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        path = str(prim.GetPath())
        if path.startswith(("/World/old_lamp/", "/World/new_lamp/")):
            continue  # mobile payloads
        moving = path.startswith(DOOR + "/")
        # Include every static fixture, also those authored outside the Set scope.
        if not moving:
            parent = prim
            while parent and not parent.IsPseudoRoot():
                _require(not parent.HasAPI(UsdPhysics.RigidBodyAPI), f"Unclassified collider {path}")
                parent = parent.GetParent()
        xform = UsdGeom.Xformable(prim)
        if moving:
            _require(door is not None and str(prim.GetParent().GetPath()) == DOOR, "Unknown sliding door")
            T = np.array(xform.GetLocalTransformation()).T.copy()
        else:
            T = np.array(xform.ComputeLocalToWorldTransform(0)).T.copy()
        scale = np.linalg.norm(T[:3, :3], axis=0)
        T[:3, :3] /= scale
        _require(np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1.e-6), "Sheared fixture")
        kind = "box"
        if prim.IsA(UsdGeom.Mesh):
            # Kitchen wood panels are closed rectangular meshes.
            points = np.unique(np.array(prim.GetAttribute("points").Get(), float), axis=0)
            low, high = points.min(axis=0), points.max(axis=0)
            _require(len(points) == 8 and np.all((points == low) | (points == high)), "Non-box mesh")
            T[:3, 3] += T[:3, :3] @ ((low+high)*scale/2)
            size = (high-low)*scale/2
        elif prim.IsA(UsdGeom.Cube):
            size = scale*float(prim.GetAttribute("size").Get())/2
        elif prim.IsA(UsdGeom.Cylinder) or prim.IsA(UsdGeom.Capsule):
            # Use a local Z cylinder for all USD axis conventions.
            axis = prim.GetAttribute("axis").Get()
            _require(axis in ("X", "Y", "Z"), "Unknown cylinder axis")
            order = np.roll(np.arange(3), 2 - "XYZ".index(axis))
            scale = scale[order]
            T[:3, :3] = T[:3, order]
            _require(np.isclose(scale[0], scale[1]), "Elliptical rod")
            size = np.array([float(prim.GetAttribute("radius").Get())*scale[0],
                             float(prim.GetAttribute("height").Get())*scale[2]/2])
            if prim.IsA(UsdGeom.Capsule):
                # Conservative enclosing cylinder, including both rounded ends.
                size[1] += float(prim.GetAttribute("radius").Get())*scale[2]
            kind = "cylinder"
        else:
            raise ValueError(f"Unsupported collider {path}")
        yield Shape(path, "door" if moving else "static", kind, size, door @ T if moving else T)


def _protected(case, report, a):
    """Conservative fruit boxes. Recorded vertices are in nominal world axes."""
    if not case["job"].startswith("A"):
        return
    names = case["protected_fruit"]
    _require(set(names) == set(report["objects"])-set(case["targets"]), "Incomplete protected fruit list")
    for name in names:
        points = np.asarray(report["support_vertices"][name], float)
        _require(points.ndim == 2 and points.shape[1] == 3 and len(points) >= 4 and
                 np.isfinite(points).all(), "Invalid fruit hull")
        low, high = points.min(axis=0), points.max(axis=0)
        T = _pose(a, name.rsplit("/", 1)[1])
        nominal = Rotation.from_quat(np.roll(report["rotations"][name], -1)).as_matrix()
        T[:, :3, 3] += T[:, :3, :3] @ (np.asarray(report["anchors"][name])+nominal.T @ ((low+high)/2))
        T[:, :3, :3] = T[:, :3, :3] @ nominal.T
        yield Shape(name, "protected_fruit_bound", "box", (high-low)/2, T)


def _query(shapes):
    """Use MuJoCo's native distance kernel with externally supplied world poses."""
    import mujoco

    geoms = []
    for shape in shapes:
        _require(np.isfinite(shape.size).all() and np.all(shape.size > 0.), "Invalid collider size")
        size = " ".join(map(str, shape.size))
        geoms.append(f'<geom type="{shape.kind}" size="{size}"/>')
    xml = '<mujoco><option ccd_tolerance="1e-10" ccd_iterations="100"/><worldbody>'
    model = mujoco.MjModel.from_xml_string(xml+"".join(geoms)+"</worldbody></mujoco>")
    data = mujoco.MjData(model)

    def distance(i, j, tick):
        for index in (i, j):
            pose = shapes[index].pose
            T = pose if pose.ndim == 2 else pose[tick]
            data.geom_xpos[index] = T[:3, 3]
            data.geom_xmat[index] = T[:3, :3].ravel()
        result = mujoco.mj_geomDistance(model, data, i, j, 100., None)
        _require(np.isfinite(result) and result < 100., "Unresolved distance")
        return result

    return distance


def _scan(robot, fixtures, a):
    shapes = robot+fixtures
    bounds = [part.bounds() for part in shapes]
    distance = _query(shapes)
    nearest, hits = {}, []
    queries = 0
    pushing = (a["phase"] == "access") & (a["segment"] == "push") & (a["cycle"] == 0)
    for i, part in enumerate(robot):
        p, r = bounds[i]
        for j, fixture in enumerate(fixtures, len(robot)):
            q, s = bounds[j]
            # Positive axis gaps are lower bounds. Intersecting bounds always
            # go to the narrow phase, irrespective of any previous negative gap.
            lower = np.max(abs(p-q)-r-s, axis=1)
            groups = {fixture.group: None}
            if fixture.name == PULL and part.name == "gripper_finger_left":
                groups = {"door": ~pushing, "intended_push": pushing}
            for group, selected in groups.items():
                gap = lower if selected is None else np.where(selected, lower, np.inf)
                key = group, part.group
                best = nearest.get(key, {}).get("distance_m", np.inf)
                first = int(np.argmin(gap))
                if not np.isfinite(gap[first]) or gap[first] > max(0., best)+TOL:
                    continue
                first_distance = distance(i, j, first)
                indices = np.flatnonzero(gap <= max(0., min(best, first_distance))+TOL)
                values = np.array([first_distance if k == first else distance(i, j, k) for k in indices])
                queries += len(indices)
                positive = gap[indices] > 0.
                _require(len(indices) and np.all(values[positive] >= gap[indices][positive]-1.e-7),
                         "Distance contradicts broad phase")
                k = int(values.argmin())
                tick = int(indices[k])
                event = dict(part=part.name, fixture=fixture.name, group=group, tick=tick,
                             time_s=float(a["t"][tick]), phase=str(a["phase"][tick]),
                             segment=str(a["segment"][tick]), cycle=int(a["cycle"][tick]),
                             distance_m=float(values[k]))
                if values[k] < best:
                    nearest[key] = event
                nonpositive = indices[values <= 0.]
                if len(nonpositive):
                    hits.append(dict(**event, samples=len(nonpositive), first_tick=int(nonpositive[0]),
                                     last_tick=int(nonpositive[-1])))
    by_group = {}
    for (group, part), event in nearest.items():
        by_group.setdefault(group, {})[part] = event
    def closest(items):
        return min(items, key=lambda row: row["distance_m"], default=None)

    minima = {group: closest(rows.values()) for group, rows in by_group.items()}
    primary = closest(row for group, row in minima.items() if group in ("static", "door"))
    return dict(minimum_non_push=primary, minima=minima, by_robot_group=by_group,
                nonpositive_pairs=hits, distance_queries=queries)


def inspect(directory):
    """Read a single unmodified log. The result contains no success flag."""
    import mujoco
    import pxr.Usd

    directory = Path(directory)
    case = json.loads((directory/"case.json").read_text())
    report = json.loads((directory/"scene.json").read_text())
    with np.load(directory/"states.npz", allow_pickle=False) as archive:
        a = {key: archive[key] for key in archive.files}
    n = len(a["t"])
    _require(n > 0 and a["t"].shape == (n,) and np.allclose(a["t"], np.arange(n)/HZ, atol=1.e-9, rtol=0),
             "Missing or repeated physics ticks")
    for field in ("phase", "segment", "cycle"):
        _require(a[field].shape == (n,), f"Invalid {field}")
    _require(a["cycle"].dtype.kind in "iu" and a["cycle"][0] == 0
             and np.isin(np.diff(a["cycle"]), [0, 1]).all(), "Invalid cycle sequence")
    result = directory / "result.json"
    if result.exists():
        recorded = json.loads(result.read_text())
        _require((recorded["job"], recorded["seed"], recorded["ticks"], recorded["hz"]) ==
                 (case["job"], case["seed"], n, HZ), "Wrong run or truncated log")
    model = X650Model("tilt")
    frames = _links(model, a)
    error = np.max(np.abs(frames["gripper_tcp_link"]-_pose(a, "tcp")))
    _require(error < 1.e-6, "Recorded TCP disagrees with measured joint FK")
    robot = list(_robot(model, frames))
    fixtures = list(_fixtures(_stage(case, report), case, a))
    fixtures.extend(_protected(case, report, a))
    _require(any(f.group == "static" for f in fixtures), "No static fixtures")
    if case["job"] == "K3":
        _require({f.name for f in fixtures if f.group == "door"} == {PULL, DOOR+"/Panel"}, "Incomplete door")
    sources = [directory/key for key in ("case.json", "scene.json", "states.npz")]
    sources.extend([model.path, Path(__file__)])
    if result.exists():
        sources.append(result)
    return dict(directory=str(directory), job=case["job"], seed=case["seed"], ticks=n, hz=HZ,
                recorded_cycles=int(a["cycle"][-1])+1,
                sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
                robot_parts=len(robot), fixture_parts=len(fixtures), max_fk_difference=float(error),
                max_abs_tilt_rad=float(np.max(abs(a["tilt"]))), run_length_checked=result.exists(),
                geometry_source="local URDF and regenerated native USD fixtures",
                usd_version=list(pxr.Usd.GetVersion()), distance_kernel="mujoco "+mujoco.__version__,
                scope="recorded ticks only, no force, dynamics, moving payload or self-collision",
                exclusions="No settling interval, between-tick motion, contact offsets or visual-only geometry",
                expected_pair="K3 gripper_finger_left against SlidingDoor/Pull only in cycle=0 access/push",
                original_usd_verified=False, reported_usd_sha256=report.get("layer_sha256"),
                **_scan(robot, fixtures, a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([inspect(path) for path in args.directories], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
