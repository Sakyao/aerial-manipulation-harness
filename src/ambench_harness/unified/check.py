"""Offline FA-Hexa geometry and projection checks. Does not start Kit or evaluate policies."""

import argparse
import json
from pathlib import Path
from itertools import product

import numpy as np

from . import POS_MIN, POS_MAX, assembly, robot_model
from .missions import order_for
from .scene import build


def frame_fraction(camera, points):
    """Maximum absolute projection in half-frame units for the 960 x 720 overview."""
    eye = np.asarray(camera["eye"], dtype=float)
    fwd = np.asarray(camera["focus"]) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    relative = np.asarray(points) - eye
    z = relative @ fwd
    if min(z) <= 0:
        return None
    screen = relative @ np.column_stack((right, up / .75))
    return float(np.max(np.abs(screen / z[:, None])) * 40 / 20.955)


def delivery_route(case, target, local):
    from scipy.spatial.transform import Rotation
    from .missions import motion

    # Nominal centred pick for camera coverage only. Match the FA-Hexa
    # EndEffectorCfg and walk the same post-pick goals as the runner.
    tip = np.array([.18, 0., 0.])
    wrist = Rotation.from_matrix(local[:3, :3])
    pickup = target - wrist.apply(tip)
    lifted = pickup + .14 * np.array(case["axis"])
    route = [pickup, lifted]
    goal = np.r_[lifted, np.roll(wrist.as_quat(), 1), -1.]
    for phase in ("carry", "lower", "open", "retreat"):
        commands = motion(case, phase, goal, tip)
        goal = commands[-1]
        route.extend(x[:3] for x in commands)
    return route


def inspect(report, cases):
    model = robot_model()
    bounds = {name: np.array(list(product(*zip(mesh.min(axis=0), mesh.max(axis=0)))))
              for name, mesh in model.mesh.items()}
    rows = []
    standards = {}
    for case in cases:
        arm = np.deg2rad(case["arm_init_deg"])
        local, links = model.fk(arm)
        scene = report["scenes"][case["scene"]]
        target = np.array(scene["objects"][case["target"]])
        job = case["job"]
        if job == "K3":
            from .sequence import door_route
            route = [np.array(door_route()[-1])]
        else:
            route = [target + case["tool_offset_m"]]
        order = order_for(case)
        dest = np.array(order.destination)
        spawn = route[0]
        if job == "I2":
            # The oblique reset is for recognition. Grasp and delivery start overhead.
            route = [np.array(assembly.PIN_VIEW), assembly.PIN_CLEAR]
        route.extend(delivery_route(case, target, local))
        if job == "K3":
            spawn = np.array(door_route(case["initial_open_m"])[0])
            route.extend(door_route(case["initial_open_m"])[:-1])
        if job == "A3":
            from .sequence import return_route
            for index, name in enumerate(case["targets"][1:], 1):
                route.extend(return_route(index, case["inspection_lanes"]))
                fruit = np.array(scene["objects"][name])
                route.extend(delivery_route(dict(case, target=name), fruit, local))
        if job in ("I2", "I3"):
            station = np.array(assembly.PIN_VIEW)
            pin = np.array(scene["objects"][assembly.PIN])
            survey_arm = np.deg2rad(case.get("survey_arm_deg", assembly.SURVEY_ARM))
            survey, survey_links = model.fk(survey_arm)
            survey_base = assembly.PIN_SURVEY-survey[:3, 3]
        if job == "I3":
            route.extend([assembly.PLATE_VIEW, assembly.PIN_CLEAR, station])
            route.extend(delivery_route(dict(case, task="pin", target=assembly.PIN), pin, local))
        bases = np.asarray(route) - local[:3, 3]
        # Native FA-Hexa wrist, +X optical axis and 19.6 mm focal length.
        ray = local[:3, :3].T @ (target - route[0]) - [.08, 0., .04]
        edge = max(abs(ray[1:])) * 39.2 / (ray[0] * 20.955) if ray[0] > 0 else None
        points = [target, target + .14 * np.array(case["axis"])]
        poses = [(links, bases)]
        if job in ("I2", "I3"):
            poses.append((survey_links, [survey_base]))
            bases = np.vstack((bases, survey_base))
        for link_poses, positions in poses:
            for name, transform in link_poses.items():
                corners = bounds[name]
                relative = corners @ transform[:3, :3].T + transform[:3, 3]
                for base in positions:
                    points.extend(base + relative)
        half = np.array([order.half_side, order.half_side, order.rim])
        points.extend(dest + np.array(list(product(*zip(-half, half)))))
        overview = frame_fraction(scene["overview"], points)
        initial = survey if "survey_arm_deg" in case else local
        row = dict(overview_fraction=overview, case=case["id"], base_m=(spawn-initial[:3, 3]).tolist(),
                   tool_above_base_m=float(initial[2, 3]), center_fraction=edge,
                   joint_margin_rad=float(np.min(np.minimum(arm-model.limits[:, 0], model.limits[:, 1]-arm))),
                   workspace_margin_m=float(np.min(np.minimum(bases-POS_MIN, POS_MAX-bases))))
        ok = (overview is not None and overview < 1 and edge is not None and edge < 1
              and row["joint_margin_rad"] > 0 and row["workspace_margin_m"] > 0)
        size = np.array(scene["sizes"][case["target"]])
        corners = target + np.array(list(product(*zip(-size/2, size/2))))
        rays = (corners - route[0]) @ local[:3, :3] - [.08, 0., .04]
        fit = float(np.max(np.abs(rays[:, 1:]) / rays[:, :1]) * 39.2 / 20.955)
        row["target_bounds_fraction"] = fit
        ok = ok and min(rays[:, 0]) > 0 and fit < 1
        if job in ("I2", "I3"):
            # The 1.08 m workbench ends at x = -0.54 m. Check the base's
            # collision envelope at both nominal poses before crossing the edge.
            front = max(survey_base[0], assembly.PIN_CLEAR[0]-local[0,3]) + bounds[model.base][:,0].max()
            row["pin_aisle_clearance_m"] = float(-.54-front)
            ok = ok and front < -.54
            size = np.array(scene["sizes"][assembly.PIN])
            corners = pin + np.array(list(product(*zip(-size/2, size/2))))
            rays = (corners - station) @ local[:3, :3] - [.08, 0., .04]
            fit = float(np.max(np.abs(rays[:, 1:]) / rays[:, :1]) * 39.2 / 20.955)
            row["pin_bounds_fraction"] = fit
            ok = ok and min(rays[:, 0]) > 0 and fit < 1
            rays = (corners - assembly.PIN_SURVEY) @ survey[:3, :3] - [.08, 0., .04]
            fit = float(np.max(np.abs(rays[:, 1:]) / rays[:, :1]) * 39.2 / 20.955)
            row["pin_survey_bounds_fraction"] = fit
            ok = (ok and min(rays[:, 0]) > 0 and fit < 1 and .1 <= survey[2, 3] <= 2.5
                  and np.all(survey_arm > model.limits[:, 0]) and np.all(survey_arm < model.limits[:, 1]))
        if job in ("A2","A3") and "orchard_audit" in scene:
            row["orchard_audit"] = scene["orchard_audit"]
            ok = ok and not scene["orchard_audit"]["errors"]
        if job == "A3":
            fractions = []
            for index, name in enumerate(case["targets"][1:], 1):
                size_i = np.asarray(scene["sizes"][name])
                corners = scene["objects"][name] + np.array(list(product(*zip(-size_i/2, size_i/2))))
                rays = (corners-return_route(index, case["inspection_lanes"])[-1]) @ local[:3, :3] - [.08, 0., .04]
                fit = float(np.max(np.abs(rays[:, 1:]) / rays[:, :1]) * 39.2 / 20.955)
                fractions.append(fit)
                ok = ok and min(rays[:, 0]) > 0 and fit < 1
            row["next_fruit_fractions"] = fractions
        if case.get("mode") == "standard":
            # Compare the actual composed anchor, orientation and dimensions, not just the seed.
            signature = [scene[k] for k in ("objects", "sizes", "anchors", "rotations", "destination")]
            signature += [row["base_m"], arm.tolist(), route[0].tolist(), case["axis"]]
            row["matched_standard"] = standards.setdefault(case["seed"], signature) == signature
            ok = ok and row["matched_standard"]
        if case["level"] == "L1":
            # Require the complete XY bounding box to rest on the island, clear of the recess.
            x, y = target[:2]
            dx, dy = np.array(scene["sizes"][case["target"]][:2]) / 2
            edge_clearance = min(.70 - abs(x) - dx, 1.375 - abs(y) - dy)
            sink_clearance = max(.17 - x - dx, abs(y) - dy - .36)
            if case["zone"] == "breakfast":
                row.update(island_margin_m=float(edge_clearance), basin_margin_m=float(sink_clearance))
                ok = ok and sink_clearance > 0
            row["support_margin_m"] = float(edge_clearance)
            ok = ok and edge_clearance > 0
        row["receiver"] = scene["receiver"]
        ok = ok and scene["receiver"] == order.receiver and scene["destination"] == case["destination"]
        if order.receiver == "shelf_tray":
            from .missions import BAY_Y, SHELF_FRONT, SHELF_TOP
            margin = min(target[0]-size[0]/2-SHELF_FRONT, 2.63-target[0]-size[0]/2,
                         .24-abs(target[1]-BAY_Y)-size[1]/2, 1.85-target[2]-size[2]/2-.14)
            row["shelf_margin_m"] = float(margin)
            ok = ok and margin > 0 and abs(target[2]-size[2]/2-SHELF_TOP-.002) < .0001
        if order.receiver == "tray":
            row["pickup_clearance_m"] = float(max(abs(target[:2]-dest[:2])-size[:2]/2)-order.half_side-.01)
            ok = ok and row["pickup_clearance_m"] > 0 and max(size[:2]) < 2*order.half_side
            x, y, _ = case["destination"]
            pad = order.half_side+.01
            margin = min(.70-abs(x), 1.375-abs(y))
            if case["zone"] == "breakfast":
                margin = min(margin, max(.17-x, abs(y)-.36))
            row["landing_margin_m"] = margin - pad
            ok = ok and row["landing_margin_m"] > 0
        row["mpc_height_ok"] = bool(.1 <= local[2, 3] <= 2.5)
        rows.append(dict(row, passed=bool(ok and row["mpc_height_ok"])))
    return rows


def inspect_receiver(stage, order):
    """Inspect composed collision geometry independently of the scene metadata."""
    from pxr import UsdGeom, UsdPhysics
    cache = UsdGeom.BBoxCache(0, ["default", "render"])
    solids = []
    for prim in stage.Traverse():
        if (prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                and prim.IsA(UsdGeom.Gprim) and str(prim.GetPath()).startswith("/World/Set/")):
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            solids.append((np.array(box.GetMidpoint()), np.array(box.GetSize()), prim))
    x, y, z = order.destination
    errors = []

    def require(label, center, size, shape=UsdGeom.Cube):
        for point, extent, prim in solids:
            if (prim.IsA(shape) and np.max(abs(point-center)) < .0001
                    and np.max(abs(extent-size)) < .0001):
                return
        errors.append(f"Missing collision geometry for {label} at {center}")

    if order.receiver == "shelf_tray":
        from .missions import BAY_Y, DOOR, DOOR_ORIGIN, DOOR_TRAVEL, SHELF_FRONT, SHELF_TOP
        require("kitchen counter", [2.325, -.40, .905], [.65, 3.80, .03], UsdGeom.Mesh)
        require("shelf", [2.45, -1.04, 1.403], [.40, 1.04, .026])
        require("ceiling", [2.45, -1.04, 1.863], [.40, 1.04, .026])
        require("back", [2.64, -1.04, 1.633], [.02, 1.04, .434])
        for side in (-1.55, -1.04, -.53):
            require("jamb", [2.44, side, 1.633], [.38, .02, .434])
        if (abs(z-.012-.92) > .0001 or
                min(x-2., 2.65-x, y+2.30, 1.50-y) < order.half_side+.01):
            errors.append("Tray is not supported by kitchen counter")

        def blocked(low, high):
            return any(np.all(point+extent/2 > low) and np.all(point-extent/2 < high)
                       for point, extent, _ in solids)

        # The wall must have a physical opening, not a solid block behind visible boards.
        if blocked([SHELF_FRONT-.28, BAY_Y-.20, SHELF_TOP+.002], [2.62, BAY_Y+.20, 1.84]):
            errors.append("Blocked wall bay")
        door = stage.GetPrimAtPath(DOOR)
        if order.operation == "open_retrieve":
            rail = UsdPhysics.PrismaticJoint.Get(stage, DOOR+"Rail")
            if (not door or not door.HasAPI(UsdPhysics.RigidBodyAPI) or not rail
                    or rail.GetBody1Rel().GetTargets() != [door.GetPath()]
                    or rail.GetAxisAttr().Get() != "Y" or rail.GetLowerLimitAttr().Get() != 0
                    or abs(rail.GetUpperLimitAttr().Get()-DOOR_TRAVEL) > .0001
                    or not all(UsdPhysics.CollisionAPI.Get(stage, DOOR+"/"+part)
                               for part in ("Panel", "Pull"))):
                errors.append("Invalid sliding door")
            else:
                for rail_height in (1.394, 1.872):
                    require("rail", [DOOR_ORIGIN[0], -1.04, rail_height], [.07, 1.04, .018])
                origin = np.array(UsdGeom.Xformable(door).ComputeLocalToWorldTransform(0).ExtractTranslation())
                gap = origin[1]-DOOR_ORIGIN[1]
                if not -.0001 <= gap <= .1201 or not np.allclose(origin[[0,2]], np.array(DOOR_ORIGIN)[[0,2]]):
                    errors.append("Invalid initial opening")
                for part, offset, extent in (("Panel", [0., 0., 0.], [.022, .516, .452]),
                                             ("Pull", [-.055, -.175, 0.], [.088, .026, .18])):
                    prim = stage.GetPrimAtPath(DOOR+"/"+part)
                    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                    if (not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                            or not np.allclose(box.GetMidpoint(), np.add(origin, offset))
                            or not np.allclose(box.GetSize(), extent)
                            or blocked(np.array(box.GetMin()), np.add(box.GetMax(), [0., DOOR_TRAVEL-gap, 0.]))):
                        errors.append(f"Invalid or obstructed sliding {part}")
        elif door:
            errors.append("Unexpected door in open shelf")
    if order.receiver == "jig":
        from . import assembly as a
        for offset, extent in a.hollow(.155, .134, z-a.BENCH, a.BORE):
            require("open socket", np.add([x, y, (z+a.BENCH)/2], offset), extent)
        for label, center, size, _ in a.pin_stand():
            require(label, center, size)
        # Free central channel facing the wrist, and the entire open-jaw approach above it.
        fx, fy, fz = a.FEED
        corridors = (
            ("Blocked shaft view", [fx-.24, fy-.011, fz], [fx+.011, fy+.011, a.SUPPORT_Z+.08]),
            ("Blocked jaw approach", [fx-.032, fy-.067, a.SUPPORT_Z+.001], [fx+.032, fy+.067, 1.36]),
        )
        for center, size, _ in solids:
            low, high = center-size/2, center+size/2
            if (high[2] > a.BENCH+.0001 and low[2] < z+.042
                    and np.all(low[:2] < np.array([x,y])+a.BORE/2-.0001)
                    and np.all(high[:2] > np.array([x,y])-a.BORE/2+.0001)):
                errors.append("Blocked socket")
            for message, start, end in corridors:
                if np.all(low < end) and np.all(high > start):
                    errors.append(message)
        for path, count in ((a.PLATE,4), (a.PIN,len(a.PIN_SECTIONS))):
            root = stage.GetPrimAtPath(path)
            if (not root or not root.HasAPI(UsdPhysics.RigidBodyAPI) or
                    UsdPhysics.RigidBodyAPI(root).GetKinematicEnabledAttr().Get() or
                    not UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get() or
                    sum(p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                        for p in root.GetChildren()) != count):
                errors.append(f"Invalid movable part {path}")
        bottom = -a.PIN_H/2
        for name, radius, height, _ in a.PIN_SECTIONS:
            path = a.PIN+"/"+name
            if name in a.BANDS:
                part = UsdGeom.Mesh.Get(stage, path)
                hull = UsdPhysics.MeshCollisionAPI.Get(stage, path)
                expected = a.grip_points(radius, height)
                points = part.GetPointsAttr().Get() if part else None
                valid = (hull and hull.GetApproximationAttr().Get() == "convexHull" and
                         points is not None and len(points) == len(expected) and
                         np.allclose(points, expected) and part.GetSubdivisionSchemeAttr().Get() == "none")
            else:
                part = UsdGeom.Cylinder.Get(stage, path)
                valid = (part and part.GetAxisAttr().Get() == "Z" and
                         np.allclose([part.GetRadiusAttr().Get(), part.GetHeightAttr().Get()], [radius, height]))
            if (not valid or
                    not np.allclose(part.GetLocalTransformation().ExtractTranslation(), [0.,0.,bottom+height/2])):
                errors.append(f"Invalid pin section {name}")
            bottom += height
        return errors
    a, h = order.half_side, order.rim
    pitch = 2*a+.01
    require("floor", [x, y, z-.006], [pitch, 2*a+.02, .012])
    for side in (-1, 1):
        require("rim", [x, y+side*pitch/2, z+h/2], [pitch, .01, h])
        require("side", [x+side*pitch/2, y, z+h/2], [.01, 2*a, h])
    if order.receiver == "bin":
        count = 3 if order.operation == "continuous_harvest" else 1
        for name in ("lemon", "lemon_2", "lemon_3")[:count]:
            path = "/World/"+name
            joint = UsdPhysics.FixedJoint.Get(stage, path+"Joint")
            if (stage.GetPrimAtPath(path) and (not joint or joint.GetBreakForceAttr().Get() != 10.
                    or [str(v) for v in joint.GetBody1Rel().GetTargets()] != [path])):
                errors.append(f"Missing breakable stem {name}")
    elif stage.GetPrimAtPath("/World/lemonJoint"):
        errors.append("Loose fruit cannot have a stem")
    return errors


def inspect_orchard(stage, case, scene):
    """Conservative AABB checks at authored observation and jaw approach stations."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from .missions import observation_station
    blades = []
    for prim in stage.Traverse():
        if prim.GetName().startswith("Leaves_"):
            mesh = UsdGeom.Mesh(prim)
            xf = np.asarray(mesh.ComputeLocalToWorldTransform(0))
            blades.append((np.asarray(mesh.GetPointsAttr().Get()) @ xf[:3,:3] + xf[3,:3]).reshape(-1,27,3))
    if not blades:
        raise ValueError("No canopy in the orchard")
    leaves = np.concatenate(blades)
    lo, hi = leaves.min(axis=1), leaves.max(axis=1)
    objects = scene["objects"]
    errors, checks = [], []
    if set(objects) != set(case["targets"] + case["protected_fruit"]):
        errors.append("Missing fruit or inconsistent harvest list")
    for path in objects:
        fruit = stage.GetPrimAtPath(path)
        joint = UsdPhysics.FixedJoint.Get(stage,path+"Joint")
        if (not fruit or not joint or joint.GetBreakForceAttr().Get() != 10.
                or joint.GetBody1Rel().GetTargets() != [fruit.GetPath()]):
            errors.append(f"Invalid fruit attachment {path}")
            continue
        mesh = next(p for p in Usd.PrimRange(fruit) if p.HasAPI(UsdPhysics.CollisionAPI))
        binding = UsdShade.MaterialBindingAPI(mesh)
        green = str(binding.ComputeBoundMaterial()[0].GetPath()).endswith("/M719b27")
        if green != (path in case["protected_fruit"]):
            errors.append(f"Incorrect fruit colour {path}")
        if not binding.ComputeBoundMaterial("physics")[0].GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            errors.append(f"No physical material {path}")
    for index,path in enumerate(case["targets"]):
        center = np.array(objects[path])
        half = np.array(scene["sizes"][path])/2
        eye = np.array(observation_station(case["inspection_lanes"][index])) + [.08,0.,.04]
        # The eye-to-fruit convex hull is contained in this box, including all fruit corners.
        near = np.minimum(eye, center-half)-.01
        far = np.maximum(eye, center+half)+.01
        sight = int(np.count_nonzero(((lo<=far)&(hi>=near)).all(axis=1)))
        # Outer jaw half-span 66 mm plus clearance, from the wrist to just past the fruit.
        start, end = np.r_[eye[0],center[1:]-.076], center+[.075,.076,.076]
        swept = int(np.count_nonzero(((lo<=end)&(hi>=start)).all(axis=1)))
        for other,point in objects.items():
            if other != path:
                radius = np.array(scene["sizes"][other])/2
                if ((point-radius<=end)&(point+radius>=start)).all():
                    errors.append(f"Adjacent fruit blocks {path}")
        if sight or swept:
            errors.append(f"Foliage in the viewing or approach corridor of {path}")
        checks.append(dict(target=path, leaves_in_view_box=sight, leaves_in_jaw_box=swept))
    return dict(fruit_checks=checks, errors=errors)


def inspect_materials(path, order=None):
    """Inspect the composed stage, including referenced assets and invisible colliders."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    stage = Usd.Stage.Open(str(path))
    failures = []
    textures = set()
    counts = dict(colliders=0, proxies=0, materials=0, surfaces=0)
    for prim in stage.Traverse():
        collider = prim.HasAPI(UsdPhysics.CollisionAPI)
        if collider:
            counts["colliders"] += 1
            if prim.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
                counts["proxies"] += 1
        if prim.IsA(UsdShade.Material):
            counts["materials"] += 1
        if prim.IsA(UsdShade.Shader):
            tex = prim.GetAttribute("inputs:file")
            if tex and tex.Get():
                asset = tex.Get()
                if hasattr(asset, "resolvedPath"):
                    if not asset.resolvedPath:
                        failures.append(f"Missing texture {asset.path}")
                    else:
                        textures.add(asset.resolvedPath)
        if prim.IsA(UsdGeom.Mesh) and "Surface_" in prim.GetName():
            counts["surfaces"] += 1
            mesh = UsdGeom.Mesh(prim)
            uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if collider or not material or not uv or len(uv.Get()) != len(mesh.GetPointsAttr().Get()):
                failures.append(f"Invalid textured mesh {prim.GetPath()}")
    if not counts["materials"] or not counts["colliders"] or not textures:
        failures.append("Expected materials, textures and colliders")
    if order:
        failures.extend(inspect_receiver(stage, order))
    return dict(**counts, textures=len(textures), errors=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3] / "benchmarks/air_vla")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--seeds", nargs="+", type=int)
    options.add_argument("--cases", type=Path)
    args = parser.parse_args()
    from .missions import suite
    spec = json.loads((args.cases or Path(__file__).resolve().parents[3] / "configs/work-orders.json").read_text())
    if args.seeds:
        spec["seeds"] = args.seeds
    cases = suite(spec)
    args.output.mkdir(parents=True, exist_ok=False)
    report = build(args.root, args.output, cases)
    rows = inspect(report, cases)
    receivers = {c["scene"]: order_for(c) for c in cases}
    materials = {key: inspect_materials(args.output / "amg_generated" / f"{key}.usda", receivers.get(key))
                 for key in report["scenes"]}
    (args.output / "materials.json").write_text(json.dumps(materials, indent=2))
    for scene, values in materials.items():
        if values["errors"]:
            print(scene, values["errors"])
    print("Maximum overview fraction", max(r["overview_fraction"] or 0 for r in rows))
    print("Failed", [r["case"] for r in rows if not r["passed"]][:25])
    (args.output / "checks.json").write_text(json.dumps(rows, indent=2))
    print(f"{len(materials)} scenes, {sum(row['passed'] for row in rows)}/{len(rows)} nominal starts passed")
    print("Maximum projected centre fraction", max(r["center_fraction"] or 0 for r in rows))
    print("Minimum base workspace margin (m)", min(r["workspace_margin_m"] for r in rows))
    return int(any(v['errors'] for v in materials.values()) or any(not row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
