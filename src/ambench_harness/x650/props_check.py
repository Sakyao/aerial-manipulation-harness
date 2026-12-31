"""Inspect unmodified X650 object properties immediately after native Isaac Lab initialization."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from . import benchmark, l1, high_lamp, rgbd, side_plan, side_score, side_trial, workcell
from .flight import DT
from .model import X650Model

JOBS = tuple(z+l for z in "KAI" for l in "123")
VERSION = "x650-props-v1"
TOP = ("K1", "A1")
FIELDS = ("mass", "density", "diagonalInertia", "centerOfMass", "principalAxes")


def _read_properties(view):
    def read(value):
        tensor = getattr(value, "torch", value)
        if hasattr(tensor, "detach"):
            return tensor.detach().cpu().numpy().astype(float, copy=True)
        if hasattr(tensor, "numpy"):
            return np.array(tensor.numpy(), float, copy=True)
        return np.array(tensor, float, copy=True)
    return dict(physx_kg=read(view.get_masses()).item(),
                physx_kg_m2=read(view.get_inertias()).reshape(3, 3).tolist(),
                physx_local_com_pose=read(view.get_coms()).reshape(7).tolist())


def _case(job, seed):
    if job in TOP:
        return workcell.make_case(seed, job)
    with benchmark.scene(job, "geometry"):
        case = side_trial.make_case(job, seed)
    if job in high_lamp.ORDERS:
        case["station_jitter"] = True
    return case


def _objects(case):
    job = case["job"]
    targets = [case["target"]] if job in TOP else side_plan.targets(case)
    protected = list(case.get("protected_fruit", ()))
    paths = targets + protected
    expected = {"/World/"+key for key in case.get("layout", case.get("objects", {}))}
    if (len(set(paths)) != len(paths) or set(paths) != expected
            or len(targets) != {"A3":3, "I3":2}.get(job,1)
            or len(protected) != {"A2":8, "A3":6}.get(job,0)):
        raise ValueError("Incomplete object inventory")
    roles = {path: "target" if path in targets else "protected" for path in paths}
    if job == "K3":
        roles["/World/SlidingDoor"] = "door"
    return roles


def _property(value):
    if value is None:
        return None
    if hasattr(value, "GetReal"):
        value = [value.GetReal(), *value.GetImaginary()]
    number = np.asarray(value, float)
    # USD permits sentinel values for automatic COM. Never emit JSON NaN or Infinity.
    return number.tolist() if np.isfinite(number).all() else "nonfinite_usd_sentinel"


def _usd(stage, path):
    """Read the composed layer before the physics backend creates its scene views."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(path)
    if not root or not root.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError("Missing rigid prop")
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    kg = UsdPhysics.GetStageKilogramsPerUnit(stage)
    if meters != 1. or kg != 1.:
        raise ValueError("Expected SI scene units")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default","render","proxy","guide"], False, True)
    bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
    attrs, shapes = {}, []
    for prim in Usd.PrimRange(root):
        values = {}
        for key in FIELDS:
            attr = prim.GetAttribute("physics:"+key)
            if not attr or not attr.HasAuthoredValueOpinion():
                continue
            values[key] = dict(value=_property(attr.Get()), strongest_first=[
                _property(spec.default) for spec in attr.GetPropertyStack() if spec.HasDefaultValue()])
        if values:
            attrs[str(prim.GetPath())] = values
        if (prim.HasAPI(UsdPhysics.CollisionAPI) and
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
            shapes.append(str(prim.GetPath()))
            shape = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if shape.IsEmpty():
                raise ValueError("Missing collider bounds")
            bounds.UnionWith(shape)
    if not shapes or bounds.IsEmpty():
        raise ValueError("Missing prop geometry")
    transform = Gf.Transform(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0))
    return dict(meters_per_unit=meters, kg_per_unit=kg, world_aabb_size_m=list(bounds.GetSize()),
                root_mass_kg=attrs.get(path, {}).get("mass", {}).get("value"),
                collision_prims=shapes, authored=attrs, root_scale=list(transform.GetScale()))


def _diagnose(usd, measured):
    """A conservative necessary condition if all mass lies inside the reported AABB."""
    mass = float(measured["physx_kg"])
    tensor = np.asarray(measured["physx_kg_m2"], float)
    com = np.asarray(measured["physx_local_com_pose"], float)
    size = np.asarray(usd["world_aabb_size_m"], float)
    if (tensor.shape != (3,3) or com.shape != (7,) or size.shape != (3,) or not np.isfinite(mass)
            or not all(np.isfinite(v).all() for v in (tensor, com, size)) or mass <= 0 or (size <= 0).any()):
        raise ValueError("Expected finite positive mass, 3D extents, COM pose and 3x3 inertia")
    flags = []
    prescribed = usd.get("root_mass_kg")
    if prescribed is not None and not isinstance(prescribed, (int,float)):
        flags.append("nonfinite_authored_root_mass")
    elif prescribed is not None and prescribed > 0 and not np.isclose(mass, prescribed, rtol=2.e-5, atol=1.e-12):
        flags.append("runtime_mass_differs_from_explicit_root_mass")
    if abs(np.linalg.norm(com[3:])-1.) > 1.e-5:
        flags.append("nonunit_com_orientation")
    if not np.allclose(tensor, tensor.T, rtol=2.e-5, atol=1.e-12):
        flags.append("asymmetric_inertia")
    moments = np.linalg.eigvalsh((tensor+tensor.T)*.5)
    if moments[0] <= 0:
        flags.append("nonpositive_inertia")
    if moments[2] > (moments[0]+moments[1]) * (1+2.e-5) + 1.e-12:
        flags.append("principal_triangle_violation")
    diameter = float(np.linalg.norm(size))
    bound = mass * diameter**2
    if moments[-1] > bound * (1+2.e-5) + 1.e-12:
        flags.append("inertia_exceeds_mass_times_diameter_squared")
    return dict(principal_kg_m2=moments.tolist(), aabb_diagonal_m=diameter, upper_bound_kg_m2=bound,
                largest_over_bound=float(moments[-1]/bound),
                max_gyration_radius_m=float(np.sqrt(moments[-1]/mass)) if moments[-1] >= 0 else None,
                flags=flags)


def _observe(scene, case, prepared):
    result = {}
    for path, role in _objects(case).items():
        key = "stock" if case["job"] in TOP else side_score.path_key(path)
        actor = scene[key]
        view = actor.root_view if hasattr(actor, "root_view") else actor.root_physx_view
        measured = _read_properties(view)
        usd = prepared[path]
        result[path] = dict(role=role, scene_key=key, usd=usd, **measured, **_diagnose(usd, measured))
    return result


def _worker(job, seed, kit, folder):
    with benchmark.installed(), benchmark.scene(job, "geometry"):
        return _measure(job, seed, kit, folder)


def _measure(job, seed, kit, folder):
    from .kit_runtime import prepare

    model = X650Model("tilt")
    app = plant = None
    try:
        prepare(kit)
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device="cpu",
                          visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
        from .isaac_import import convert
        from .isaac_plant import IsaacPlant
        usd = convert(model, folder/"usd")
        case = workcell.make_case(seed, job) if job in TOP else side_trial.make_case(job, seed)
        if job in high_lamp.ORDERS:
            case["station_jitter"] = True
        primary = job in TOP
        if primary:
            prepared = workcell.compose(case, folder)
            home, arm, grip = l1.start_position(model, case, prepared[1]), l1.ARM, l1.OPEN
        else:
            prepared = (high_lamp.compose if job in high_lamp.ORDERS else workcell.compose_native)(case, folder)
            offset, arm = side_plan.posture(model)
            home, grip = side_plan.start(case, prepared[1])-offset, side_plan.OPEN
        case = dict(case, platform="x650_tilt", arm_init_deg=np.rad2deg(arm).tolist(),
                    reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=grip)
        authored = {}

        def setup(cfg, sim_utils):
            report = (workcell.add_scene(cfg, sim_utils, case, folder, prepared=prepared) if primary else
                      side_trial._add(cfg, sim_utils, case, folder, prepared))
            stage = sim_utils.get_current_stage()
            authored.update({path:_usd(stage,path) for path in _objects(case)})
            rgbd.configure(cfg, overview=False)
            return report

        plant = IsaacPlant(model, usd, DT, "cpu", setup_scene=setup, start_pos=home, start_arm=arm, start_grip=grip)
        props = _observe(plant.scene, case, authored)
        l1.save_json(folder/"props.json", dict(protocol=VERSION, job=job, seed=seed,
            scene_sha256=sha256(prepared[0].read_bytes()).hexdigest(),
            urdf_sha256=sha256(model.path.read_bytes()).hexdigest(), objects=props))
    finally:
        if plant is not None:
            plant.close()
        if app is not None:
            app.close(exit_code=int(sys.exc_info()[0] is not None))


def _verified(data, job, seed):
    def same(a, b):
        if a is None or b is None:
            return a is b
        return np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=1.e-12, atol=1.e-18)

    inventory = _objects(_case(job, seed))
    if ((data["protocol"], data["job"], data["seed"]) != (VERSION, job, seed)
            or set(data["objects"]) != set(inventory)):
        raise ValueError("Mismatched job or missing props")
    for path, role in inventory.items():
        row = data["objects"][path]
        usd = row["usd"]
        result = _diagnose(usd,row)
        if (row["role"] != role or usd["meters_per_unit"] != 1. or usd["kg_per_unit"] != 1.
                or row["flags"] != result["flags"] or not usd["collision_prims"]
                or any(not same(row[k], v) for k,v in result.items() if k != "flags")):
            raise ValueError("Inconsistent observed properties")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--kit-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0 or len(set(args.jobs)) != len(args.jobs) or args.output.exists():
        parser.error("Choose distinct jobs, a nonnegative seed and a new output directory")
    root, kit = args.output.resolve(), args.kit_root.resolve()
    if kit.is_relative_to(root):
        parser.error("Keep the Kit cache outside the new output directory")
    kit.mkdir(parents=True, exist_ok=True)
    summary = dict(protocol=VERSION, engine="isaac_lab_physx", stage="initialized_before_settle",
                   control_ticks=0, asset_changes=False, seed=args.seed, planned=list(args.jobs),
                   jobs={}, errors={}, flagged_objects=[], complete=False)
    with (kit/".x650-benchmark.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        for job in args.jobs:
            folder = root/f"{job}-{args.seed}"
            folder.mkdir()
            cmd = [sys.executable, "-u", "-m", "ambench_harness.x650.props_check",
                   "_worker", job, str(args.seed), str(kit), str(folder)]
            with (folder/"kit.log").open("xb") as stream:
                process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            try:
                if process.returncode:
                    raise RuntimeError("Kit worker failed")
                data = _verified(json.loads((folder/"props.json").read_text()), job, args.seed)
                summary["jobs"][job] = data
                flagged = [p for p,v in data["objects"].items() if v["flags"]]
                summary["flagged_objects"].extend([dict(job=job,path=p) for p in flagged])
                print(job, len(data["objects"]), "observed,", len(flagged), "flagged", flush=True)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                summary["errors"][job] = dict(returncode=process.returncode, error=type(exc).__name__)
                print(job, "missing or invalid observations, see local kit.log", flush=True)
            summary["complete"] = len(summary["jobs"]) == len(args.jobs)
            with NamedTemporaryFile("w", dir=root, delete=False) as tmp:
                json.dump(summary, tmp, indent=2, allow_nan=False)
            Path(tmp.name).replace(root/"summary.json")
    return int(not summary["complete"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        job, seed, kit, folder = sys.argv[2:]
        _worker(job, int(seed), Path(kit), Path(folder))
    else:
        sys.exit(main())
