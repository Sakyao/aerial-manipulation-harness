"""Separate K2/K3 contact-model checks. No writes to shared assets or primary runs."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import mask_study, side_trial, workcell


JOBS = ("K2", "K3")
TARGET = "/World/cabinet_can"
ASSET_SHA256 = "dba9bc6871a05dd0b5b4522999a2def03efecf7b9b816afb39491539331316f1"
RADIUS_M, HEIGHT_M, MASS_KG = .020, .064, .005
MODES = ("asset", "cylinder")
METHODS = ("geometry", "mask")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cylinder(mass=MASS_KG, radius=RADIUS_M, height=HEIGHT_M):
    """Principal moments in kg m² of a uniform solid cylinder aligned with Z."""
    params = np.asarray([mass, radius, height], dtype=float)
    if not np.isfinite(params).all() or (params <= 0).any():
        raise ValueError("Expected positive finite cylinder parameters")
    transverse = mass * (3*radius**2 + height**2)/12
    return np.array([transverse, transverse, .5*mass*radius**2])


def _tag(mode, method):
    if mode not in MODES or method not in METHODS:
        raise ValueError("Unknown contact study")
    return f"can-physics-v1-{mode}-{method}"


def _equal(value, shape, reference=None):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Invalid physics data")
    if reference is not None and not np.allclose(a, reference, rtol=2.e-5, atol=1.e-12):
        raise ValueError("Inconsistent mass or inertia")
    return a


def check_record(data, mode, method, job, seed):
    """Check actual PhysX values separately from the attributes the scene requests."""
    if job not in JOBS or any(data[k] != value for k, value in dict(
            job=job, seed=seed, protocol=_tag(mode, method), asset_sha256=ASSET_SHA256,
            target=TARGET, meters_per_unit=1., kg_per_unit=1.).items()):
        raise ValueError("Can identity or units changed")
    _equal(data["authored_kg"], (), MASS_KG)
    _equal(data["authored_kg_m2"], (3,), np.full(3, .01))
    intended = np.full(3, .01) if mode == "asset" else cylinder()
    _equal(data["composed_kg_m2"], (3,), intended)
    mass = _equal(data["physx_kg"], (), MASS_KG)
    com = _equal(data["physx_local_com_pose"], (7,))
    if np.linalg.norm(com[:3]) > 1.e-5 or abs(np.linalg.norm(com[3:]) - 1) > 1.e-5:
        raise ValueError("Expected centered COM and unit rotation")
    tensor = _equal(data["physx_kg_m2"], (3, 3))
    moments = np.linalg.eigvalsh(tensor)
    if (moments <= 0).any() or not np.allclose(tensor, tensor.T, atol=1.e-12):
        raise ValueError("Invalid runtime inertia")
    # The asset probe intentionally accepts auto-recomputed moments. Check the
    # hypothesis with measured data, instead of presupposing import behavior.
    if mode == "cylinder":
        _equal(tensor, (3, 3), np.diag(intended))
    # Conservative radius includes 1 mm to cover meshing and the small root offset.
    bound = float(mass)*(np.hypot(RADIUS_M, HEIGHT_M/2)+.001)**2
    return dict(physx_kg_m2=moments.tolist(), conservative_bound_kg_m2=float(bound),
                largest_over_bound=float(moments[-1]/bound),
                matches_authored=bool(np.allclose(tensor, np.eye(3)*.01, atol=1.e-12, rtol=2.e-5)))


def _configure(stage, mode, method, case):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    if case["job"] not in JOBS or case["target"] != TARGET:
        raise ValueError("Expected a side-entry kitchen can")
    path = Path(os.environ.get("AMBENCH_OBJECTS", workcell.ROOT /
                "benchmarks/ambench/source/ambench/ambench/assets/objects")).expanduser()/"cabinet_can/can.usd"
    if _digest(path) != ASSET_SHA256:
        raise ValueError("This study requires the reference can model")
    prim = stage.GetPrimAtPath(TARGET)
    if not prim or not prim.HasAPI(UsdPhysics.MassAPI):
        raise ValueError("Missing cabinet can with mass properties")
    api = UsdPhysics.MassAPI(prim)
    inertia = api.GetDiagonalInertiaAttr()
    value = list(inertia.Get())
    source = inertia.GetPropertyStack()[0].layer.realPath
    if not source or Path(source).resolve() != path.resolve():
        raise ValueError("Unexpected prior inertia opinion")
    record = dict(protocol=_tag(mode, method), asset_sha256=ASSET_SHA256,
                  target=TARGET, job=case["job"], seed=case["seed"],
                  meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                  kg_per_unit=UsdPhysics.GetStageKilogramsPerUnit(stage),
                  authored_kg=api.GetMassAttr().Get(), authored_kg_m2=value)
    _equal(value, (3,), np.full(3, .01))
    _equal(record["authored_kg"], (), MASS_KG)
    if mode == "cylinder":
        # Only the transient layer of this new Kit process changes, before the
        # physics view exists. Never touch the file, mass, pose, or the judge.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            if not inertia.Set(Gf.Vec3f(*cylinder().tolist())):
                raise RuntimeError("Failed to set the transient can inertia")
    record["composed_kg_m2"] = list(inertia.Get())
    if _digest(path) != ASSET_SHA256:
        raise RuntimeError("Shared can asset changed")
    return record


def _observe(view):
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


@contextmanager
def _installed(mode, method):
    with ExitStack() as stack:
        if method == "mask":
            stack.enter_context(mask_study.installed())
        add, trial = side_trial._add, side_trial.run
        record = {}

        def setup(cfg, sim_utils, case, out, prepared):
            report = add(cfg, sim_utils, case, out, prepared)
            record.update(_configure(sim_utils.get_current_stage(), mode, method, case))
            return report

        def run(plant, model, case, solver, out, *args, **kwargs):
            obj = plant.scene["cabinet_can"]
            view = obj.root_view if hasattr(obj, "root_view") else obj.root_physx_view
            record.update(_observe(view))
            side_trial.save_json(out/"physics.json", record)
            checked = check_record(record, mode, method, case["job"], case["seed"])
            print("Can import check", json.dumps(checked), flush=True)
            result = trial(plant, model, case, solver, out, *args, **kwargs)
            return dict(result, physics_study=_tag(mode, method), physics_sha256=_digest(out/"physics.json"))

        stack.enter_context(patch.object(side_trial, "_add", setup))
        stack.enter_context(patch.object(side_trial, "run", run))
        yield


@contextmanager
def audit_context(mode, method):
    from scripts import x650_benchmark
    with ExitStack() as stack:
        batch = stack.enter_context(mask_study.audit_context()) if method == "mask" else x650_benchmark
        tag = _tag(mode, method)
        protocol = dict(batch.PROTOCOL, version=tag, can_sha256=ASSET_SHA256, can_inertia=mode)
        old_command, old_replay = batch._command, batch._replay

        def command(plan, out, job, seed):
            cmd = old_command(plan, out, job, seed)
            i = cmd.index("-m")+1
            j = cmd.index("--job")
            cmd[i:j] = ["ambench_harness.x650.can_study", "_worker", mode, method]
            return cmd

        def replay(out, job, seed, video):
            raw = json.loads((out/"result.json").read_text())
            if raw.get("physics_study") != tag or raw.get("physics_sha256") != _digest(out/"physics.json"):
                raise ValueError("Missing or mismatched contact-model evidence")
            data = json.loads((out/"physics.json").read_text())
            properties = check_record(data, mode, method, job, seed)
            return dict(old_replay(out, job, seed, video), can_properties=properties, physics_study=tag)

        for key, value in (("PROTOCOL", protocol), ("JOBS", JOBS), ("_command", command), ("_replay", replay)):
            stack.enter_context(patch.object(batch, key, value))
        yield batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("physics", choices=MODES)
    parser.add_argument("proposal", choices=METHODS)
    parser.add_argument("remaining", nargs=argparse.REMAINDER, help="run or verify with benchmark arguments")
    args = parser.parse_args(argv)
    with audit_context(args.physics, args.proposal) as batch:
        return batch.main(args.remaining)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        mode, method = sys.argv[2:4]
        del sys.argv[1:4]
        with _installed(mode, method):
            side_trial.main()
    else:
        sys.exit(main())
