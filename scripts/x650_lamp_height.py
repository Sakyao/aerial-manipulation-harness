"""Single-factor X650 inspection-lamp test, using the v2 geometry controller.

run --arc-solver BUILD --kit-root KIT --output NEW [--jobs I2 I3] [--seed 801 ... 810]
verify --input HEIGHT_SHARDS... --fixed V2_GEOMETRY_SHARDS... --output NEW
check                      # offline OpenUSD and nominal route checks only
"""

import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import x650_benchmark as batch
from ambench_harness.unified import missions
from ambench_harness.x650 import (benchmark_v2 as v2, lamp, lamp_score, side_plan as plan,
                                 side_stages, side_trial)
from ambench_harness.x650.flight import HZ

VERSION = "x650-lamp-height-v1"
JOBS = ("I2", "I3")
SEEDS = tuple(range(801, 811))
OFFSETS_MM = dict(zip(SEEDS, (60, -100, 20, -40, 100, -20, -80, 40, -60, 80), strict=True))
STANDARD_MM = 2400
_ORIGINAL = lamp.make_case


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    _require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def _delta(job, seed):
    _require(job in JOBS and type(seed) is int and seed in OFFSETS_MM, "Expected I2/I3 and seed 801 to 810")
    return OFFSETS_MM[seed]


def _case(job, seed, mm):
    """Start with lamp-v1. Change only the public wall station and the installed module."""
    _require(mm in (0, _delta(job, seed)), "Incorrect lamp-height assignment")
    case = _ORIGINAL(job, seed)
    _require(case["socket"] == [0., 0., 2.4] and case["seat"] == [-.03, 0., 2.4], "Unexpected lamp version")
    z = (STANDARD_MM + mm) / 1000.
    case["socket"][2] = case["seat"][2] = z
    if job == "I3":
        case["objects"]["old_lamp"][2] = z + .001
    return case


@contextmanager
def _geometry(job, seed, mm):
    """Child or serial replay only. Never modify the stock modules on disk."""
    expected = _case(job, seed, mm)
    compose = lamp.compose

    def make_case(job, seed):
        _require((job, seed) == (expected["job"], expected["seed"]), "Unexpected work order")
        return _case(job, seed, mm)

    def author(case, out):
        # Import pxr inside Kit only after the app has started. This module and
        # lamp_score each captured their own constant at import time.
        from ambench_harness.x650 import lamp_asset

        with patch.object(lamp_asset, "SOCKET", tuple(expected["socket"])):
            return compose(case, out)

    with patch.object(lamp, "make_case", make_case), patch.object(lamp, "compose", author), \
            patch.object(lamp_score, "SEAT", tuple(expected["seat"])), \
            patch.object(lamp_score, "SOCKET", tuple(expected["socket"])):
        yield expected


def _near(actual, expected, label, tol=1.e-7):
    a, b = np.asarray(actual), np.asarray(expected)
    _require(a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=0.), f"Unexpected {label}")


def _measure(stage, job, seed, mm, *, source=None):
    """Compare composed world transforms and physics against an independent fixed-height build."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from ambench_harness.x650 import lamp_asset

    _require(UsdGeom.GetStageMetersPerUnit(stage) == UsdPhysics.GetStageKilogramsPerUnit(stage) == 1.
             and UsdGeom.GetStageUpAxis(stage) == "Z", "Unexpected physical units or up axis")
    _require(lamp_asset.SOCKET == (0., 0., 2.4), "Reference must be unmodified")
    base = lamp_asset.build(_ORIGINAL(job, seed))
    dz = mm / 1000.
    scope = ("/World/Set", "/World/old_lamp", "/World/new_lamp")
    descendants = tuple(k+"/" for k in scope)

    def parts(s):
        return {str(p.GetPath()): p for p in s.Traverse()
                if str(p.GetPath()) in scope or str(p.GetPath()).startswith(descendants)}

    def physics(p):
        return {k.GetName(): k.Get() for k in p.GetAuthoredAttributes()
                if k.GetName().startswith(("physics:", "physx"))}

    actual, expected = parts(stage), parts(base)
    _require(actual.keys() == expected.keys(), "Unexpected fixture or module topology")
    if source is None:
        _require(stage.GetDefaultPrim().GetPath() == "/World" and
                 {p.GetPath() for p in stage.Traverse()} == {p.GetPath() for p in base.Traverse()},
                 "Unexpected USDA composition")
    transforms = {}
    for path, original in expected.items():
        prim = actual[path]
        name = prim.GetName()
        _require(prim.GetTypeName() == original.GetTypeName(), f"Changed prim type {path}")
        if source is not None:
            _require(any(spec.layer.realPath and Path(spec.layer.realPath).resolve() == source.resolve()
                         for spec in prim.GetPrimStack()), f"Wrong loaded layer for {path}")
        # Exactly the declared physics, including absence of custom inertia,
        # kinematic overrides or animation. A static pose at t=0 is insufficient.
        _require(physics(prim) == physics(original) and not any(
            attr.GetNumTimeSamples() for attr in prim.GetAuthoredAttributes()), f"Changed physical data {path}")
        for api in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
            _require(prim.HasAPI(api) == original.HasAPI(api), f"Changed physics API {path}")
        if original.HasAPI(UsdPhysics.CollisionAPI):
            _require(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(), f"Disabled collision {path}")
        if original.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            _require(body.GetRigidBodyEnabledAttr().Get() and not body.GetKinematicEnabledAttr().Get(),
                     f"Disabled rigid body {path}")
        # The four screw heads travel with the socket. Only the upper conduit
        # terminates on the fixed ceiling, so its length also follows the height.
        rise = 0.
        if (path.startswith("/World/old_lamp") or
                name.startswith(("Jamb_", "Lintel_", "Guide_", "Backstop_", "Terminal_", "Shelf_")) or
                name in ("Post_58", "Post_59", "Post_60", "Post_61")):
            rise = dz
        if name == "Post_62":
            rise = dz/2
        reference = np.array(UsdGeom.Xformable(original).ComputeLocalToWorldTransform(0))
        reference[3, 2] += rise
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
        _near(xf, reference, path)
        transforms[path] = xf
        for attr in ("size", "height", "radius", "axis"):
            original_attr = original.GetAttribute(attr)
            if not original_attr:
                continue
            value = original_attr.Get()
            got = prim.GetAttribute(attr).Get()
            if isinstance(value, str):
                _require(got == value, f"Wrong {attr} on {path}")
            else:
                if name == "Post_62" and attr == "height":
                    value -= dz
                _near(got, value, path+" "+attr)
    # Independently measure the slot opening, bearing surface, rear stop and
    # rigid bodies. World transforms include any parent transform in the stage.
    def box(name):
        xf = transforms["/World/Set/"+name]
        return xf[3, :3], np.abs(xf[:3, :3]).sum(axis=0)/2

    a, ah = box("Jamb_45")
    b, bh = box("Jamb_49")
    low, lh = box("Lintel_46")
    high, hh = box("Lintel_50")
    shelf, sh = box("Shelf_53")
    back, stop = box("Backstop_54")
    point = [(a[0]-ah[0]), (a[1]+b[1])/2, (low[2]+high[2])/2]
    opening = [b[1]-bh[1]-a[1]-ah[1], high[2]-hh[2]-low[2]-lh[2]]
    case = _case(job, seed, mm)
    _near(point, case["socket"], "socket centre")
    _near(opening, lamp.OPENING, "opening")
    _near(back[0]-stop[0]-point[0], lamp.DEPTH, "rear stop")
    _near(shelf[2]+sh[2], point[2]-lamp.BODY[2]/2, "shelf top")
    for name, xyz in case["objects"].items():
        _near(transforms["/World/"+name][3, :3], xyz, name+" start")
    return dict(socket_mm=round(point[2]*1000), shelf_top_mm=round((shelf[2]+sh[2])*1000),
                opening_mm=np.rint(np.array(opening)*1000).astype(int).tolist(),
                new_root_mm=round(transforms["/World/new_lamp"][3, 2]*1000),
                old_root_mm=round(transforms["/World/old_lamp"][3, 2]*1000) if job == "I3" else None)


def _layer(path, job, seed, mm):
    from pxr import Sdf, Usd

    _require(path.is_file() and not path.is_symlink(), "Missing original USDA")
    raw = path.read_bytes()
    layer = Sdf.Layer.CreateAnonymous("lamp.usda")
    _require(raw.startswith(b"#usda ") and layer.ImportFromString(raw.decode("utf-8"))
             and not layer.GetExternalReferences() and not layer.subLayerPaths, "Expected self-contained USDA")
    return dict(measured=_measure(Usd.Stage.Open(layer), job, seed, mm), layer_sha256=sha256(raw).hexdigest())


def _worker(argv):
    job, seed = argv[argv.index("--job")+1], int(argv[argv.index("--seed")+1])
    mm = _delta(job, seed)
    _require("--video" in argv and "--station-jitter" in argv and "--fast-control" in argv
             and "--arc-native" in argv and argv[argv.index("--selector")+1] == "adaptive",
             "Expected original v2 geometry, jitter and continuous video")
    add, run, observed = lamp.add_scene, side_trial.run, {}

    def add_checked(cfg, sim_utils, case, output_dir, *, prepared):
        report = add(cfg, sim_utils, case, output_dir, prepared=prepared)
        path = prepared[0]
        record = _layer(path, job, seed, mm)
        loaded = _measure(sim_utils.get_current_stage(), job, seed, mm, source=path)
        _require(record["measured"] == loaded, "Live composition differs from authored layer")
        observed.update(record, composed=loaded)
        return report

    def run_checked(plant, model, case, solver, out, *args, **kwargs):
        _require(observed and (case["job"], case["seed"]) == (job, seed), "Missing live height check")
        result = run(plant, model, case, solver, out, *args, **kwargs)
        evidence = v2._evidence(out, job, seed, "geometry", live=True)
        _require(evidence["layer_sha256"] == observed["layer_sha256"], "Scene changed during execution")
        return dict(result, edition=VERSION, base_evidence=evidence, height_mm=STANDARD_MM+mm,
                    offset_mm=mm, height_evidence=observed)

    with _geometry(job, seed, mm), missions.mesh_receiver(), patch.object(lamp, "add_scene", add_checked), \
            patch.object(side_trial, "run", run_checked), patch.object(sys, "argv", [sys.argv[0], *argv]):
        return side_trial.main()


def _compare_scene(out, job, seed, mm, row):
    """Run after the ordinary physical replay, still inside the correct geometry context."""
    case, scene, settled = [_read(out/(k+".json")) for k in ("case", "scene", "settle")]
    expected = dict(_case(job, seed, mm), station_jitter=True)
    _require(scene == expected and all(case[k] == v for k, v in expected.items()), "Changed fixture or station")
    _require(set(case) == set(scene) | {"platform", "arm_init_deg", "reset_link", "base_init_m", "finger_init_m"},
             "Unexpected work-order overrides")
    _require(set(settled["initial"]) == set(settled["settled"]) == set(expected["objects"]),
             "Missing measured initial or settled poses")
    fixed = dict(_case(job, seed, 0), station_jitter=True)
    for i, target in enumerate(plan.targets(case)):
        difference = plan.station(case, scene, i) - plan.station(fixed, fixed, i)
        _near(difference, [0., 0., mm/1000 if target.endswith("old_lamp") else 0.], "station shift")
    with np.load(out/"states.npz", allow_pickle=False) as stream:
        data = dict(stream)
    for name, xyz in expected["objects"].items():
        # Isaac may already have taken a gravity step. Preserve actual post-settle
        # drift (even a drop) as an outcome rather than filtering on alignment.
        _near(settled["initial"][name][:3], xyz, "initial "+name, .005)
        _near(settled["settled"][name], data[name][0], "settled "+name)
    # Rebuild the old-lamp gate at the moment it was used. A final score
    # alone cannot say whether the second pickup should ever have started.
    items = side_stages._manifest(out, case, scene, data, row["score"], _read(out/"observations.json"))
    return dict(targets=[dict(name=r["target"], status=r["grasp_status"], success=r["grasp_success"])
                         for r in items], settled={k: v[:3] for k, v in settled["settled"].items()},
                initial_tcp=data["tcp"][0, :3].tolist(), initial_arm=data["arm"][0].tolist(),
                first_reference=data["reference"][0, :3].tolist(),
                states_sha256=side_stages.digest(out/"states.npz"),
                video_sha256=side_stages.digest(out/"overview.mp4"))


def _replay(original, out, job, seed, video, *, shifted):
    mm = _delta(job, seed) if shifted else 0
    _require(video and out.name == f"{job}-{seed}", "Requires the original full-video episode")
    result = _read(out/"result.json")
    _require(not {"proposal_method", "physics_study", "physics_sha256"} & result.keys(), "Mixed methods")
    geometry = _layer(out/f"lamp-v1-{job}-{seed}.usda", job, seed, mm)
    if shifted:
        _require(result["edition"] == VERSION and "edition_evidence" not in result
                 and result["offset_mm"] == mm and result["height_mm"] == STANDARD_MM+mm
                 and result["base_evidence"] == v2._evidence(out, job, seed, "geometry")
                 and result["height_evidence"] == dict(geometry, composed=geometry["measured"]),
                 "Missing or mismatched live socket evidence")
    else:
        _require(result["edition"] == v2.VERSIONS["geometry"] and
                 not {"height_evidence", "base_evidence", "offset_mm", "height_mm"} & result.keys(),
                 "Expected unmodified v2 geometry reference")
    with _geometry(job, seed, mm):
        row = original(out, job, seed, True)
        evidence = _compare_scene(out, job, seed, mm, row)
    return dict(row, height_mm=STANDARD_MM+mm, offset_mm=mm, geometry=geometry, comparison=evidence)


def _inspect(original, root, manifest, job, seed):
    folder, log, receipt = batch._files(root, f"{job}-{seed}")
    if (folder/"result.json").exists():
        try:
            code = _read(receipt)["returncode"]
            _require(type(code) is int and code == 0 and not (folder/"failure.txt").exists(),
                     "Missing or unsuccessful exit receipt")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(job=job, seed=seed, verified=False, status="verification_failure",
                        directory=str(folder), log=str(log), error=str(exc))
    return original(root, manifest, job, seed)


@contextmanager
def _context(*, shifted):
    """Use the stock parent and controller. Confine all substitutions to this CLI."""
    standard_command, standard_replay = batch._command, batch._replay
    with v2.audit_context("geometry"):
        original = batch._replay if not shifted else standard_replay
        inspect = batch._inspect
        protocol = dict(batch.PROTOCOL)
        if shifted:
            protocol.update(version=VERSION, source=v2.VERSIONS["geometry"], datum_mm=STANDARD_MM,
                            offsets_mm={str(s): v for s, v in OFFSETS_MM.items()}, video="all")

        def command(manifest, out, job, seed):
            _require(shifted, "The comparison arm is read-only")
            _delta(job, seed)
            cmd = standard_command(manifest, out, job, seed)
            return cmd[:cmd.index("-m")] + [str(Path(__file__).resolve()), "_worker"] + cmd[cmd.index("--job"):]

        with patch.object(batch, "PROTOCOL", protocol), patch.object(batch, "_command", command), \
                patch.object(batch, "_inspect", lambda *args: _inspect(inspect, *args)), \
                patch.object(batch, "_replay", lambda *args: _replay(original, *args, shifted=shifted)):
            yield


def _collect(roots, shifted):
    """Reaudit exactly one source for every required cell, independent of prior audit.json."""
    result = {}
    with _context(shifted=shifted):
        for path in roots:
            root = path.resolve()
            manifest = batch._manifest(root)
            _require(manifest["video"] == "all", "Both arms must have continuous video")
            if shifted:
                _require(set(manifest["jobs"]) <= set(JOBS) and set(manifest["seeds"]) <= set(SEEDS),
                         "Unregistered lamp-height matrix")
            for job, seed in product(manifest["jobs"], manifest["seeds"]):
                if job not in JOBS or seed not in SEEDS:
                    continue
                key = (job, seed)
                _require(key not in result, f"Duplicate trial {job}-{seed}")
                row = batch._inspect(root, manifest, job, seed)
                _require(row["verified"], f"{job}-{seed}: {row.get('error', 'invalid episode')}")
                result[key] = row
    _require(set(result) == set(product(JOBS, SEEDS)), "Expected exactly 20 I2/I3 cells per arm")
    return result


def _pair(fixed, varied):
    job, seed = fixed["job"], fixed["seed"]
    mm = _delta(job, seed)
    _require((job, seed) == (varied["job"], varied["seed"]) and
             fixed["height_mm"] == STANDARD_MM and varied["height_mm"] == STANDARD_MM+mm,
             "Wrong paired seed or wall height")
    for field in ("selector", "fast_control", "station_jitter", "controller", "solver_interface",
                  "task_version", "route_version", "replayed_reference", "video"):
        _require(fixed[field] == varied[field], "Inconsistent paired "+field)
    a, b = fixed["comparison"], varied["comparison"]
    _require(fixed["geometry"]["layer_sha256"] != varied["geometry"]["layer_sha256"], "Reused stage")
    same = a["states_sha256"] == b["states_sha256"]
    # I2 can reject the same supply-rack exposure before any wall-dependent
    # command. A deterministic run may then have exactly the same short trace.
    _require(not same or job == "I2" and all(r["targets"][0]["status"] == "refused" for r in (a, b)),
             "Reused trajectory after changing the wall reference")
    shift = np.array([0., 0., mm/1000. if job == "I3" else 0.])
    _near(np.subtract(b["first_reference"], a["first_reference"]), shift, "initial reference delta")
    initial = np.subtract(b["initial_tcp"], a["initial_tcp"]) - shift
    settled = {k: float(1000*np.linalg.norm(np.subtract(b["settled"][k], xyz)
                                           - (shift if k == "old_lamp" else 0.)))
               for k, xyz in a["settled"].items()}
    left = {r["name"]: r["success"] for r in a["targets"] if r["success"] is not None}
    right = {r["name"]: r["success"] for r in b["targets"] if r["success"] is not None}
    shared = sorted(left.keys() & right.keys())
    return dict(job=job, seed=seed, offset_mm=mm, socket_mm=STANDARD_MM+mm, identical_states=same,
                fixed_success=fixed["success"], height_success=varied["success"],
                fixed_outcome=fixed["outcome"], height_outcome=varied["outcome"],
                fixed_s=fixed["seconds"], height_s=varied["seconds"],
                fixed_entered=sum(t["status"] != "not_entered" for t in a["targets"]),
                height_entered=sum(t["status"] != "not_entered" for t in b["targets"]),
                fixed_scored=len(left), height_scored=len(right), common=len(shared),
                fixed_grasps=sum(left.values()), height_grasps=sum(right.values()),
                fixed_common_grasps=sum(left[k] for k in shared), height_common_grasps=sum(right[k] for k in shared),
                tcp_initial_residual_mm=float(1000*np.linalg.norm(initial)),
                arm_initial_residual_rad=float(np.linalg.norm(np.subtract(a["initial_arm"], b["initial_arm"]))),
                new_settled_residual_mm=settled["new_lamp"], old_settled_residual_mm=settled.get("old_lamp"),
                fixed_folder=fixed["directory"], height_folder=varied["directory"])


def _summarize(pairs):
    jobs = {}
    for job in JOBS:
        rows = [p for p in pairs if p["job"] == job]
        _require([p["seed"] for p in rows] == list(SEEDS), "Incomplete set of paired seeds")
        gained = [p["seed"] for p in rows if p["height_success"] and not p["fixed_success"]]
        lost = [p["seed"] for p in rows if p["fixed_success"] and not p["height_success"]]
        counts = {k: sum(r[k] for r in rows) for k in ("fixed_success", "height_success", "fixed_entered",
                  "height_entered", "fixed_scored", "height_scored", "fixed_grasps", "height_grasps",
                  "common", "fixed_common_grasps", "height_common_grasps")}
        common = counts["common"]
        jobs[job] = dict(n=len(rows), **counts, height_only=gained, fixed_only=lost,
                         fixed_tsr=counts["fixed_success"]/len(rows), height_tsr=counts["height_success"]/len(rows),
                         delta_tsr=(len(gained)-len(lost))/len(rows),
                         fixed_common_gsr=counts["fixed_common_grasps"]/common if common else None,
                         height_common_gsr=counts["height_common_grasps"]/common if common else None)
    return jobs


def _verify(args):
    fixed = _collect(args.fixed, False)
    varied = _collect(args.input, True)
    pairs = [_pair(fixed[key], varied[key]) for key in product(JOBS, SEEDS)]
    jobs = _summarize(pairs)
    evidence = [dict(pair=p, fixed=fixed[key], height=varied[key])
                for p, key in zip(pairs, product(JOBS, SEEDS), strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    batch._save(args.output/"paired.json", dict(version=VERSION, reference=v2.VERSIONS["geometry"],
                offline_verification=True, jobs=jobs, evidence=evidence))
    with (args.output/"paired.tsv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps(jobs, allow_nan=False))


def _preflight():
    """Sim-free consistency checks. No claim about live control or grasp success."""
    rows = []
    with TemporaryDirectory() as tmp:
        for job, seed in product(JOBS, SEEDS):
            mm = _delta(job, seed)
            with _geometry(job, seed, mm):
                scene = dict(lamp.make_case(job, seed), station_jitter=True)
                path, _ = lamp.compose(scene, Path(tmp))
                observed = _layer(path, job, seed, mm)
                samples = []
                for i, target in enumerate(plan.targets(scene)):
                    start = plan.station(scene, scene, i)
                    if i:
                        access = plan.access(scene, scene, i, route.tcp[-1])
                        _near(access.tcp[-1], start, "second station")
                        _require(len(access) <= 25*HZ, "Unexpected return time")
                    route = plan.transfer(scene, start, plan.nominal_pick(scene, scene, i), i)
                    speed = float(np.max(np.linalg.norm(route.velocity, axis=1)))
                    pick = int(np.count_nonzero(route.phases == "pick"))
                    _require(speed <= .15001 and pick <= 18*HZ and len(route)-pick < 36*HZ,
                             "Invalid nominal reference")
                    samples.append(dict(target=target, pick_s=pick/HZ, remaining_s=(len(route)-pick)/HZ,
                                        max_speed_m_s=speed))
                rows.append(dict(job=job, seed=seed, offset_mm=mm, **observed, nominal=samples))
    return dict(simulation=False, version=VERSION, checks=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--jobs", choices=JOBS, nargs="+", default=list(JOBS))
    run.add_argument("--seed", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    run.add_argument("--kit-root", type=Path, required=True)
    run.add_argument("--arc-solver", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(video="all")
    verify = commands.add_parser("verify")
    verify.add_argument("--input", type=Path, required=True, nargs="+")
    verify.add_argument("--fixed", type=Path, required=True, nargs="+")
    verify.add_argument("--output", type=Path, required=True)
    commands.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "check":
        print(json.dumps(_preflight(), allow_nan=False))
    elif args.command == "run":
        with _context(shifted=True):
            return batch.run(args)
    else:
        _verify(args)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        sys.exit(_worker(sys.argv[2:]))
    sys.exit(main())
