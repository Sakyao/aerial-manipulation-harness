"""OpenUSD fixtures and synthetic checks only. No Kit, simulated or claimed delivery here."""

from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from ambench_harness.x650 import lamp, lamp_score, side_trial
from scripts import x650_benchmark as batch
from scripts import x650_lamp_height as h
from test_x650_lamp import trace


def test_isolated_worker_and_fixed_schedule(tmp_path):
    plan = dict(kit_root="kit", arc_solver="solver", video="all")
    original = batch.PROTOCOL
    command = batch._command(plan, tmp_path, "I3", 801)
    assert list(h.OFFSETS_MM.values()) == [60, -100, 20, -40, 100, -20, -80, 40, -60, 80]
    with h._context(shifted=True):
        assert batch.PROTOCOL["version"] == h.VERSION and batch.PROTOCOL["retries"] == 0
        launched = batch._command(plan, tmp_path, "I3", 801)
        assert launched == command[:2]+[str(Path(h.__file__).resolve()), "_worker"]+command[4:]
        for flag in ("--station-jitter", "--arc-native", "--fast-control", "--video"):
            assert flag in launched
        for job, seed in (("K2", 801), ("I3", 800), ("I2", 811)):
            with pytest.raises(ValueError):
                batch._command(plan, tmp_path, job, seed)
        with pytest.raises(ValueError):
            h._worker(launched[4:-1])
    with h._context(shifted=False):
        assert batch.PROTOCOL["version"] == h.v2.VERSIONS["geometry"]
        with pytest.raises(ValueError, match="read-only"):
            batch._command(plan, tmp_path, "I3", 801)
    assert batch.PROTOCOL is original and batch._command(plan, tmp_path, "I3", 801) == command
    with pytest.raises(ValueError, match="assignment"):
        h._case("I2", 801, -60)


def test_all_20_authored_scenes_and_30_nominal_picks():
    pytest.importorskip("pxr")
    report = h._preflight()
    assert report["simulation"] is False and len(report["checks"]) == 20
    for row, (job, seed) in zip(report["checks"], product(h.JOBS, h.SEEDS), strict=True):
        assert (row["job"], row["seed"]) == (job, seed)
        dz = h.OFFSETS_MM[seed]
        assert row["measured"] == dict(socket_mm=2400+dz, shelf_top_mm=2379+dz, opening_mm=[38, 28],
                                       old_root_mm=2401+dz if job == "I3" else None, new_root_mm=1181)
        assert len(row["nominal"]) == (2 if job == "I3" else 1)
        original = dict(lamp.make_case(job, seed), station_jitter=True)
        moved = dict(h._case(job, seed, dz), station_jitter=True)
        for i, name in enumerate(h.plan.targets(original)):
            delta = h.plan.station(moved, moved, i) - h.plan.station(original, original, i)
            np.testing.assert_allclose(delta, [0., 0., dz/1000 if name.endswith("old_lamp") else 0.])
        assert all(moved[k] == original[k] for k in original if k not in ("seat", "socket", "objects"))
    assert lamp_score.SEAT == lamp.SEAT and lamp_score.SOCKET == lamp.SOCKET


@pytest.mark.parametrize("job", ["I2", "I3"])
def test_shifted_score_rejects_the_old_altitude_and_vice_versa(job):
    unshifted, _ = trace(job)
    with h._geometry(job, 801, 60) as case:
        assert not lamp.score(**dict(unshifted, case=case))["success"]
        with patch.object(lamp, "make_case", lambda *_: case), patch.object(lamp, "SEAT", tuple(case["seat"])):
            moved, marks = trace(job)
        assert lamp.score(**moved)["success"]
        for key in ("tcp", "new_lamp"):
            moved[key][marks["new_insert"]:, 1] += .009
        assert not lamp.score(**moved)["success"]
        for key in ("tcp", "new_lamp"):
            moved[key][marks["new_insert"]:, 1] -= .009
    assert lamp.score(**unshifted)["success"]
    assert not lamp.score(**dict(moved, case=lamp.make_case(job, 801)))["success"]


def loaded_stage(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    assert world.GetReferences().AddReference(str(path), "/World")
    return stage


def test_physically_loaded_layer_required(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Gf, UsdGeom
    path, _ = lamp.compose(lamp.make_case("I3", 801), tmp_path)
    fixed = h._layer(path, "I3", 801, 0)
    with pytest.raises(ValueError):
        h._layer(path, "I3", 801, 60)
    stage = loaded_stage(path)
    assert h._measure(stage, "I3", 801, 0, source=path) == fixed["measured"]
    with pytest.raises(ValueError, match="Wrong loaded"):
        h._measure(stage, "I3", 801, 0, source=tmp_path/"other.usda")
    UsdGeom.Xformable(stage.GetPrimAtPath("/World")).AddTranslateOp().Set(Gf.Vec3d(0., 0., .01))
    with pytest.raises(ValueError, match="Unexpected"):
        h._measure(stage, "I3", 801, 0, source=path)


@pytest.mark.parametrize("part", ["old_lamp", "old_lamp/ContactTongue", "new_lamp", "Set/Jamb_45",
                                  "Set/Shelf_53", "Set/Backstop_54", "Set/Terminal_55", "Set/SupplyFork_63",
                                  "collision", "inertia", "animated"])
def test_semantics_cannot_mask_tampered_usda(tmp_path, part):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdPhysics

    with h._geometry("I3", 802, -100) as case:
        path, _ = lamp.compose(case, tmp_path)
    stage = Usd.Stage.Open(str(path))
    if part == "collision":
        UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/World/Set/Shelf_53")).CreateCollisionEnabledAttr(False)
    elif part == "inertia":
        UsdPhysics.MassAPI(stage.GetPrimAtPath("/World/old_lamp")).CreateDiagonalInertiaAttr(Gf.Vec3f(3.))
    else:
        name = "Set/Shelf_53" if part == "animated" else part
        attr = stage.GetPrimAtPath("/World/"+name).GetAttribute("xformOp:translate")
        if part == "animated":
            attr.Set(attr.Get(), 0.)
            attr.Set(attr.Get()+Gf.Vec3d(0., 0., .010), 15.)
        else:
            attr.Set(attr.Get()+Gf.Vec3d(0., 0., .010))
    assert stage.GetRootLayer().Save()
    with pytest.raises(ValueError):
        h._layer(path, "I3", 802, -100)


def _refusal(out, job, seed, varied):
    """Exercise real dispatch, OpenUSD, score, wrist replay and video checks with a frozen synthetic plant."""
    from ambench_harness.x650 import rgbd
    from ambench_harness.x650.model import X650Model
    model = X650Model("tilt")
    offset, arm = h.plan.posture(model)
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    def add(cfg, sim, case, folder, *, prepared):
        sim.stage = loaded_stage(prepared[0])
        return case

    def save(folder):
        n = h.HZ + h.HZ//2
        (folder/"nmpc.csv").write_text("tick,status,solve_ns\n"+"".join(f"{k},0,1000000\n" for k in range(n)))
        return dict(solves=n, failures=0, mean_ms=1., p95_ms=1., p99_ms=1., interface="native")

    def fake_main():
        scene = dict(lamp.make_case(job, seed), station_jitter=True)
        prepared = lamp.compose(scene, out)
        base = h.plan.start(scene, scene)-offset
        case = dict(scene, arm_init_deg=np.rad2deg(arm).tolist(), base_init_m=base.tolist(),
                    platform="x650_tilt", reset_link="gripper_tcp_link", finger_init_m=h.plan.OPEN)
        batch._save(out/"case.json", case)
        batch._save(out/"scene.json", scene)
        sim = NS()
        sim.get_current_stage = lambda: sim.stage
        lamp.add_scene(None, sim, scene, out, prepared=prepared)
        state = base, np.eye(3), None, None, arm, np.full(2, h.plan.OPEN), np.zeros(4)
        plant = NS(report=scene, sim=sim, scene={}, state=lambda: state)
        frame = dict(mask=np.zeros((32, 32), bool), depth=np.ones((32, 32)), K=np.eye(3),
                     camera_to_world=rgbd.wrist_pose(model, state), frame=1, rgb=image)
        with patch.object(rgbd, "snapshot", lambda *a, **kw: frame):
            result = side_trial.run(plant, model, case, None, out, True, "adaptive", True)
        batch._save(out/"result.json", result)

    control = NS(model=model, step=lambda *_: NS(thrust=np.zeros(4)), controller=NS(save=save),
                 compensation=NS(bias=np.zeros(3)))

    def actor(plant, name):
        return np.r_[plant.report["objects"][name], 0., 0., 0., 1.]

    plan = dict(kit_root="kit", arc_solver="solver", video="all")
    argv = batch._command(plan, out, job, seed)[4:]
    with patch.object(lamp, "add_scene", add), patch.object(side_trial, "main", fake_main), \
            patch.object(side_trial, "make_control", lambda *args, **kw: control), \
            patch.object(side_trial, "_overview", lambda *_: None), \
            patch.object(side_trial, "_actor", actor), patch.object(rgbd, "overview_frame", lambda *_: image):
        if varied:
            h._worker(argv)
        else:
            h.v2._worker("geometry", argv)
    with h._context(shifted=varied):
        return dict(batch._replay(out, job, seed, True), directory=str(out))


@pytest.mark.parametrize("job", ["I2", "I3"])
def test_replay_includes_failed_trials_and_requires_saved_stage_and_video(tmp_path, job):
    pytest.importorskip("pxr")
    pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("PIL")
    name = f"{job}-801"
    out = tmp_path/"shifted"/name
    a = _refusal(tmp_path/"fixed"/name, job, 801, False)
    b = _refusal(out, job, 801, True)
    pair = h._pair(a, b)
    assert pair["height_outcome"] == pair["fixed_outcome"] == "no_grasp"
    assert not pair["height_success"] and not pair["fixed_success"]
    assert pair["common"] == 1 and not pair["height_common_grasps"]
    assert pair["tcp_initial_residual_mm"] < 1.e-6
    assert b["comparison"]["targets"][-1]["status"] == ("not_entered" if job == "I3" else "refused")
    assert not h._inspect(batch._inspect, out.parent, dict(video="all"), job, 801)["verified"]
    with h._context(shifted=False), pytest.raises(ValueError):
        batch._replay(out, job, 801, True)
    with h._context(shifted=True):
        with pytest.raises(ValueError):
            batch._replay(Path(a["directory"]), job, 801, True)
        result = h._read(out/"result.json")
        batch._save(out/"result.json", dict(result, offset_mm=-60))
        with pytest.raises(ValueError, match="socket evidence"):
            batch._replay(out, job, 801, True)
        batch._save(out/"result.json", result)
        (out/"overview.mp4").unlink()
        with pytest.raises(ValueError, match="video"):
            batch._replay(out, job, 801, True)


def test_paired_export_requires_a_complete_distinct_matrix(tmp_path, monkeypatch):
    with h._context(shifted=True):
        config = dict(protocol=batch.PROTOCOL, jobs=["I3"], seeds=[803], video="all")
    batch._save(tmp_path/"manifest.json", config)
    monkeypatch.setattr(batch, "_inspect", lambda *_: dict(verified=True))
    with pytest.raises(ValueError, match="Duplicate"):
        h._collect([tmp_path, tmp_path], True)
    with pytest.raises(ValueError, match="20"):
        h._collect([tmp_path], True)
    batch._save(tmp_path/"manifest.json", dict(config, video="first"))
    with pytest.raises(ValueError, match="continuous video"):
        h._collect([tmp_path], True)
    with pytest.raises(ValueError, match="incompatible"):
        h._collect([tmp_path], False)


def test_paired_export_counts_only_jointly_scorable_targets_and_keeps_one_seed_per_exchange(tmp_path, monkeypatch):
    def record(job, seed, mm):
        z = (2400+mm)/1000 if job == "I3" else 1.18
        settled = dict(new_lamp=list(lamp.SUPPLY))
        targets = []
        if job == "I3":
            settled["old_lamp"] = [-.030, 0., z]
            targets.append(dict(name="old", status="success", success=True))
        success = bool(not mm or job == "I2" or seed > 802)
        targets.append(dict(name="new", status="success" if success else "unscored" if seed == 801
                            else "not_entered", success=True if success else None))
        key = f"{job}-{seed}-{mm}"
        evidence = dict(first_reference=[0., 0., z], initial_tcp=[0., 0., z], initial_arm=[0., 0., 0.],
                        settled=settled, states_sha256=key, targets=targets)
        return dict(job=job, seed=seed, height_mm=2400+mm, directory=key, comparison=evidence,
                    selector="adaptive", station_jitter=True, fast_control=True, task_version=lamp.VERSION,
                    controller="arc_nmpc", solver_interface="native", route_version=h.plan.VERSION,
                    replayed_reference=True, video="verified", geometry=dict(layer_sha256=key),
                    success=success, outcome="example", seconds=30.)

    def collect(roots, shifted):
        return {(job, seed): record(job, seed, h._delta(job, seed) if shifted else 0)
                for job, seed in product(h.JOBS, h.SEEDS)}

    monkeypatch.setattr(h, "_collect", collect)
    report = tmp_path/"paired"
    h._verify(NS(input=[], fixed=[], output=report))
    verified = json.loads((report/"paired.json").read_text())
    assert len(verified["evidence"]) == 20 and len((report/"paired.tsv").read_text().splitlines()) == 21
    exchange = verified["jobs"]["I3"]
    assert exchange["n"] == 10 and exchange["fixed_only"] == [801, 802]
    assert exchange["delta_tsr"] == -.2 and exchange["height_tsr"] == .8
    assert exchange["fixed_scored"] == 20 and exchange["height_entered"] == 19
    assert exchange["height_scored"] == exchange["common"] == 18
    assert exchange["fixed_common_gsr"] == exchange["height_common_gsr"] == 1.
    a, b = record("I3", 801, 0), record("I3", 801, 60)
    with pytest.raises(ValueError, match="Inconsistent"):
        h._pair(a, dict(b, controller="linear"))
    with pytest.raises(ValueError, match="paired seed"):
        h._pair(a, dict(b, seed=802))
    b["comparison"]["first_reference"][2] = 2.40
    with pytest.raises(ValueError, match="reference delta"):
        h._pair(a, b)
