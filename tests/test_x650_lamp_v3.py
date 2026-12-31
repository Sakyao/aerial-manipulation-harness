"""Workbench geometry, idealized event traces and replay. No Isaac simulation."""
from hashlib import sha256
import json

import numpy as np
import pytest

from ambench_harness.x650 import (
    check_side, lamp, lamp_v3 as bench, side_clearance, side_plan as plan,
    side_score, side_stages, side_trial,
)
from ambench_harness.x650.model import X650Model


@pytest.mark.parametrize("method", ["geometry", "mask"])
def test_worker_and_replay_restore_legacy_jobs(method):
    legacy = lamp.make_case("I2")
    original = plan.JOBS
    with bench.installed(method):
        for job in bench.JOBS:
            assert job in plan.JOBS
            case = side_trial.make_case(job, 1201)
            assert case == bench.make_case(job, 1201)
            assert case["scene"] == f"lamp-v3-{job}-1201"
        with pytest.raises(ValueError):
            lamp._check(legacy)
    assert plan.JOBS == original
    assert legacy == lamp.make_case("I2")
    with pytest.raises(ValueError):
        side_trial.make_case("I1", 1201)


def _compose(folder, job):
    pytest.importorskip("pxr")
    case = dict(side_trial.make_case(job, 1201), station_jitter=True)
    layer, report = lamp.compose(case, folder)
    (folder/"case.json").write_text(json.dumps(case))
    (folder/"scene.json").write_text(json.dumps(report))
    initial = {k: [*v, 0., 0., 0., 1.] for k, v in case["objects"].items()}
    (folder/"settle.json").write_text(json.dumps(dict(initial=initial)))
    check_side._check_scene(case, report, folder)
    return case, layer, report


def test_one_workstation_with_independent_dynamic_lamps(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    digests, fixtures = [], []
    with bench.installed("geometry"):
        for job in bench.JOBS:
            folder = tmp_path/job
            case, path, report = _compose(folder, job)
            evidence = bench.evidence(folder, job, 1201)
            digest = sha256(path.read_bytes()).hexdigest()
            assert digest == report["layer_sha256"] == evidence["layer_sha256"]
            digests.append(digest)
            stage = Usd.Stage.Open(str(path))
            assert not stage.GetRootLayer().GetExternalReferences()
            assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
            actors = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            assert {p.GetName() for p in actors} == set(case["objects"])
            for p in actors:
                assert not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
                assert UsdPhysics.MassAPI(p).GetMassAttr().Get() == pytest.approx(.085)
                assert p.GetChild("FrostedLens") and p.GetChild("ContactTongue")
            fixtures.append({p.GetName(): tuple(p.GetAttribute("xformOp:translate").Get())
                             for p in stage.GetPrimAtPath("/World/Set").GetChildren()
                             if p.HasAPI(UsdPhysics.CollisionAPI)})
            assert sum(k.startswith("ReturnTray_") for k in fixtures[-1]) == 1
            assert sum(k.startswith("Workbench_") for k in fixtures[-1]) == 1
            for label in ("Arrow", "StationBadge", "SupplyFork", "Bracket", "ServiceBand"):
                assert label not in path.read_text()
    assert fixtures[0] == fixtures[1] == fixtures[2]
    assert digests[0] == digests[1] != digests[2]


@pytest.mark.parametrize("fault", ["layer", "reports", "version", "shift"])
def test_evidence_binds_job_scene_and_file(tmp_path, fault):
    with bench.installed("geometry"):
        case, path, report = _compose(tmp_path, "I3")
    if fault == "layer":
        path.write_bytes(path.read_bytes()+b"\n")
    elif fault == "reports":
        (tmp_path/"scene.json").write_text(json.dumps(dict(report, job="I1")))
    elif fault == "version":
        (tmp_path/"case.json").write_text(json.dumps(dict(case, version="lamp-v1")))
    else:
        case["supply"][0] += .005
        (tmp_path/"case.json").write_text(json.dumps(case))
    with pytest.raises(ValueError):
        bench.evidence(tmp_path, "I3", 1201)


def _trace(case):
    """Ideal tracking only. Clamp synthetic finger travel to 44 mm around the payload."""
    chunks, records, indices = [], [], []
    model = X650Model("tilt")
    offset, arm = plan.posture(model)
    view = plan.start(case, case)
    for i, name in enumerate(plan.targets(case)):
        shift = plan.access(case, case, i, view)
        if shift is not None:
            chunks.append(shift)
            indices.extend([i]*len(shift))
        records.append(dict(tick=len(indices), target=name, mask_pixels=82))
        point = plan.nominal_pick(case, case, i)
        path = plan.transfer(case, plan.station(case, case, i), point, i)
        assert sum(path.phases == "pick") <= 18*plan.HZ
        assert np.max(np.linalg.norm(path.velocity, axis=1)) <= .15001
        assert np.count_nonzero(np.diff((path.segments == "close").astype(int)) == 1) == 1
        chunks.append(path)
        indices.extend([i]*len(path))
        view = path.tcp[-1]
    n = len(indices)
    q = np.tile([0., 0., 0., 1.], (n, 1))
    tcp = np.concatenate([p.tcp for p in chunks])
    assert np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() < .002
    cycle = np.asarray(indices)
    segment = np.concatenate([p.segments for p in chunks])
    grip = np.maximum(.0213, np.concatenate([p.grip for p in chunks]))
    data = dict(t=np.arange(n)/plan.HZ, base=np.c_[tcp-offset, q], tcp=np.c_[tcp, q],
                cycle=cycle, phase=np.concatenate([p.phases for p in chunks]), segment=segment,
                arm=np.tile(arm, (n, 1)), tilt=np.zeros((n, 4)), fingers=np.c_[grip, grip])
    for i, name in enumerate(plan.targets(case)):
        source = plan.nominal_pick(case, case, i)
        goal = case["recycle" if name.endswith("old_lamp") or case["job"] == "I1" else "seat"]
        begin = np.flatnonzero((cycle == i) & (segment == "close"))[0]
        end = np.flatnonzero((cycle == i) & (segment == "open"))[0]
        pose = np.c_[np.tile(source, (n, 1)), q]
        pose[begin:end, :3] = tcp[begin:end]
        pose[end:, :3] = goal
        data[side_score.path_key(name)] = pose
    return data, records


@pytest.mark.parametrize("job,outcome,operations", [
    ("I1", "lamp_delivered", ["tray"]),
    ("I2", "lamp_installed", ["insert"]),
    ("I3", "lamp_exchanged", ["recycle", "insert"]),
])
def test_ordered_single_attempt_and_phase_windows(tmp_path, job, outcome, operations):
    with bench.installed("geometry"):
        case = dict(side_trial.make_case(job, 1201), station_jitter=True)
        data, records = _trace(case)
        result = side_score.score(case, case, data)
        assert result["success"] and result["outcome"] == outcome
        assert all(result["stages"].values())
        if job == "I3":
            prefix = {k: v[data["cycle"] == 0] for k, v in data.items()}
            gate = side_score.score(case, case, prefix, at_boundary=True)
            assert gate["stages"]["old_retreat"] and not gate["success"]
            (tmp_path/"boundary_1.json").write_text(json.dumps(gate))
        items = side_stages._manifest(tmp_path, case, case, data, result, records)
        assert [item["evidence"]["operation"] for item in items] == operations
        assert all(item["grasp_success"] and item["stages"]["place"]["success"] for item in items)
        if job == "I3":
            assert items[0]["gate"]["next_allowed"]
            assert items[0]["stop_exclusive"] == items[1]["start_tick"]
        # Touching the tray or socket briefly cannot substitute for stable release.
        data["old_lamp" if job == "I3" else "new_lamp"][-20:, 1] += .04
        assert not side_score.score(case, case, data)["success"]


@pytest.mark.parametrize("job", bench.JOBS)
def test_nominal_robot_clearance_against_static_table_and_wall(tmp_path, job):
    pytest.importorskip("mujoco")
    with bench.installed("geometry"):
        case, _, report = _compose(tmp_path, job)
        data, _ = _trace(case)
        stage = side_clearance._stage(dict(case, platform="x650_tilt"), report)
        model = X650Model("tilt")
        links = list(side_clearance._robot(model, side_clearance._links(model, data)))
        fixtures = list(side_clearance._fixtures(stage, case, data))
        audit = side_clearance._scan(links, fixtures, data)
        assert not audit["nonpositive_pairs"]
        assert audit["minimum_non_push"]["distance_m"] >= .01169
