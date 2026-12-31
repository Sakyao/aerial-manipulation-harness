"""Synthetic schema fixtures only. No physics or model execution."""
import csv
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

pilot = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                             "scripts/export_work_order_pilot.py")))
METHODS = ["geometry", "ggcnn"]
POSE = [0., 0., 0., 1., 0., 0., 0.]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def make_manifest(root, jobs, seed=201, methods=METHODS):
    cases = pilot.unified.build_cases(dict(mission="work_order", jobs=jobs, seeds=[seed]))
    scenes = {c["scene"]: dict(seed=seed, receiver=c["receiver"], destination=c["destination"],
                              anchors=dict.fromkeys(pilot.targets(c), [0., 0., 0.])) for c in cases}
    m = dict(pilot.CONFIG, cases=cases, methods=methods, jobs=jobs, geometry_profile="rim-nearest",
             room=dict(scenes=scenes), task_catalogue=pilot.unified.fingerprint(),
             execution_by_method={m: {} for m in methods}, contact_stop_n={"ggcnn": 2.},
             budget_by_case_s={c["id"]: pilot.missions.duration(c, 18.) for c in cases})
    save(root/"manifest.json", m)
    return cases


def observation(path, case, target, hidden=False):
    path.mkdir(parents=True, exist_ok=True)
    valid = np.full((6, 6), not hidden)
    file = path/"observation.npz"
    np.savez_compressed(file, mask=valid, depth_m=np.ones(valid.shape), position_m=POSE[:3],
                        optical_quat_wxyz=POSE[3:])
    ref = dict(method="capture", case_id=case["id"], target=target, outcome="reference_ready",
               returncode=0, diagnostics=dict(target_instance_ids={"55": target+"/model"},
               target_pixels=int(valid.sum()), observation_sha256=pilot.digest(file)),
               initial_state=dict(poses=dict.fromkeys([target, "tool", "base", "camera"], POSE),
                                  joints=[0.]*4, gripper_m=.09))
    save(path/"grasp.json", ref)
    return ref


def record(root, case, method, statuses):
    base = root/case["id"]/method
    required = pilot.targets(case)
    ref = observation(base.parent/"reference", case, required[0], case["job"] == "K3")
    cycles, start = [], 0
    for i, status in enumerate(statuses):
        folder = base/f"cycle_{i+1}" if i else base
        folder.mkdir(parents=True, exist_ok=True)
        ok = status == "delivery_success"
        entered = status not in ("return_timeout", "door_not_open")
        stages = dict.fromkeys(pilot.SCORES[1:], True if ok else None)
        stages["grasp"] = ok
        order = []
        if i:
            order.append("return")
        elif case["job"] == "K3":
            stages["access"] = entered
            order.append("open_door")
        elif case["job"] == "I2":
            order.append("survey_pin")
        cap = observation(folder/"live", case, required[i]) if order and entered else ref
        if entered:
            order += ["pick"]
        if ok:
            order += ["carry", "lower", "open", "retreat", "finished"]
        n = 61*(len(order)-1)+1
        a = {k: np.zeros((n, *shape)) for k, shape in pilot.SHAPES.items()}
        a["time_s"] = np.arange(n)/pilot.HZ
        a["command"][:, 3] = a["tool_pose"][:, 3] = 1.
        a["base_quat"][:, 0] = a["object_quat"][:, 0] = 1.
        a["jaw_m"][:] = .09
        np.savez_compressed(folder/"trajectory.npz", **a)
        cycle = dict(method=method, case_id=case["id"], target=required[i], protocol=pilot.missions.PROTOCOL,
                     evaluated_stages=list(pilot.STAGES), success=ok, outcome=status, stages=stages,
                     eligible_starts=dict.fromkeys(pilot.STAGES[1:], ok),
                     close_commanded=ok, continuous_hold_s=.5 if ok else 0., max_extraction_m=.12 if ok else 0.,
                     phase_events=[dict(phase=p, time_s=61*j/pilot.HZ) for j, p in enumerate(order)],
                     diagnostics=cap["diagnostics"] if entered else {},
                     initial_state=cap["initial_state"] if entered else None,
                     trajectory="trajectory.npz", trajectory_sha256=pilot.digest(folder/"trajectory.npz"),
                     warmup_s=0., scored_s=(n-1)/pilot.HZ, start_s=start/pilot.HZ, end_s=(start+n-1)/pilot.HZ,
                     directory=str(folder.relative_to(base)))
        cycles.append(cycle)
        start += n
    row = dict(cycles[0])
    if len(required) > 1:
        delivered = [c["target"] for c in cycles if c["success"]]
        row.update(success=delivered == required, cycles=cycles, scored_s=(start-1)/pilot.HZ)
        if case["job"] == "A3":
            row.update(delivered_targets=delivered, harvested_count=len(delivered), required_count=3,
                       protected_fruit_moved=[], outcome="harvest_complete" if row["success"] else "no_grasp")
        else:
            row.update(installed=row["success"], outcome="assembly_complete" if row["success"] else "no_grasp")
    raw = {k: pilot.CONFIG[k] for k in ("platform", "success_protocol", "physics_hz", "grasp_mpc_hz")}
    save(base/"result.json", dict(raw, grasp_trial=row, simulation_seconds=row["scored_s"]))
    save(base/"grasp.json", dict(row, returncode=0, sim_seconds=row["scored_s"]))
    return base


def test_full_order_multiple_targets_missing_second_method_and_pairing(tmp_path):
    root, out = tmp_path/"run", tmp_path/"export"
    fruit, install, can = make_manifest(root, ["A3", "I3", "K1"])
    ok = "delivery_success"
    record(root, fruit, "geometry", ["no_grasp", ok, ok])
    record(root, install, "geometry", ["no_grasp"])
    record(root, install, "ggcnn", [ok, ok])
    record(root, can, "geometry", [ok])
    save(root/can["id"]/"ggcnn"/"grasp.json",
         dict(outcome="runtime_failed", infrastructure_error=True, returncode=1))
    result = pilot.export([root, tmp_path/"absent"], [201, 202], METHODS, out)
    assert result["planned"] == 36 and result["scored"] == 4 and not result["complete"]
    assert len(result["missing"]) == 32 and result["missing_manifests"] == [str(tmp_path/"absent")]
    assert any(row["reason"] == "runtime_failed" for row in result["missing"])
    geom = result["summary"]["geometry"]
    assert geom["all"]["tsr"] == dict(successes=1, n=3, rate=1/3)
    assert geom["all"]["gsr"] == dict(successes=3, n=5, rate=.6)
    assert geom["all"]["not_entered"] == 1 and geom["all"]["no_grasp"] == 2
    assert geom["all"]["stages"]["transport"]["n"] == 3
    assert geom["matched_gsr"]["n"] == 1 and geom["matched_tsr"]["n"] == 1
    ggcnn = result["summary"]["ggcnn"]
    assert ggcnn["all"]["gsr"]["successes"] == 2 and ggcnn["matched_gsr"]["successes"] == 1
    assert ggcnn["by_job"]["K1"]["gsr"]["rate"] is None
    assert len((out/"episodes.tsv").read_text().splitlines()) == 37
    rows = list(csv.DictReader((out/"targets.tsv").read_text().splitlines(), delimiter="\t"))
    assert len(rows) == 48
    assert {r["status"] for r in rows} == {"not_entered", "missing", "attempted"}
    assert all(r["grasp"] == "" for r in rows if r["status"] != "attempted")
    assert all(r["grasp"] == "0" for r in rows if r["outcome"] == "no_grasp")
    assert "32" in (out/"summary.md").read_text()
    assert pilot.read(out/"audit.json")["planned"] == 36
    with pytest.raises(FileExistsError):
        pilot.export([root], [201], METHODS, out)


def test_door_initial_mask_and_live_views_are_distinct(tmp_path):
    door, pin, fruit = make_manifest(tmp_path, ["K3", "I2", "A3"])
    record(tmp_path, door, "geometry", ["door_not_open"])
    k = record(tmp_path, door, "ggcnn", ["no_grasp"])
    record(tmp_path, pin, "geometry", ["delivery_success"])
    record(tmp_path, fruit, "geometry", ["delivery_success", "return_timeout"])
    _, _, result = pilot.analyze([tmp_path], [201], METHODS)
    geo = result["summary"]["geometry"]["all"]
    assert geo["gsr"]["n"] == 2 and geo["not_entered"] == 3
    assert geo["stages"]["access"] == dict(successes=0, n=1, rate=0.)
    assert result["summary"]["ggcnn"]["all"]["no_grasp"] == 1
    (k/"live"/"observation.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        pilot.analyze([tmp_path], [201], METHODS)


@pytest.mark.parametrize(("key", "value"), [
    ("task_catalogue", "older"), ("run_type", "expert_demo"), ("run_type", "stage_replay"),
    ("target", "predicted"), ("references_only", True), ("grasp_retries", 1),
    ("stages", ["grasp"]), ("source", "another/run"), ("motion", {"place": "expert"})])
def test_wrong_cohort_rejected(tmp_path, key, value):
    make_manifest(tmp_path, ["A1"])
    path = tmp_path/"manifest.json"
    m = pilot.read(path)
    (m["stage_eval"] if key in m["stage_eval"] else m)[key] = value
    save(path, m)
    with pytest.raises(ValueError):
        pilot.analyze([tmp_path], [201], METHODS)


def test_duplicate_seeds_and_unplanned_or_duplicate_observations(tmp_path):
    make_manifest(tmp_path, ["A1"])
    for roots, seeds, methods in (([tmp_path]*2, [201], METHODS), ([tmp_path], [201]*2, METHODS),
                                  ([tmp_path], [202], METHODS), ([tmp_path], [201], ["geometry"]*2)):
        with pytest.raises(ValueError):
            pilot.analyze(roots, seeds, methods)


@pytest.mark.parametrize("damage", ["mask", "reset", "raw", "stage", "clock", "retry", "claim", "target"])
def test_inconsistent_episode_not_counted_as_a_failure(tmp_path, damage):
    c, = make_manifest(tmp_path, ["I3"])
    base = record(tmp_path, c, "geometry", ["delivery_success", "delivery_success"])
    row = pilot.read(base/"grasp.json")
    raw = pilot.read(base/"result.json")
    cycle = row["cycles"][1]
    if damage == "mask":
        path = base/"cycle_2"/"live"/"grasp.json"
        r = pilot.read(path)
        r["diagnostics"]["target_instance_ids"] = {"55": "/World/wrong"}
        save(path, r)
    elif damage == "reset":
        cycle["initial_state"]["poses"]["tool"][0] += .05
    elif damage == "stage":
        cycle["stages"]["transport"] = None
    elif damage == "clock":
        cycle["start_s"] += .1
    elif damage == "retry":
        cycle["attempts"] = [{"attempt": 2}]
    elif damage == "claim":
        row["installed"] = False
    elif damage == "target":
        cycle["target"] = row["target"]
    if damage == "raw":
        row["success"] = False
    else:
        raw["grasp_trial"] = {k: row[k] for k in raw["grasp_trial"]}
    save(base/"result.json", raw)
    save(base/"grasp.json", row)
    with pytest.raises(ValueError):
        pilot.analyze([tmp_path], [201], METHODS)
