"""Synthetic data for the read-only continuity diagnostic, never benchmark outcomes."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.diagnostics import x650_continuity as tool


def _dump(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _identity(n):
    result = np.zeros((n, 7))
    result[:, -1] = 1
    return result


def _shard(root, job="K3", method="geometry", seed=301):
    root.mkdir()
    protocol = tool.benchmark.protocol(method)
    label = protocol["version"]
    policy, route = protocol["observation_policy"], protocol["route_version"]
    marker = dict(proposal_method=policy, perception=protocol["perception"], safety_rule=protocol["safety_rule"])
    folder = root/f"{job}-{seed}"
    folder.mkdir()
    case = dict(job=job, seed=seed)
    if tool._top(job):
        case["target"] = "/World/"+tool.L1_TARGET[job]
    elif job.startswith("K"):
        case["target"] = "/World/meat_can"
    elif job.startswith("A"):
        fruit = ["/World/lemon"]+[f"/World/lemon_{i}" for i in range(2,10)]
        split = 3 if job == "A3" else 1
        case.update(targets=fruit[:split], protected_fruit=fruit[split:])
    else:
        case.update(tool.high_lamp.make_case(job, seed))
    _dump(folder/"case.json", case)
    n = 0 if tool._top(job) else 4
    common = dict(job=job, seed=seed, success=False, outcome="no_grasp", nmpc=dict(solves=120+n, interface="native"),
                  **marker)
    if tool._top(job):
        common.update(observation_policy=policy, viewpoint_tick=None)
    else:
        common.update(method=protocol["selector"]+"_side_expert", route_version=route)
        roles = tool._actors(case)
        arrays = {name:_identity(n) for name in roles}
        if "SlidingDoor" in arrays:
            arrays["SlidingDoor"][-1,1] = .484
            arrays["meat_can"][1,0] = .25
        np.savez(folder/"states.npz", **arrays, t=np.arange(n)/120, phase=["access"]*2+["pick"]*2)
    digest = sha256((folder/"case.json").read_bytes()).hexdigest()
    common.update(edition_evidence=dict(job=job, seed=seed, edition=label, case_sha256=digest))
    raw = dict(common, ticks=n, hz=120, controller="arc_nmpc", fast_control=True, platform="x650_tilt",
               engine="isaac_lab_physx", retries=0)
    raw["edition"] = label
    _dump(folder/"result.json", raw)
    source = Path("/archived-run")/root.name
    row = dict(common, directory=str(source/folder.name), status="verified", verified=True)
    _dump(root/"manifest.json", dict(protocol=protocol, jobs=[job], seeds=[seed]))
    _dump(root/"audit.json", dict(protocol=protocol, inputs=[str(source)], jobs={job:[row]}, seeds=[seed],
                                  checked=1, planned=1, errors=[], verified=True))
    return root


def test_quaternion_sign_shortest_angle_and_distinct_peaks():
    poses = _identity(4)
    poses[1, -1] *= -1
    poses[2:, 3:] = np.array([0., 0., np.sin(np.deg2rad(170)), np.cos(np.deg2rad(170))])
    poses[-1, 0] = .3
    summary = tool._peaks(poses, ["pick","open","open","retreat"])
    assert summary["deg"]["tick0"] == 1 and summary["deg"]["value"] == pytest.approx(20)
    assert summary["mm"] == dict(tick0=2, tick1=3, value=300., phase0="open", phase1="retreat")
    poses = _identity(2)
    poses[1,3:] = [1.,0.,0.,0.]
    assert tool._peaks(poses, ["a","b"])["deg"]["value"] == pytest.approx(180)


@pytest.mark.parametrize("v", [np.nan, np.inf, 0., .8])
def test_bad_quaternions_rejected(v):
    poses = _identity(4)
    poses[1,-1] = v
    with pytest.raises(ValueError):
        tool._peaks(poses, ["a"]*4)


@pytest.mark.parametrize("method", ["geometry","mask"])
def test_shards_and_sources_are_preserved(tmp_path, method):
    source = _shard(tmp_path/"test-shard", method=method)
    original = {p:p.read_bytes() for p in source.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="nine"):
        tool.analyze([source])
    dest = tmp_path/"report"
    args = ["--input", str(source/"audit.json"), "--subset", "--output", str(dest)]
    assert tool.main(args) == 0
    data = json.loads((dest/"continuity.json").read_text())
    assert data["method"] == method and data["edition"] == tool.benchmark.VERSIONS[method] and not data["inputs_rescored"]
    poses = {x["name"]:x for x in data["episodes"][0]["bodies"]}
    assert poses["SlidingDoor"]["mm"]["value"] == 484
    assert poses["meat_can"]["mm"]["value"] == 250
    assert not data["episodes"][0]["success"]
    assert all(p.read_bytes() == b for p,b in original.items())
    with pytest.raises(SystemExit):
        tool.main(args)


def test_one_seed_nine_jobs_all_roles_and_missing_measurements(tmp_path):
    folders = [_shard(tmp_path/job,job) for job in tool.JOBS]
    data = tool.analyze(folders)
    assert data["all_nine"]
    rows = list(tool._rows(data))
    assert len(rows) == 18+12+14+1
    unavailable = [r for r in rows if r["unavailable"]]
    assert len(unavailable) == 6 and all(r["mm_value"] is r["deg_value"] is None for r in unavailable)
    assert {r["name"] for r in rows if r["job"]=="I3"} == {"base","tcp","old_lamp","new_lamp"}
    assert len([r for r in rows if r["role"]=="protected"]) == 14
    tool.write(data,tmp_path/"output")
    with (tmp_path/"output"/"bodies.tsv").open(encoding="utf-8-sig") as stream:
        assert len(list(csv.DictReader(stream, delimiter="\t"))) == len(rows)


def test_l1_csv_poses_and_time_axis(tmp_path):
    states = np.zeros((3,len(tool.STATES.split(","))))
    flight = np.zeros((3,len(tool.FLIGHT.split(","))))
    states[:,0] = flight[:,0] = np.arange(3)/120
    flight[:,1] = [2,3,3]
    states[:,7] = states[:,14] = flight[:,8] = 1
    states[2,1] = .013
    states[2,8] = .004
    flight[1,2] = .001
    np.savetxt(tmp_path/"states.csv", states, header=tool.STATES, delimiter=",", comments="")
    np.savetxt(tmp_path/"flight.csv", flight, header=tool.FLIGHT, delimiter=",", comments="")
    data, phase = tool._trajectory(tmp_path,"K1",3,{}, {})
    assert phase.tolist() == ["lower","open","open"]
    assert {k:tool._peaks(v,phase)["mm"]["value"] for k,v in data.items()} == {"base":1.,"tcp":4.,"meat_can":13.}
    flight[1,0] = 0
    np.savetxt(tmp_path/"flight.csv", flight, header=tool.FLIGHT, delimiter=",", comments="")
    with pytest.raises(ValueError,match="missing action"):
        tool._trajectory(tmp_path,"K1",3,{}, {})


def test_relocation_duplicates_and_mixed_shards(tmp_path):
    root = _shard(tmp_path/"original")
    moved = tmp_path/"relocated"
    root.rename(moved)
    pre = [(Path("/archived-run/original"),moved)]
    assert tool.analyze([moved],roots=pre,subset=True)["seeds"] == [301]
    with pytest.raises(ValueError,match="Duplicate"):
        tool.analyze([moved,moved],roots=pre,subset=True)
    for method in ("mask",):
        second = _shard(tmp_path/method,"K2",method)
        with pytest.raises(ValueError,match="matching"):
            tool.analyze([moved,second],roots=pre,subset=True)


@pytest.mark.parametrize("fault",["case","version","marked","unverified","clock","missing_actor","truncated"])
def test_no_report_on_wrong_source_or_malformed_data(tmp_path, fault):
    root = _shard(tmp_path/"run")
    d = root/"K3-301"
    if fault in ("clock","missing_actor","truncated"):
        with np.load(d/"states.npz") as saved:
            data = dict(saved)
        if fault=="clock":
            data["t"][1] = 0
        elif fault=="missing_actor":
            data.pop("SlidingDoor")
        else:
            data["meat_can"] = data["meat_can"][:2]
        np.savez(d/"states.npz", **data)
    else:
        path = {"unverified":root/"audit.json", "case":d/"case.json"}.get(fault, d/"result.json")
        record = json.loads(path.read_text())
        record.update({"case":{"unexpected":True},"version":{"edition":"x650-nine-midpoint"},
                       "marked":{"proposal_method":"mask_midpoint_v1"},"unverified":{"verified":False}}[fault])
        _dump(path,record)
    dest = tmp_path/"out"
    with pytest.raises(SystemExit):
        tool.main(["--input", str(root), "--subset", "--output", str(dest)])
    assert not dest.exists()
