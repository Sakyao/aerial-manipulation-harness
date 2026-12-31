"""Synthetic archive and pairing checks, not new simulation evidence."""
from contextlib import nullcontext
import csv
import json

import numpy as np
import pytest

from scripts import compare_x650_can as report
from test_x650_can_study import record
from test_x650_props_check import mock
from test_x650_side_diagnostics import _kitchen


def _save(path, payload):
    path.write_text(json.dumps(payload))


def _probe(tmp_path):
    jobs = {k:mock(k) for k in ("K2", "K3")}
    for data in jobs.values():
        data.update(urdf_sha256=report.digest(report.X650Model("tilt").path), scene_sha256="b"*64)
        attr = dict(value=[.01]*3, strongest_first=[[.01]*3])
        data["objects"][report.can.TARGET]["usd"].update(root_scale=[1., 1., 1.],
            authored={report.can.TARGET:dict(diagonalInertia=attr)})
    data = dict(protocol=report.props_check.VERSION, complete=True, stage="initialized_before_settle",
                engine="isaac_lab_physx", control_ticks=0, asset_changes=False, errors={},
                jobs=jobs, seed=301, planned=list(jobs),
                flagged_objects=[dict(job=k, path=report.can.TARGET) for k in jobs])
    _save(tmp_path/"summary.json", data)
    return data


def test_only_unmodified_301_probe_can_substantiate_original(tmp_path):
    raw = _probe(tmp_path)
    file = tmp_path/"summary.json"
    evidence = report._probe(file)
    assert not evidence["per_historical_episode"]
    assert evidence["jobs"]["K2"]["largest_over_aabb_bound"] > 200
    for update in (dict(seed=302), dict(asset_changes=True), dict(control_ticks=5), dict(complete=False),
                   dict(planned=["K2"]), dict(flagged_objects=[])):
        _save(file, dict(raw, **update))
        with pytest.raises(ValueError):
            report._probe(file)
    raw["jobs"]["K2"]["objects"][report.can.TARGET]["usd"]["root_scale"][1] = .8
    _save(file, raw)
    with pytest.raises(ValueError):
        report._probe(file)


def test_layer_check_allows_only_two_known_wall_texture_prefixes(tmp_path):
    file = tmp_path/"scene.usda"
    def proof(name, content="mass = 0.005", other=None, peer=None):
        file.write_text(content+"\n"+"".join(
            f"  asset inputs:file = @/server/path/{deployment}/src/ambench_harness/unified/textures/"
            f"plastered_wall_02_{kind}_1k.jpg@\n" for deployment, kind in ((name,"diff"),(other or name,"nor_gl"))))
        return report._layer(file, {"layer_sha256":report.digest(file)}, peer), report.digest(file)
    expected, raw = proof("props-v1")
    for version in ("can-physics-v1", "extensions-v1", "freeze-v1"):
        normalized, original = proof(version, peer=raw)
        assert original != raw and normalized == expected
    with pytest.raises(ValueError):
        proof("freeze-v1", "mass = 0.2", peer=raw)
    with pytest.raises(ValueError):
        proof("unknown", peer=raw)
    with pytest.raises(ValueError):
        proof("freeze-v1", other="props-v1")
    with pytest.raises(ValueError):
        report._layer(file, {"layer_sha256":raw}, None)


def test_physics_records_mandatory_only_in_new_trials(tmp_path):
    item = dict(job="K2", seed=301)
    assert report._physics(tmp_path, item, "original", "geometry") is None
    data = record("cylinder")
    path = tmp_path/"physics.json"
    _save(path, data)
    row = dict(item, physics_study=data["protocol"], physics_sha256=report.digest(path))
    assert report._physics(tmp_path, row, "cylinder", "geometry")["tensor_kg_m2"] == data["physx_kg_m2"]
    for mode, method in [("original","geometry"), ("cylinder","mask")]:
        with pytest.raises(ValueError):
            report._physics(tmp_path, row, mode, method)
    _save(path, dict(data, physx_kg=.1))
    with pytest.raises(ValueError, match="digest"):
        report._physics(tmp_path, row, "cylinder", "geometry")
    with pytest.raises(ValueError):
        report._physics(tmp_path, dict(row, physics_sha256=report.digest(path)), "cylinder", "geometry")


def test_hold_timestamp_includes_door_time_and_placement_revocation(monkeypatch):
    case = report.props_check._case("K3", 301)
    target = report.can.TARGET
    scene = dict(anchors={target:[0.]*3}, rotations={target:[1.,0.,0.,0.]}, objects={target:[1.,1.,1.]},
                 sizes={target:[.04,.04,.064]}, destination=case["destination"], receiver=case["receiver"])
    n = 156
    pose = np.tile([1.,1.,1.,0.,0.,0.,1.], (n, 1))
    pose[65:,2] += .11
    data = dict(tcp=pose.copy(), cabinet_can=pose, fingers=np.full((n,2),.022),
                phase=np.repeat(["access", "pick"], [60,96]), t=np.arange(n)/report.HZ)
    item = dict(stages=dict(grasp=dict(start_tick=60,stop_exclusive=n)), grasp_success=True,
                grasp_status="success",closure_commanded=True)
    assert report._first_hold(case, scene, data, item) == 125
    placement = _kitchen(True)
    monkeypatch.setattr(report.diagnostics, "_transfer", lambda *args:placement)
    events = report._events(case, scene, data, item)
    assert events["ticks"]["first_placed"] == 82
    assert events["ticks"]["final_place_confirmation"] is None
    assert events["ticks"]["last_reset"] == 132
    assert not events["retreat_eligible"]
    assert events["seconds"]["first_held"] == pytest.approx(125/120)
    data["fingers"][:] = .031
    with pytest.raises(ValueError, match="grasp"):
        report._events(case, scene, data, item)


def _shards(methods=("geometry", "mask")):
    runs = []
    for method in methods:
        for mode in ("original", "cylinder"):
            rows = []
            for job in ("K2", "K3"):
                for seed in report.SEEDS:
                    pose = [1., 1., 1., 0., 0., 0., 1.]
                    robot = dict(base=pose.copy(), tcp=pose.copy(), fingers=[.02,.02], tilt=[0.]*4, arm=[0.]*3)
                    ok = seed not in ((301, 302) if mode == "original" else (303,))
                    seen = not (job == "K3" and seed == 310)
                    ok = ok and seen
                    events = dict(hold_s=1., carry_start_tilt_deg=.3, open_peak_tilt_deg=.8,
                                  open_tail_rotation_deg=.2, retreat_tail_rotation_deg=.2,
                                  confirmations=[100], retreat_eligible=ok, resets=[], ticks={}, seconds={})
                    rows.append(dict(job=job, method=method, mode=mode, seed=seed, identity=f"{job}-{seed}",
                                     initial=dict(can=pose.copy()), settled=dict(can=pose.copy()), robot=robot,
                                     access={}, events=events, ticks=1200, seconds=10.,
                                     nmpc=dict(mean_ms=1., p95_ms=1.3), success=ok, outcome="fixture",
                                     grasp=seen or None, transport=seen or None, release=seen or None,
                                     place=ok if seen else None, retreat=True if ok else None,
                                     scene_sha256="a"*64, physics=None, files={"result.json":"b"*64}))
            runs.append(dict(method=method, mode=mode, solver_path_hash="solver", records=rows))
    return runs


@pytest.mark.parametrize("methods", [("geometry",), ("geometry","mask")])
def test_deliverables_preserve_all_pairs_and_distinct_denominators(tmp_path, methods):
    result = report.compare(_shards(methods), {})
    assert len(result["comparisons"]) == 2*len(methods)
    for row in result["comparisons"]:
        pairs = row["paired"]
        assert pairs["success"]["common"] == 10 and pairs["success"]["net_pp"] == 10.
        assert pairs["success"]["gained"] == [301, 302] and pairs["success"]["lost"] == [303]
        assert pairs["grasp"]["common"] == (10 if row["job"] == "K2" else 9)
        assert pairs["retreat"]["common"] == (7 if row["job"] == "K2" else 6)
    out = tmp_path/"audit"
    report.write(result, out)
    with pytest.raises(FileExistsError):
        report.write(result, out)
    for filename, count in (("episodes.tsv",40*len(methods)),("pairs.tsv",12*len(methods))):
        with (out/filename).open(encoding="utf-8-sig") as stream:
            assert len(list(csv.DictReader(stream, delimiter="\t"))) == count
    assert report.load(out/"summary.json") == result
    assert "原组没有逐回合" in (out/"summary.md").read_text()


@pytest.mark.parametrize("bad", ["initial", "base", "identity", "duplicate", "missing", "solver"])
def test_invalid_pair_never_becomes_a_physical_loss(bad):
    shards = _shards()
    row = shards[1]["records"][0]
    if bad == "initial":
        row["initial"]["can"][1] += .004
    elif bad == "base":
        row["robot"]["base"][2] -= .006
    elif bad == "identity":
        row["identity"] = "different"
    elif bad == "duplicate":
        shards[0]["records"][1] = shards[0]["records"][0]
    elif bad == "missing":
        shards.pop()
    else:
        shards[2]["solver_path_hash"] = "different"
    with pytest.raises(ValueError):
        report.compare(shards, {})


@pytest.mark.parametrize("mode,method", [("original","geometry"), ("original","mask"),
                                        ("cylinder","geometry"), ("cylinder","mask")])
def test_relocated_shard_strict_protocol_and_k1_skipped(tmp_path, mode, method, monkeypatch):
    batch = report.export.batch
    original = batch.PROTOCOL
    context = (report.can.audit_context(mode, method) if mode == "cylinder" else
               report.mask_study.audit_context() if method == "mask" else nullcontext(batch))
    with context:
        protocol = batch.PROTOCOL
    jobs = (["K1"] if mode == "original" else [])+["K2","K3"]
    plan = dict(protocol=protocol, jobs=jobs, seeds=list(report.SEEDS), video="all", arc_solver="build")
    _save(tmp_path/"manifest.json", plan)
    n = len(jobs)*len(report.SEEDS)
    data = dict(protocol=protocol, planned=n, checked=n, inputs=["/server/archive"], seeds=list(report.SEEDS),
                verified=True, errors=[], jobs={j:[dict(job=j, seed=s, status="verified", verified=True)
                for s in report.SEEDS] for j in jobs})
    _save(tmp_path/"audit.json", data)
    (tmp_path/"logs").mkdir()
    for j in ("K2", "K3"):
        for s in report.SEEDS:
            _save(tmp_path/"logs"/f"{j}-{s}.exit.json", {"returncode":0})
    def recheck(row, source, roots):
        assert source[0] == tmp_path and roots[0][1] == tmp_path
        assert batch.PROTOCOL == protocol and row["job"] != "K1"
        return None, dict(row, outcome="fixture")
    monkeypatch.setattr(report.export, "_recheck", recheck)
    monkeypatch.setattr(report, "_episode", lambda folder, row, *args:row)
    assert len(report._shard(tmp_path, mode, method, {})["records"]) == 20
    assert batch.PROTOCOL is original
    _save(tmp_path/"audit.json", dict(data, verified=False))
    with pytest.raises(ValueError):
        report._shard(tmp_path, mode, method, {})
    _save(tmp_path/"audit.json", data)
    _save(tmp_path/"manifest.json", dict(plan, protocol=dict(protocol, retries=1)))
    with pytest.raises(ValueError):
        report._shard(tmp_path, mode, method, {})
    assert batch.PROTOCOL is original
