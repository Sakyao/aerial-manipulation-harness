"""Edition isolation and evidence integrity, with no Kit or physical rollouts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from ambench_harness.x650 import benchmark_v2 as v2
from ambench_harness.unified import missions
from scripts import x650_benchmark as batch
from test_x650_can_study import record


def put(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


def scene(root, job, data=None):
    lamp = job in ("I2","I3")
    name = f"lamp-v1-{job}-301" if lamp else f"{job}_native_301"
    case = dict(job=job, seed=301)
    if not lamp:
        case["scene"] = name
    put(root/"case.json", case)
    layer = root/(name+".usda")
    layer.write_bytes(b"#usda 1.0\n")
    data = data or {}
    if not lamp:
        data["layer_sha256"] = hashlib.sha256(layer.read_bytes()).hexdigest()
    put(root/(name+".json"), data)
    if not job.endswith("1"):
        put(root/"scene.json", data)
    return case


@pytest.mark.parametrize("method", v2.VERSIONS)
@pytest.mark.parametrize("job", batch.JOBS)
def test_worker_protocol_isolation(job,method,tmp_path):
    original = batch.PROTOCOL
    plan = dict(kit_root="kit", arc_solver="build", video="all")
    old_cmd = batch._command(plan,tmp_path,job,301)
    with v2.audit_context(method) as api:
        assert api is batch and batch.PROTOCOL["version"] == v2.VERSIONS[method]
        assert batch.PROTOCOL["retries"] == 0
        cmd = batch._command(plan,tmp_path,job,301)
        assert cmd[3:6] == ["ambench_harness.x650.benchmark_v2", "_worker", method]
        assert cmd[6:] == old_cmd[4:]
        with pytest.raises(ValueError):
            with v2.audit_context(method):
                pass
        with pytest.raises(ValueError):
            missions.receiver_vertices(dict(job="A1",task="lemon"),None)
    assert batch.PROTOCOL is original and batch._command(plan,tmp_path,job,301)==old_cmd
    assert missions.receiver_vertices(dict(job="A1",task="lemon"),None) is None


@pytest.mark.parametrize("job",["K1","I1","I2","I3"])
def test_unmodified_tasks_bind_local_scene_and_reject_edition_swap(job,tmp_path):
    scene(tmp_path,job)
    evidence = v2._evidence(tmp_path,job,301,"geometry")
    assert not {"physics_sha256","fruit_layers"} & evidence.keys()
    put(tmp_path/"result.json",dict(edition=evidence["edition"],edition_evidence=evidence))
    with pytest.raises(ValueError,match="different benchmark"):
        batch._replay(tmp_path,job,301,True)
    with v2.audit_context("mask") as api:
        with pytest.raises(ValueError,match="inconsistent v2"):
            api._replay(tmp_path,job,301,True)
    put(tmp_path/"physics.json",{})
    with pytest.raises(ValueError,match="Unexpected can"):
        v2._evidence(tmp_path,job,301,"geometry")


@pytest.mark.parametrize("method",v2.VERSIONS)
def test_binds_real_time_can_measurement_after_import(tmp_path,method):
    case = scene(tmp_path,"K2")
    config = dict(record("cylinder"), protocol=v2.can_study._tag("cylinder",method))

    def trial(*args):
        put(tmp_path/"physics.json",config)
        return dict(success=False,physics_study=config["protocol"],physics_sha256=v2.can_study._digest(tmp_path/"physics.json"))

    raw = v2._tag_worker(trial,"K2",method)(None,None,case,None,tmp_path)
    assert raw["edition_evidence"]["physics_sha256"] == raw["physics_sha256"]
    put(tmp_path/"physics.json",dict(config,physx_kg_m2=np.eye(3).tolist()))
    with pytest.raises(ValueError,match="mass or inertia"):
        v2._evidence(tmp_path,"K2",301,method)


def test_verifies_fruit_identity_and_actual_reference_before_publishing(tmp_path,monkeypatch):
    folder = tmp_path/v2.LEMON_DIR
    folder.mkdir(parents=True)
    asset = folder/"lemon_01.usd"
    asset.write_bytes(b"synthetic test data")
    monkeypatch.setenv("AMBENCH_ASSET_CACHE",str(tmp_path))
    monkeypatch.setattr(v2,"LEMON_LAYERS",{asset.name:hashlib.sha256(asset.read_bytes()).hexdigest()})
    name = "/World/lemon"
    points = np.random.default_rng(50).normal(size=(718,3))*.01
    sha = hashlib.sha256(np.rint(points*1e9).astype("<i8").tobytes()).hexdigest()
    monkeypatch.setattr(v2,"LEMON_POINTS",sha)
    data = dict(objects={name:[0,0,0]}, anchors={name:[0,0,0]}, rotations={name:[1.,0.,0.,0.]},
                support_vertices={name:points.tolist()})
    scene(tmp_path,"A1",data)
    with pytest.raises(ValueError,match="number of fruit"):
        v2._evidence(tmp_path,"A1",301,"geometry")
    layer = tmp_path/"A1_native_301.usda"
    layer.write_text(f"#usda 1.0\nreferences = @{asset.resolve()}@\n")
    data["layer_sha256"] = hashlib.sha256(layer.read_bytes()).hexdigest()
    put(layer.with_suffix(".json"),data)
    assert v2._evidence(tmp_path,"A1",301,"geometry",live=True)["lemon_count"] == 1
    asset.write_bytes(b"changed")
    with pytest.raises(ValueError,match="lemon layer"):
        v2._evidence(tmp_path,"A1",301,"geometry",live=True)
    assert v2._evidence(tmp_path,"A1",301,"geometry")["local_points_nm_sha256"] == sha
    data["support_vertices"][name][0][0] += .01
    put(layer.with_suffix(".json"),data)
    with pytest.raises(ValueError,match="Unexpected fruit mesh"):
        v2._evidence(tmp_path,"A1",301,"geometry")


def test_cli_worker_restores_bindings_on_failure(monkeypatch):
    current, argv = v2.l1.run, sys.argv
    def stop():
        assert v2.l1.run is not current
        assert sys.argv[1:] == ["--job","K1"]
        raise RuntimeError("simulated launch failure")
    monkeypatch.setattr(v2.l1,"main",stop)
    with pytest.raises(RuntimeError):
        v2._worker("mask", ["--job","K1"])
    assert v2.l1.run is current and sys.argv is argv
