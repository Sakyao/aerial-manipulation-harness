"""PhysX execution and evidence placement. No Isaac or CUDA imports needed."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from ambench_harness.x650 import physics_device as device
from scripts import compare_x650_benchmark as compare, x650_benchmark as batch
from scripts import x650_parallel as parallel, x650_grasp_stage as stage
from scripts import x650_horizontal, x650_tabletop, x650_visual_harness


def scene(gpu, broadphase):
    prim = Mock()
    values = {"physxScene:enableGPUDynamics": gpu, "physxScene:broadphaseType": broadphase}
    prim.GetAttribute.side_effect = lambda key: Mock(Get=lambda: values[key])
    return NS(stage=Mock(GetPrimAtPath=Mock(return_value=prim)), cfg=NS(physics_prim_path="/Physics"))


@pytest.mark.parametrize("gpu", [True, False])
def test_readback_requires_both_dynamics_and_tensor(gpu):
    expected, other = ("cuda:0", "cpu") if gpu else ("cpu", "cuda:0")
    phase = "GPU" if gpu else "MBP"
    record = device.inspect_scene(scene(gpu, phase), NS(device=expected), expected)
    device.verify(dict(device=expected, physx=record), expected)
    with pytest.raises(ValueError):
        device.inspect_scene(scene(not gpu, phase), NS(device=expected), expected)
    with pytest.raises(ValueError):
        device.inspect_scene(scene(gpu, phase), NS(device=other), expected)
    with pytest.raises(ValueError):
        device.inspect_scene(scene(gpu, "wrong"), NS(device=expected), expected)
    with pytest.raises(ValueError):
        device.verify(dict(device=expected, physx=record), other)


def test_legacy_cpu_never_backs_a_cuda_claim():
    device.verify({}, "cpu")
    device.verify({"device": "cpu"}, "cpu")
    for malformed in ({}, {"device": "cuda:0"}, {"device": "cpu"}):
        with pytest.raises(ValueError):
            device.verify(malformed, "cuda:0")
    with pytest.raises(ValueError):
        device.planned({"physics_device": "cuda:2"})
    assert device.normalize("cuda") == "cuda:0"


def test_device_independent_of_card_and_bound_to_shard(tmp_path, capsys):
    args = ["--seed", "5", "--jobs", "K1", "K2", "--gpu", "2",
            "--kit-roots", str(tmp_path/"kit"), "--arc-solver", str(tmp_path/"build"),
            "--output", str(tmp_path/"out"), "--dry-run"]
    plans = []
    for extra in (["--physics-device", "cpu"], []):
        assert parallel.main(args + extra) == 0
        plans.append(json.loads(capsys.readouterr().out))
    assert plans[1] == dict(plans[0], physics_device="cuda:0")
    config = NS(output=tmp_path, arc_solver=tmp_path, physics_device="cuda:0")
    for job in batch.JOBS:
        cmd = parallel.command(config, ["geometry", job, 5], tmp_path)
        assert cmd[cmd.index("--physics-device")+1] == "cuda:0"
        plan = dict(kit_root="k", arc_solver="s", video="all", physics_device="cuda:0")
        worker = batch._command(plan, tmp_path, job, 5)
        assert worker[worker.index("--device")+1] == "cuda:0"


def test_no_mixed_resume_merge_or_comparison(tmp_path):
    folders = [tmp_path/"cpu", tmp_path/"gpu"]
    for seed, root in enumerate(folders):
        root.mkdir()
        plan = dict(jobs=["K1"], seeds=[seed], protocol=batch.PROTOCOL, video="first",
                    kit_root=str(tmp_path/"kit"), arc_solver=str(tmp_path/"build"))
        if seed:
            plan["physics_device"] = "cuda:0"
        (root/"manifest.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        batch.main(["verify", "--input", *map(str, folders), "--output", str(tmp_path/"merged")])
    with pytest.raises(SystemExit):
        batch.main(["run", "--jobs", "K1", "--seed", "0", "--kit-root", str(tmp_path/"kit"),
                    "--arc-solver", str(tmp_path/"build"), "--resume", "--output", str(folders[0])])
    with pytest.raises(ValueError, match="physics device"):
        compare.compare({}, {"physics_device": "cuda:0"})
    assert not (tmp_path/"merged").exists()


def test_stage_backend_is_fixed_at_preparation(tmp_path, capsys):
    args = ["--gpu", "1", "--kit-roots", str(tmp_path/"kit"), "--arc-solver", str(tmp_path/"solver"),
            "--output", str(tmp_path/"out"), "--dry-run"]
    assert stage.main(["prepare", "--seed", "5", "--jobs", "K1", "K2",
                       *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["physics_device"] == "cuda:0" and stage._expected_preparation(plan) == plan
    source = tmp_path/"prepared"
    source.mkdir()
    (source/"plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        stage.main(["run", "--input", str(source), "--methods", "stable", "--physics-device", "cpu", *args])


@pytest.mark.parametrize("cli", [x650_horizontal, x650_tabletop, x650_visual_harness])
def test_agent_plan_separates_model_and_physics(tmp_path, capsys, cli):
    model = tmp_path/"model"
    model.mkdir()
    (model/"config.json").write_text("{}")
    args = ["run", "--gpu", "2", "--model-gpu", "3", "--model", str(model), "--seed", "11",
            "--kit-roots", str(tmp_path/"kit"),
            "--arc-solver", str(tmp_path/"build"), "--output", str(tmp_path/"out"), "--dry-run"]
    if cli == x650_tabletop:
        args.extend(["--modes", "vlm"])
    assert cli.main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["model_gpu"] == 3 and data["physics_device"] == "cuda:0"
