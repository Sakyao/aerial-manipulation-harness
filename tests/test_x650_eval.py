"""CPU-only contract tests. Synthetic observations below are not Isaac results."""
import json
from types import SimpleNamespace

import pytest

from ambench_harness.stage_report import PHASES
from ambench_harness.x650.evaluation import dependencies as dep, phases, plan, results
from scripts import x650_eval as cli


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def test_phase_catalog_and_public_boundaries():
    assert list(phases.PHASES) == ["search", "perception", "navigation", "operation", "recovery"]
    assert [r["title"] for r in phases.catalog().values()] == list(PHASES)
    assert not set(phases.Observation.__annotations__).intersection(
        {"job", "seed", "target", "world", "reward", "success", "truth", "expert"})
    with pytest.raises(NotImplementedError):
        phases.evaluate_search(None, initial=None)
    with pytest.raises(NotImplementedError):
        phases.evaluate_navigation(None, initial=None, estimate=(1, 2, 3))


@pytest.mark.parametrize("stage", ["search", "navigation"])
def test_missing_stage_fails_closed(stage, tmp_path, capsys):
    root = tmp_path/"new"
    with pytest.raises(SystemExit):
        cli.main(["run", "--suite", "stage", "--seed", "7", "--stages", "operation", stage,
                  "--gpu", "0", "--output", str(root)])
    assert "未启动" in capsys.readouterr().err and not root.exists()


def test_preview_is_stateless(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["list"]) == 0
    catalog = capsys.readouterr().out
    assert all(spec.title in catalog for spec in phases.PHASES.values())
    assert cli.main(["plan", "--suite", "stage", "--stages", "perception", "operation",
                     "--seed", "6", "8", "--perception", "segmentation"]) == 0
    output = capsys.readouterr().out
    assert "24目标" in output and "72目标" in output and "stable,surface,segmented" in output
    assert not list(tmp_path.iterdir())


def test_same_grid_and_call_budget_as_visual_runner():
    from scripts import x650_visual_harness as runner
    assert plan.JOBS == tuple(runner.JOBS)
    assert plan.MODEL_LIMIT == runner.service.MAX_BATCH
    seeds = list(range(10))
    grid = plan.matrix("autonomy", None, seeds)
    assert [s["count"] for s in grid] == [45]*4
    for a, b in zip(grid[::2], grid[1::2], strict=True):
        assert a["seeds"] == b["seeds"] and a["layout"] == b["layout"] == "seeded"
    for s in grid:
        method, = s["methods"]
        assert plan.CALLS[method] == runner.agent.budget(method)
        assert runner.cells(s["jobs"], s["seeds"], method)
    assert sum(s["count"] for s in grid) == 180


def test_no_model_for_geometry_or_feedback():
    steps = plan.matrix("stage", None, [3], stages=["operation", "recovery"])
    assert [(s["kind"], s["count"]) for s in steps] == [("prepare", 12), ("stage", 12), ("recovery", 8)]
    assert not any(map(plan.needs_vlm, steps))
    assert steps[-1]["jobs"] == ["K1", "A1"]
    assert plan.matrix("stage", None, [3], stages=["perception"])[-1]["kind"] == "points"
    with pytest.raises(ValueError):
        plan.matrix("stage", ["K1", "A3"], [3], stages=["recovery"])


@pytest.mark.parametrize("argv", [
    ["--suite", "stage", "--seed", "3"],
    ["--suite", "stage", "--stages", "operation", "--perception", "pointing", "--seed", "3"],
    ["--suite", "full", "--grounding", "joint", "--seed", "3"],
    ["--suite", "autonomy", "--seed", "1", "1"],
    ["--suite", "full", "--jobs", "I2", "I2", "--seed", "7"],
    ["--suite", "full", "--seed", "-1"],
])
def test_invalid_plans_do_not_start(argv):
    with pytest.raises(SystemExit):
        cli.main(["plan", *argv])


def test_argv_dependencies_and_dedicated_gpu(tmp_path):
    model = tmp_path/"model"
    write(model/"config.json", {})
    solver = tmp_path/"arc"
    solver.mkdir()
    args = cli.parser().parse_args(["run", "--suite", "all", "--seed", "55", "--perception", "segmentation",
                                   "--gpu", "1", "2", "--model-gpu", "2", "--model", str(model),
                                   "--arc-solver", str(solver), "--sam", str(model), "--output", str(tmp_path/"batch")])
    grid = plan.matrix(**plan.selection(args))
    with pytest.raises(ValueError, match="模型卡"):
        plan.runtime(args, grid, args.output)
    args.model_gpu = 0
    env = plan.runtime(args, grid, args.output)
    assert len(env["kit_roots"]) == 8
    cmds = {s["kind"]:plan.launch(args.output, s, env) for s in grid}
    assert "--track" in cmds["full"] and "aligned" in cmds["full"]
    assert str(args.output/"points/responses.json") in cmds["masks"]
    assert str(args.output/"masks/predictions.json") in cmds["stage"]
    assert "--seed" not in cmds["stage"] and "--model" not in cmds["prepare"]
    for kind in ("prepare", "stage", "autonomy", "recovery", "full"):
        assert "cuda:0" in cmds[kind]
    assert all("--resume" not in cmd for cmd in cmds.values())
    assert not args.output.exists()


def test_launch_does_not_retry_or_overwrite(tmp_path, monkeypatch):
    root = tmp_path/"root"
    solver = tmp_path/"solver"
    solver.mkdir()
    calls = []

    def fail(cmd, log):
        calls.append(cmd)
        raise cli.subprocess.CalledProcessError(7, cmd)

    monkeypatch.setattr(cli, "invoke", fail)
    argv = ["run", "--suite", "stage", "--stages", "operation", "--seed", "10", "--gpu", "0",
            "--arc-solver", str(solver), "--output", str(root)]
    for _ in range(2):
        with pytest.raises(SystemExit):
            cli.main(argv)
    assert len(calls) == 1
    assert results.read(root/"state.json")["exit_code"] == 7
    with pytest.raises(ValueError, match="完整结束"):
        results.collect(root, *results.registration(root))
    assert cli.main(["status", "--input", str(root)]) == 1


def test_verify_never_uses_manifest_as_command(tmp_path):
    select = dict(suite="full", jobs=["K1"], seeds=[5])
    grid = plan.matrix(**select)
    cmd, = list(plan.verification(tmp_path, grid[0], tmp_path/"fresh"))
    assert cmd[0] == "ambench_harness.x650.benchmark_assembly"
    assert cmd[cmd.index("--output")+1] == str(tmp_path/"fresh/geometry")
    grid[0]["name"] = "../../foreign"
    write(tmp_path/"evaluation.json", dict(selection=select, runtime={"physics_device":"cpu"}, steps=grid))
    with pytest.raises(ValueError, match="登记"):
        results.registration(tmp_path)


def record(stage, method, *, held=1, success=True, entered=1, **values):
    return dict(suite=stage, method=method, job="K1", seed=3, index=1, required=1, held=held,
                entered=entered, success=success, stages=[], **values)


def test_missing_opportunities_never_count_as_failed_grasps():
    row = results.score_row("autonomy", "joint", "A3", 8, False, "stop", 3, 0, 0)
    total, aggregate = results.summarize([row])
    for r in (total, aggregate):
        assert r["coverage"] == r["task_rate"] == 0 and r["grasp_rate"] is None
        assert r["failures"] == {"stop":1}
    assert results.fraction(0, 0) == "—"
    assert not list(dep.physical_metrics({"physical":{"stages":{"old_grasp":False}}}, 0))
    assert not list(dep.physical_metrics({"stages":{"grasp":False}}, 0))


def test_matched_inputs_and_no_invented_edges():
    source = "a"*64
    probe = {("K1", 3, 1):dict(source_sha256=source, hit=False, iou=.5)}
    rows = [record("stage", "stable", source_sha256=source),
            record("stage", "segmented", source_sha256=source)]
    scores = dep.analyze(rows, probe)
    assert len(scores["links"]) == 2
    assert all(link["method"] == "segmented" for link in scores["links"])
    links = {x["before"]:x for x in scores["dependencies"] if x["job"] == "all"}
    assert links["hit"]["fail_pass"] == links["iou50"]["pass_pass"] == 1
    assert links["hit"]["rate_after_pass"] is None
    assert "search" in scores["absent_phases"]
    rows[-1]["source_sha256"] = "other"
    with pytest.raises(ValueError, match="观测"):
        dep.analyze(rows, probe)


def test_pairing_separates_absence_from_loss():
    records = [record("stage", "stable", target="can"),
               record("full", "geometry", entered=0, held=0, success=False, targets=[])]
    edge, = [r for r in dep.analyze(records, {})["dependencies"] if r["suite"] == "paired" and r["job"] == "all"]
    assert edge["missing_after_pass"] == 1 and edge["pass_fail"] == 0
    records[1].update(entered=1, targets=["other"], stages=[("grasp", False)])
    with pytest.raises(ValueError, match="目标"):
        dep.analyze(records, {})


def test_recovery_requires_intervention_and_a_failed_control():
    def compare(single, success, replans, condition="interrupted"):
        arms = [record("recovery", f"depth-{method}-{condition}", replans=n, success=ok)
                for method, n, ok in (("single", 0, single), ("feedback", replans, success))]
        pair, = dep.recovery_pairs(arms)
        return SimpleNamespace(**pair)

    assert compare(False, True, 1).rescued
    assert not compare(True, True, 1).rescued
    assert not compare(False, True, 0).rescued
    assert compare(True, False, 1).lost
    normal = compare(False, True, 1, "nominal")
    assert not normal.rescued and normal.nominal_replan
    with pytest.raises(ValueError):
        list(dep.recovery_pairs([record("recovery", "vlm-feedback-nominal", replans=1)]))


def test_live_transition_is_not_an_isolated_navigation_score():
    row = record("autonomy", "roles", held=0, entered=0, success=False)
    row["handoff"] = dep.live_metrics(row, [{"action":{"skill":"stop"}}])
    stats = dep.analyze([row], {})
    assert {r["metric"] for r in stats["metrics"]} == {"motion"}
    assert "navigation" in stats["absent_phases"]
    assert sum(r["missing_after_fail"] for r in stats["dependencies"] if r["job"] == "all") == 1


def fake_stage(root):
    """One synthetic close-up. Separate the original point answer from its computed score."""
    config = dict(suite="stage", jobs=["K1"], seeds=[7], stages=["perception", "operation"],
                  perception=["segmentation"])
    steps = plan.matrix(**config)
    write(root/"evaluation.json", dict(selection=config, steps=steps, runtime={"physics_device":"cpu"}))
    write(root/"state.json", dict(status="finished", exit_code=0, completed=[s["name"] for s in steps],
                                  updated="test", current=None))
    key = dict(job="K1", seed=7, index=1)
    h = "a"*64
    for step in steps:
        path = root/step["name"]
        kind = step["kind"]
        if kind in ("prepare", "stage"):
            testing = kind == "stage"
            meta = dict(jobs=["K1"], seeds=[7], solver="/test", mode="run" if testing else "prepare")
            if testing:
                meta.update(source_plan_sha256=ref, methods=step["methods"])
            meta["cells"] = list(results.expected_cells(step, meta))
            stored = write(path/"plan.json", meta)
            if not testing:
                ref = results.digest(stored)
            n = len(meta["cells"])
            slots = [dict(**key, name="can", sha256=h, method=method, observed=True, mismatch=None,
                          status="scored" if testing else "accepted", grasped=method != "segmented",
                          failure="refusal" if method == "segmented" else None) for method in step["methods"]]
            flights = [dict(cell=c) for c in meta["cells"]]
            write(path/"progress.json", dict(planned=n, checked=n, rows=flights, issues=[], running=[]))
            write(path/"report.json", dict(mode=meta["mode"], slots=slots, ready=True, issues=[]))
        elif kind == "points":
            question = dict(key="K1-7-1", source_sha256=h)
            original = write(path/"responses.json", dict(plan_sha256=ref, rows=[dict(question=question)]))
            write(path/"pointing.json", dict(response_sha256=results.digest(original),
                                            rows=[dict(**key, key="K1-7-1", vlm=dict(hit=True))]))
        else:
            pred = write(path/"predictions.json", dict(plan_sha256=ref, response_sha256=results.digest(original)))
            write(path/"segments.json", dict(predictions_sha256=results.digest(pred),
                                            rows=[dict(**key, source_sha256=h, vlm=dict(iou=.25))]))
    return root


def test_stage_end_to_end(tmp_path, capsys):
    batch = fake_stage(tmp_path/"data")
    target = tmp_path/"review"
    assert cli.main(["report", "--input", str(batch), "--output", str(target)]) == 0
    report = results.read(target/"summary.json")
    assert len(report["rows"]) == 3 and report["accepted_inputs"] == 1
    assert [m["metric"] for m in report["measurements"]].count("hit") == 1
    assert not any(t["task_rate"] is not None for t in report["totals"])
    assert {r["before"] for r in report["links"]} == {"hit", "iou50"}
    assert any(r["metric"] == "iou50" and r["mean_iou"] == .25 for r in report["metrics"])
    assert "建图与搜索 | 未测" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["report", "--input", str(batch), "--output", str(target)])


@pytest.mark.parametrize("file,field,value", [
    ("points/responses.json", "rows", []),
    ("masks/predictions.json", "response_sha256", "other"),
    ("inputs/report.json", "ready", False),
    ("grasp/report.json", "slots", []),
    ("grasp/progress.json", "issues", ["missing"]),
    ("grasp/plan.json", "physics_device", "cuda:0"),
    ("grasp/plan.json", "cells", [["stable-1", "K1", 7]]*3),
    ("evaluation.json", "steps", []),
])
def test_stage_refuses_changed_evidence(tmp_path, file, field, value):
    root = fake_stage(tmp_path)
    write(root/file, dict(results.read(root/file), **{field:value}))
    with pytest.raises(ValueError):
        results.collect(root, *results.registration(root))


def test_replay_checks_original_score_in_both_directions(tmp_path, monkeypatch):
    from scripts import x650_grasp_stage
    root = fake_stage(tmp_path)
    steps, _ = results.registration(root)
    expected = results.read(root/"grasp/report.json")
    monkeypatch.setattr(x650_grasp_stage, "verify", lambda p:expected)
    results.check_recomputed(root, steps[-1], tmp_path/"tmp")
    write(root/"grasp/report.json", dict(expected, invented=True))
    with pytest.raises(ValueError):
        results.check_recomputed(root, steps[-1], tmp_path/"tmp")


def test_free_model_card_only_used_during_model_free_steps(tmp_path):
    args = cli.parser().parse_args(["run", "--suite", "all", "--gpu", "2", "--model-gpu", "0",
                                   "--model", str(tmp_path/"model"), "--arc-solver", str(tmp_path/"solver"),
                                   "--share-idle-model-gpu", "--seed", "1", "--output", str(tmp_path/"out")])
    args.arc_solver.mkdir()
    write(args.model/"config.json", {})
    steps = plan.matrix(**plan.selection(args))
    opts = plan.runtime(args, steps, args.output)
    for step in steps:
        cmd = plan.launch(args.output, step, opts)
        if "--gpu" not in cmd:
            continue
        gpus = cmd[cmd.index("--gpu")+1:cmd.index("--per-gpu")]
        assert gpus == (["2"] if plan.needs_vlm(step) else ["2", "0"])


def test_same_job_seed_controlled_pair(tmp_path, monkeypatch):
    stage = fake_stage(tmp_path/"stage")
    report = results.collect(stage, *results.registration(stage))
    other = tmp_path/"other"
    select = dict(suite="full", jobs=["K1"], seeds=[7])
    steps = plan.matrix(**select)
    write(other/"evaluation.json", dict(selection=select, steps=steps, runtime={"physics_device":"cpu"}))
    write(other/"full/plan.json", {"solver":"/test"})
    task = record("full", "geometry", targets=["can"])
    task.update(seed=7, stages=[("grasp", True)])
    control = dict(source=str(other), physics_device="cpu", steps=steps, rows=[task])
    monkeypatch.setattr(results, "collect", lambda *a:control)
    results.attach_pair(report, other)
    assert [x["downstream"] for x in report["links"] if x["suite"] == "paired"] == [True]
    control["physics_device"] = "cuda:0"
    with pytest.raises(ValueError):
        results.attach_pair(report, other)
