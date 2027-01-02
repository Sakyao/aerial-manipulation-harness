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
    with pytest.raises(ValueError, match="policy"):
        phases.evaluate_search(None, initial=None)
    with pytest.raises(ValueError, match="policy"):
        phases.evaluate_navigation(None, initial=None, estimate=(1, 2, 3))


@pytest.mark.parametrize("stage", ["search", "navigation"])
def test_independent_view_stages_and_launch_guard(stage, tmp_path, capsys, monkeypatch):
    root = tmp_path/"new"
    monkeypatch.delenv("X650_ARC_BUILD", raising=False)
    args = ["--suite", "stage", "--seed", "7", "--stages", stage]
    assert cli.main(["plan", *args]) == 0
    assert stage+" 12目标" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["run", *args, "--gpu", "0", "--output", str(root)])
    assert "--arc-solver" in capsys.readouterr().err and not root.exists()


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


def test_frozen_perception_cannot_trigger_inference_or_replace_a_grasp(tmp_path, monkeypatch):
    from ambench_harness.x650.evaluation import frozen_perception as frozen
    from scripts import x650_parallel

    old, out, solver = tmp_path/"previous", tmp_path/"next", tmp_path/"solver"
    solver.mkdir()
    write(old/"inputs/plan.json", {})
    for kind, files in frozen.FILES.items():
        for name in files:
            write(old/kind/name, {"tag": name})
    write(old/"grasp/result.json", {"success": True})
    args = cli.parser().parse_args(["run", "--suite", "stage", "--transport", "direct", "--seed", "55",
        "--stages", "perception", "operation", "--perception", "pointing", "segmentation",
        "--stage-methods", "surface", "segmented", "--gpu", "1", "--arc-solver", str(solver),
        "--prepared-perception", str(old), "--output", str(out)])
    steps = plan.matrix(**plan.selection(args))
    with pytest.raises(ValueError, match="prepared-inputs"):
        plan.runtime(args, steps, out)
    args.prepared_inputs = old/"inputs"
    opts = plan.runtime(args, steps, out)
    assert "model" not in opts and "sam" not in opts
    monkeypatch.setattr(x650_parallel, "model_slot", pytest.fail)
    out.mkdir()
    receipt = opts["frozen_perception"]
    for step in steps:
        if step["kind"] in frozen.FILES:
            with cli.model_reservation(out, step, opts):
                assert plan.launch(out, step, opts)[1] == "verify"
                frozen.copy_step(out, step["kind"], receipt)
    assert receipt["files"] == frozen.checksums(out, ["points", "masks"])
    assert not (out/"grasp").exists()
    with pytest.raises(FileExistsError):
        frozen.copy_step(out, "points", receipt)
    write(old/"points/responses.json", {"changed": True})
    with pytest.raises(ValueError, match="changed"):
        frozen.copy_step(tmp_path, "points", receipt)
    (old/"points/responses.json").rename(old/"other.json")
    (old/"points/responses.json").symlink_to(old/"other.json")
    with pytest.raises(ValueError, match="linked"):
        frozen.register(old, steps)


def test_argv_dependencies_and_dedicated_gpu(tmp_path):
    model = tmp_path/"model"
    write(model/"config.json", {})
    solver = tmp_path/"arc"
    solver.mkdir()
    args = cli.parser().parse_args(["run", "--suite", "all", "--transport", "direct", "--seed", "55", "--perception", "segmentation",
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


def test_status_distinguishes_progress_from_scored_results(tmp_path, capsys):
    step = dict(kind="stage", methods=["surface", "segmented"], name="grasp", count=24)
    rows = [dict(method="surface", grasped=True), dict(method="surface", grasped=None),
            dict(method="segmented", grasped=False)]
    write(tmp_path/"grasp/progress.json", dict(planned=24, checked=3, running=[], rows=rows,
                                               issues=[{"cell": ["segmented-1", "K2", 7]}]))
    assert results.status(tmp_path, [step]) == 1
    out = capsys.readouterr().out
    assert "进度 3/24 已检查" in out and "异常 1" in out
    assert "抓稳 1/1，另有 1 项未判分" in out and "抓稳 0/1" in out
    assert "抓稳 3/24" not in out
    auto = dict(kind="autonomy", methods=["dynamic"])
    lines = list(results.progress_lines(auto, dict(rows=[dict(method="protocol",success=True),
                                                        dict(method="protocol",success=False)])))
    assert len(lines) == 1 and "整单成功 1/2" in lines[0]


def test_launch_does_not_retry_or_overwrite(tmp_path, monkeypatch):
    root = tmp_path/"root"
    solver = tmp_path/"solver"
    solver.mkdir()
    calls = []

    def fail(cmd, log):
        calls.append(cmd)
        raise cli.subprocess.CalledProcessError(7, cmd)

    monkeypatch.setattr(cli, "invoke", fail)
    argv = ["run", "--suite", "stage", "--stages", "operation", "--seed", "10", "--gpu", "0", "--transport", "direct",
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


def test_recovery_denominator_requires_a_delivered_disturbance():
    pairs = []
    for seed, reached in enumerate((False, True)):
        arms = [dict(record("recovery", f"dynamic-{method}-interrupted", replans=n,
                            success=ok, approach_executed=(reached or ok)), seed=seed)
                for method, n, ok in (("single", 0, False), ("feedback", 1, True))]
        pairs.extend(dep.recovery_pairs(arms))
    stats, = (p for p in dep.summarize_recovery(pairs) if p["job"] == "all")
    assert stats["pairs"] == 2 and stats["both_reached"] == stats["eligible"] == stats["rescued"] == 1
    assert stats["rescue_rate"] == 1.
    actions = [dict(action=dict(skill=skill), tick=tick) for tick, skill in enumerate(("change_view","approach","inspect"))]
    assert dep.reached_approach(actions)
    assert not dep.reached_approach(actions[:2])
    actions[1]["veto"] = "obstacle"
    assert not dep.reached_approach(actions)


def test_side_step_without_task_motion_is_not_a_localization_handoff():
    row = record("autonomy", "dynamic", held=0, entered=0, success=False)
    events = [{"action":{"skill":"change_view"}, "selection":{"initial_view":{}}},
              {"action":{"skill":"stop"}}]
    data = dep.live_metrics(row, events)
    assert data["view_change"] and not data["motion"] and data["contact"] is None
    events[-1]["action"]["skill"] = "approach"
    assert dep.live_metrics(row, events)["motion"] is True
    events[-1]["veto"] = "navigation_budget"
    assert dep.live_metrics(row, events)["motion"] is False


def test_visible_surface_stats_keep_unavailable_and_unpaired_separate():
    probes = {("K1", i, 1):dict(hit=False, source_sha256="a",
              localization={"surface":{"error_mm":e}}) for i,e in enumerate((None, 2., 6., 10.))}
    rows = [dict(record("stage", "surface", source_sha256="a", surface_error_mm=error,
                        success=i == 1), seed=i)
            for i,error in enumerate((None,2.,6.))]
    summary = dep.analyze(rows, probes)
    all_jobs, = (v for v in summary["localization"] if v["job"] == "all")
    assert (all_jobs["planned"],all_jobs["available"]) == (4,3)
    assert all_jobs["mean_mm"] == all_jobs["median_mm"] == 6.
    assert all_jobs["held_mean_mm"] == 2. and all_jobs["failed_mean_mm"] == 6.
    assert all_jobs["held"] == all_jobs["failed"] == 1
    probes["K1",2,1]["localization"]["surface"]["error_mm"] = 5.
    with pytest.raises(ValueError):
        dep.analyze(rows, probes)


def test_live_transition_is_not_an_isolated_navigation_score():
    row = record("autonomy", "roles", held=0, entered=0, success=False)
    row["handoff"] = dep.live_metrics(row, [{"action":{"skill":"stop"}}])
    stats = dep.analyze([row], {})
    assert {r["metric"] for r in stats["metrics"]} == {"motion"}
    assert "navigation" in stats["absent_phases"]
    assert sum(r["missing_after_fail"] for r in stats["dependencies"] if r["job"] == "all") == 1


def test_model_calls_are_separate_from_tool_selection_and_execution():
    data = [
        dict(suite="autonomy", method="dynamic", model_calls=5, entered=0,
             tools=[dict(backend="nominal"), dict(backend=None, reason="tool_declined")]),
        dict(suite="autonomy", method="dynamic", model_calls=3, entered=0,
             tools=[dict(backend=None, reason="invalid_tool_choice")]),
        dict(suite="autonomy", method="joint", model_calls=2, entered=1, tools=[]),
        dict(suite="stage", method="stable", entered=1),
    ]
    usage = results.autonomy_usage(data)
    assert usage["dynamic"] == dict(orders=2, model_calls=8, choices=3, selected=1,
                                     declined=1, invalid=1, orders_before_grasp=2)
    assert usage["joint"]["model_calls"] == 2 and usage["joint"]["choices"] == 0
    assert "stable" not in usage


def test_stop_and_terminal_verdict_are_not_conflated():
    a = results.score_row("autonomy", "dynamic", "I1", 8, False, "obstacle_in_sweep", 1, 0, 0)
    a.update(outcome="old_no_grip", stop_reason="obstacle_in_sweep")
    b = dict(a, job="I2", entered=1, stop_reason=None)
    c = dict(b, job="I3", held=1, required=2)
    d = dict(b, held=1, outcome="lost_before_release")
    ok = dict(d, success=True)
    fields = list(results.stopping_points([a,b,c,d,ok]))
    assert len(fields) == 4
    assert fields[0][-3:] == ["未进入抓取", "old_no_grip", "obstacle_in_sweep"]
    assert fields[1][-3:] == ["进入但未抓稳", "old_no_grip", "—"]
    assert fields[2][-3] == "部分目标抓稳"
    assert fields[3][-3] == "全部抓稳后未交付或终态未通过"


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
    args = cli.parser().parse_args(["run", "--suite", "all", "--transport", "direct", "--gpu", "2", "--model-gpu", "0",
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


def reset_loss(folder, plan_hash):
    write(folder/"case.json", dict(scene="workcell", job="K1", seed=2))
    (folder/"failure.txt").write_text("isaac_plant.py\nself.sim.reset()")
    folder.with_suffix(".log").write_text("CUDA error: out of memory")
    files = {p.name:results.digest(p) for p in folder.iterdir()}
    write(folder/"exit.json", dict(returncode=1, plan_sha256=plan_hash, files=files))


def test_initial_physx_allocator_needs_complete_evidence(tmp_path):
    from ambench_harness.x650.evaluation import supplement

    folder = tmp_path/"K1-2"
    reset_loss(folder, "hash")
    failure = folder/"failure.txt"
    failure.write_text("isaac_plant.py\nself.sim.reset()\nFailed to create articulation")
    record = results.read(folder/"exit.json")
    record["files"][failure.name] = results.digest(failure)
    write(folder/"exit.json", record)
    log = folder.with_suffix(".log")
    markers = ["PxgCudaDeviceMemoryAllocator failed to allocate memory",
               "Unable to create scene", "Not enough GPU memory"]
    for missing in markers:
        log.write_text("\n".join(m for m in markers if m != missing))
        with pytest.raises(ValueError, match="显存"):
            supplement.preflight_loss(folder, "hash")
    log.write_text("\n".join(markers))
    assert supplement.preflight_loss(folder, "hash")["log_sha256"] == results.digest(log)
    write(folder/"observations.json", [])
    with pytest.raises(ValueError, match="观测"):
        supplement.preflight_loss(folder, "hash")


def test_explicit_reconciliation_only_before_first_exposure(tmp_path):
    from ambench_harness.x650.evaluation import supplement

    folder = tmp_path/"K1-2"
    reset_loss(folder, "hash")
    assert supplement.preflight_loss(folder, "hash")["seed"] == 2
    with pytest.raises(ValueError):
        supplement.preflight_loss(folder, "wrong")
    write(folder/"selection_reply.json", {})
    with pytest.raises(ValueError, match="观测"):
        supplement.preflight_loss(folder, "hash")


@pytest.mark.parametrize("field", ["sources", "model_config_sha256", "industrial_layout",
                                    "grounding", "physics_device", "solver", "video"])
def test_supplement_cannot_change_method_or_evidence(field):
    from ambench_harness.x650.evaluation import supplement

    plan_a = {field:"old", "seeds":[1,2], "model_gpu":1}
    plan_b = {field:"old", "seeds":[2], "model_gpu":2}
    assert supplement.same_experiment(plan_a, plan_b)
    assert not supplement.same_experiment(plan_a, dict(plan_b, **{field:"new"}))


def test_reconcile_preserves_failed_scores_and_requires_every_model_record(tmp_path, monkeypatch):
    from ambench_harness.x650.evaluation import supplement
    from scripts import x650_visual_harness as visual

    root, extra = tmp_path/"primary", tmp_path/"supplement"
    for dest, seeds in ((root, [1,2]), (extra, [2])):
        select = dict(suite="autonomy", jobs=["K1"], seeds=seeds, grounding=["roles"])
        grid = plan.matrix(**select)
        write(dest/"evaluation.json", dict(selection=select, runtime={"physics_device":"cpu"}, steps=grid))
        group = dest/"roles-001"
        is_original = dest == root
        write(dest/"state.json", dict(status="stopped" if is_original else "finished", exit_code=int(is_original),
                                      current="roles-001" if is_original else None,
                                      completed=[] if is_original else ["roles-001"]))
        meta = dict(sources=visual._sources(), protocol=visual.agent.PROTOCOL,
                    jobs=["K1"], seeds=seeds, cells=visual.cells(["K1"], seeds, "roles"),
                    grounding="roles", industrial_layout="seeded", video=True, model_gpu=0,
                    requested_model_gpu=0, simulation_gpus=[1], requested_simulation_gpus=[1],
                    allow_model_swap=False, calls_per_cell=10, model_budget=10*len(seeds))
        manifest = write(group/"plan.json", meta)
        folder = group/"surface"/f"K1-{seeds[0]}"
        write(folder/"case.json", dict(scene="workcell", job="K1", seed=seeds[0]))
        events = write(folder/"events.json", [dict(action={"skill":"stop"})])
        write(folder/"result.json", {})
        receipt = write(folder/"exit.json", dict(plan_sha256=results.digest(manifest), returncode=0,
                                                files={"events.json":results.digest(events)}))
        row = dict(job="K1", seed=seeds[0], success=False, outcome="no_grasp", held=0, entered=0, stages={},
                   required=1, model_calls=1, receipt_sha256=results.digest(receipt))
        issues = []
        if is_original:
            primary_row = row
            reset_loss(group/"surface/K1-2", results.digest(manifest))
            issues.append(dict(cell=["surface","K1",2], reason="worker exited 1"))
        else:
            write(group/"summary.json", dict(protocol=meta["protocol"], rows=[row], verified=1,
                                             grounding="roles", industrial_layout="seeded"))
        write(group/"progress.json", dict(planned=len(seeds), checked=1, rows=[row], running=[], issues=issues))
    monkeypatch.setattr(visual, "inspect", lambda *a:primary_row)
    monkeypatch.setattr(visual, "report", lambda path:results.read(path/"summary.json"))
    monkeypatch.setattr(visual, "audit_calls", lambda *a:1)
    steps, device = results.registration(root)
    result = supplement.reconcile(root, steps, device, [extra])
    assert result["original_checked"] == 1 and len(result["rows"]) == 2
    assert sum(r["success"] for r in result["rows"]) == 0
    assert result["supplements"][0]["seed"] == 2
    assert not (root/"roles-001/summary.json").exists()
    with pytest.raises(ValueError, match="重复"):
        supplement.reconcile(root, steps, device, [extra, extra])
    monkeypatch.setattr(visual, "audit_calls", lambda *a:2)
    with pytest.raises(ValueError, match="模型"):
        supplement.reconcile(root, steps, device, [extra])
