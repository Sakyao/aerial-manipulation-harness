"""Read-only audit for separately registered, pre-observation GPU allocation losses.

This module cannot start a flight. Ordinary failures, policy abstentions, partial
observations, missing model receipts and unfinished queues are never eligible.
"""
from pathlib import Path

from .. import physics_device
from . import results
from .plan import require
from .results import digest, read


def preflight_loss(folder, plan_hash):
    """Require positive evidence of a failed initial reset before any observation."""
    receipt = read(folder/"exit.json")
    case = read(folder/"case.json")
    name = case["scene"]
    require(name and Path(name).name == name, "场景名称无效")
    allowed = {"case.json", "scene.json", "failure.txt", name+".json", name+".usda"}
    require(all(not p.is_symlink() and (p.name in allowed | {"exit.json"} and p.is_file()
                                      or p.name == "usd" and p.is_dir()) for p in folder.iterdir()),
            "初始化目录含观测、决策或未知文件，禁止补分")
    files = {p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name != "exit.json"}
    require(type(receipt["returncode"]) is int and receipt["returncode"] != 0 and
            receipt["plan_sha256"] == plan_hash and receipt["files"] == files, "退出记录与证据不符")
    log = folder.with_suffix(".log")
    failure = (folder/"failure.txt").read_text()
    require("isaac_plant.py" in failure and "self.sim.reset()" in failure and log.is_file()
            and not log.is_symlink(), "没有首次物理复位显存异常证据")
    trace = log.read_text(errors="replace")
    # PhysX may report its own device allocator error before creating the
    # robot, without surfacing a Python CUDA exception.
    physx = ("Failed to create articulation" in failure and
             all(marker in trace for marker in ("PxgCudaDeviceMemoryAllocator failed to allocate memory",
                                                  "Unable to create scene", "Not enough GPU memory")))
    require("CUDA error: out of memory" in trace or physx, "没有首次物理复位显存异常证据")
    return dict(job=case["job"], seed=case["seed"], case_sha256=files["case.json"],
                failure_sha256=files["failure.txt"], exit_sha256=digest(folder/"exit.json"),
                log_sha256=digest(log))


def same_experiment(a, b):
    """Only resource assignments and registered subset axes may differ."""
    variable = {"cells", "jobs", "seeds", "model_budget", "model_gpu", "simulation_gpus",
                "requested_model_gpu", "requested_simulation_gpus", "allow_model_swap"}
    return {k:v for k,v in a.items() if k not in variable} == {k:v for k,v in b.items() if k not in variable}


def reconcile(root, steps, device, extras):
    """Replay every scored flight, account for all calls, and join exactly the missing cells."""
    from scripts import x650_visual_harness as visual
    from ..check_l1 import _match

    state = read(root/"state.json")
    require(extras and all(s["kind"] == "autonomy" for s in steps) and state["status"] == "stopped"
            and state["exit_code"] and state["completed"] == [s["name"] for s in steps[:-1]]
            and state["current"] == steps[-1]["name"], "仅支持最后一组因初始化异常结束的自主批次")
    rows = []
    for step in steps[:-1]:
        path = root/step["name"]
        _match("original", read(path/"summary.json"), visual.report(path))
        rows.extend(results.continuous(path, step, device))

    step = steps[-1]
    path = root/step["name"]
    plan, progress = read(path/"plan.json"), read(path/"progress.json")
    visual.check_assignment(plan)
    cells = visual.cells(step["jobs"], step["seeds"], step["methods"][0])
    require(plan["sources"] == visual._sources() and plan["cells"] == cells and
            plan["jobs"] == step["jobs"] and plan["seeds"] == step["seeds"] and
            plan["grounding"] == step["methods"][0] and plan["industrial_layout"] == step["layout"]
            and physics_device.planned(plan) == device, "需使用匹配原运行的代码和实验条件")
    require(not (path/"summary.json").exists() and not progress["running"] and progress["issues"]
            and progress["planned"] == len(cells) == progress["checked"]+len(progress["issues"])
            and progress["checked"] == len(progress["rows"]), "原组已出分、仍在执行或存在未启动工单")
    lost = {tuple(x["cell"]) for x in progress["issues"]}
    expected = set(map(tuple, cells))
    require(len(lost) == len(progress["issues"]) and lost <= expected, "原始异常清单无效")
    losses = {}
    for cell in sorted(lost):
        failure = preflight_loss(visual.parallel.folder(path, cell), digest(path/"plan.json"))
        require((failure["job"], failure["seed"]) == cell[1:], "异常身份不一致")
        losses[cell] = failure
    completed = [c for c in cells if tuple(c) not in lost]
    original = {(r["job"], r["seed"]):r for r in progress["rows"]}
    require(len(original) == len(completed) and set(original) == {(j, s) for _, j, s in completed},
            "原始判分清单有缺项或覆盖")
    checked = {}
    for c in completed:
        _, job, seed = c
        fresh = visual.inspect(path, c)
        _match("primary progress", original[job, seed], fresh)
        checked[plan["grounding"], job, seed] = fresh
    require(visual.audit_calls(path, dict(plan, cells=completed)) == sum(r["model_calls"] for r in checked.values()),
            "原批次含未登记的模型调用")
    primary = list(results.normalize_flights(path, checked, "autonomy", device))
    supplement = []
    for extra in extras:
        extra = extra.resolve()
        other, other_device = results.registration(extra)
        require(other_device == device and len(other) == 1 and other[0]["kind"] == "autonomy"
                and (extra/"evaluation.json").is_file(), "补测必须单独登记且使用相同物理后端")
        data = results.collect(extra, other, other_device)
        folder = extra/other[0]["name"]
        require(same_experiment(plan, read(folder/"plan.json")), "补测与原批次的代码、方法、模型或布局不一致")
        _match("supplement", read(folder/"summary.json"), visual.report(folder))
        for row in data["rows"]:
            cell = visual.MODE, row["job"], row["seed"]
            require(cell in losses and row["method"] == plan["grounding"], "不能替换、重判或重复已有样本")
            failure = losses.pop(cell)
            trial = visual.parallel.folder(folder, cell)
            require(failure["case_sha256"] == digest(trial/"case.json"), "补测初始场景不一致")
            supplement.append(dict(failure, source=str(extra), method=row["method"],
                                   supplement_exit_sha256=digest(trial/"exit.json")))
            primary.append(dict(row, supplemental=True))
    require(not losses, "仍有缺失的初始化异常工单")
    results.index_rows(primary, step)
    report = results.build_report(root, steps, device, rows+primary, {}, 0)
    return dict(report, supplements=supplement, original_checked=len(checked), replayed=True)


def completed_stage(root, steps, device, continuation, pending=None):
    """Verify an explicit stage_resume artifact. Do not infer completion from directories."""
    from scripts import x650_stage_resume

    source = root/"grasp"
    state = read(root/"state.json")
    kinds = [s["kind"] for s in steps]
    require(kinds.count("stage") == 1 and set(kinds) <= {"prepare","points","masks","stage","recovery"},
            "仅支持独立阶段批次")
    idx = kinds.index("stage")
    remaining = steps[idx+1:]
    require(state["status"] == "stopped" and state["current"] == "grasp" and state["exit_code"]
            and state["completed"] == [s["name"] for s in steps[:idx]]
            and all(s["kind"] == "recovery" and not (root/s["name"]).exists() for s in remaining)
            and bool(remaining) == bool(pending), "原始中断位置或后续批次不匹配")
    folder = continuation.resolve()
    record = read(folder/"continuation.json")
    require(record["original"] == str(source) and all(r.get("reason") == "gpu_scene_allocation"
            for r in record["crashed"]), "只合并原批次中首次场景创建失败的续测")
    require(x650_stage_resume.verify(folder)["ready"] is True, "未通过续测复核")
    paths = {"grasp": folder}
    if pending:
        pending = pending.resolve()
        more, backend = results.registration(pending)
        require(more == remaining and backend == device, "后续计划或物理后端不一致")
        results.collect(pending, more, device)
        runtime = read(root/"evaluation.json")["runtime"]
        for step in remaining:
            other = pending/step["name"]
            require(read(other/"plan.json")["solver"] == runtime["solver"], "后续控制器不同")
            paths[step["name"]] = other
    data = results._collect_paths(root, steps, device, paths)
    return dict(data, continuation=dict(source=str(folder), preserved=len(record["inherited"]),
                crashed=record["crashed"], pending=str(pending) if pending else None,
                original_plan_sha256=record["plan_sha256"]))
