"""Read-only registration checks and score tables. Physical replay stays in the judges."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .. import physics_device
from . import dependencies, frozen_perception, phases
from .plan import JOBS, matrix, require, targets
from .dependencies import ratio


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def registration(root):
    """Accept a unified run or a frozen single/pair of original autonomous outputs."""
    if (root/"evaluation.json").is_file():
        meta = read(root/"evaluation.json")
        steps = matrix(**meta["selection"])
        device = meta["runtime"]["physics_device"]
        require(meta["steps"] == steps and device in physics_device.WORKER_DEVICES,
                "评测清单与登记条件不匹配")
        return steps, device
    # Older captures have no evaluation.json. Never silently accept half of a pair.
    if any((root/m).is_dir() for m in ("joint", "roles")):
        names = ["joint/results", "roles/results"]
    else:
        names = ["results" if (root/"results/plan.json").is_file() else "."]
    plans = [read(root/name/"plan.json") for name in names]
    first = plans[0]
    axes = ("jobs", "seeds", "industrial_layout", "protocol", "model_config_sha256", "sources")
    require(first["protocol"] == "x650-public-visual-harness"
            and all(all(p[key] == first[key] for key in axes) for p in plans),
            "只支持条件一致的自主实验归档")
    variants = [p["grounding"] for p in plans]
    require(len(plans) == 1 or variants == ["joint", "roles"], "归档方法与目录不符")
    steps = matrix("autonomy", first["jobs"], first["seeds"], grounding=variants,
                   layout=first["industrial_layout"])
    for step, name in zip(steps, names, strict=True):
        step["name"] = name
    return steps, physics_device.planned(first)


LABELS = {
    "dynamic": "由模型选择工具", "joint": "一次询问取放位置", "roles": "分开询问动作和位置",
    "geometry": "专家辅助流程，几何选抓姿", "mask": "专家辅助流程，掩码中点选抓姿",
    "stable": "给定目标轮廓", "surface": "指点后用深度提取轮廓", "segmented": "指点后用 SAM 分割轮廓",
    "pointed": "指点后用深度连通区域", "midpoint": "掩码中点", "cloud": "点云范围",
}


def progress_lines(step, data):
    """Progress counts checked trials. Outcome rates only use available judgements."""
    kind = step["kind"]
    if kind == "prepare":
        return
    for method in step["methods"]:
        rows = [r for r in data["rows"] if kind == "autonomy" or r.get("method") == method]
        if not rows:
            continue
        key = "grasped" if kind == "stage" else "success"
        judged = [r[key] for r in rows if type(r.get(key)) is bool]
        unit = {"stage": "抓稳", "view": "视点合格"}.get(kind, "整单成功")
        label = LABELS.get(method, method) if kind != "view" else method
        unscored = len(rows) - len(judged)
        count = f"{sum(judged)}/{len(judged)}" if judged else "暂无判分"
        note = f"，另有 {unscored} 项未判分" if unscored else ""
        yield f"  {label}（{method}）已判样本中{unit} {count}{note}"


def status(root, steps):
    state = root/"state.json"
    if state.is_file():
        last = read(state)
        print("末次调度记录", last["status"], last["updated"], "当前组", last["current"] or "—")
    else:
        print("原始归档，以下为已写入的记录")
    errors = 0
    for s in steps:
        folder = root/s["name"]
        prefix = s["name"]
        if s["kind"] in ("points", "masks"):
            filename = "pointing.json" if s["kind"] == "points" else "segments.json"
            print(prefix, "已写出" if (folder/filename).is_file() else "尚无结果", s["count"], "个目标")
            continue
        progress = folder/"progress.json"
        if not progress.is_file():
            unit = "目标" if s["kind"] in ("prepare", "stage", "view") else "单"
            print(prefix, "尚无进度记录，计划", s["count"], unit)
            continue
        data = read(progress)
        running = Counter(v["gpu"] for v in data["running"])
        issues = data["issues"]
        errors += len(issues)
        checked = data["checked"]
        pending = data["planned"] - checked - len(issues) - sum(running.values())
        units = {"prepare": "准备飞行", "stage": "独立抓取", "view": "视点试验"}.get(s["kind"], "工单")
        print(prefix, units, f"进度 {checked}/{data['planned']} 已检查", "在跑", sum(running.values()),
              dict(running), "未启动", pending, "异常", len(issues))
        for line in progress_lines(s, data):
            print(line)
        for issue in issues[:3]:
            print("  ", issue)
    return int(bool(errors or state.is_file() and last["status"] == "stopped"))


def expected_cells(step, plan):
    kind = step["kind"]
    for j, s in product(step["jobs"], step["seeds"]):
        if kind == "autonomy":
            yield "surface", j, s
        elif kind == "prepare" and f"{j}-{s}" not in plan.get("wall_starts", {}):
            yield "expert", j, s
        elif kind in ("prepare", "stage", "view"):
            for method, i in product(step["methods"], range(1, targets(j)+1)):
                yield f"{method}-{i}", j, s
        else:
            for method in step["methods"]:
                yield method, j, s


def check_grid(path, step, device):
    plan = read(path/"plan.json")
    expected = set(expected_cells(step, plan))
    require(physics_device.planned(plan) == device and len(plan["cells"]) == len(expected)
            and set(map(tuple, plan["cells"])) == expected, f"{path} 设备或任务清单不符")
    if step["kind"] != "full":
        require(plan["jobs"] == step["jobs"] and plan["seeds"] == step["seeds"], "任务或种子与登记不符")
    require(plan.get("transport", "direct") == step.get("transport", "direct"), "控制链路与登记不符")
    progress = read(path/"progress.json")
    require(not progress["issues"] and not progress["running"]
            and progress["planned"] == progress["checked"] == len(progress["rows"]) == len(expected),
            f"{path} 还有未判分的实验或进程异常")
    return plan, progress


def index_rows(rows, step):
    def key(row):
        method = step["methods"][0] if step["kind"] == "autonomy" else row["method"]
        require(type(row["seed"]) is int and type(row["success"]) is bool, "记录缺少确定判分")
        return method, row["job"], row["seed"]

    found = {key(row): row for row in rows}
    expected = set(product(step["methods"], step["jobs"], step["seeds"]))
    require(len(found) == len(rows) and set(found) == expected, "判分重复、缺失或超出计划")
    return found


def stage_slots(path, step, device, *, source=None):
    kind = step["kind"]
    if kind in ("points", "masks"):
        data = read(path/("pointing.json" if kind == "points" else "segments.json"))
        rows = [dict(r, method=step["methods"][0]) for r in data["rows"]]
        raw = path/("responses.json" if kind == "points" else "predictions.json")
        stored = read(raw)
        require(stored["plan_sha256"] == digest(path.parent/"inputs/plan.json"), "感知输入批次已改变")
        if kind == "points":
            require(data["response_sha256"] == digest(raw), "指点回答已改变")
            for r, item in zip(rows, stored["rows"], strict=True):
                question = item["question"]
                require(r["key"] == question["key"] == f"{r['job']}-{r['seed']}-{r['index']}",
                        "指点与目标编号不一致")
                r["source_sha256"] = question["source_sha256"]
        else:
            require(data["predictions_sha256"] == digest(raw)
                    and stored["response_sha256"] == digest(path.parent/"points/responses.json"),
                    "分割结果与指点回答不匹配")
    else:
        plan, _ = check_grid(path, step, device)
        data = read(path/"report.json")
        require(data["ready"] is True and not data["issues"] and physics_device.planned(data) == device
                and plan["mode"] == data["mode"] == ("prepare" if kind == "prepare" else "run"),
                f"{path} 专家观测未通过或抓取未判分")
        rows = data["slots"]
        expected = "accepted" if kind == "prepare" else "scored"
        require(all(r["status"] == expected and r["observed"] for r in rows), "缺少合格的阶段观测")
        if kind == "stage":
            require(plan["methods"] == step["methods"]
                    and plan["source_plan_sha256"] == digest((source or path.parent)/"inputs/plan.json")
                    and all(not r["mismatch"] for r in rows), "抓取方法、输入或复现状态不符")
    slots = {(r["method"], r["job"], r["seed"], r["index"]): r for r in rows}
    want = {(m, j, s, i) for m, j, s in product(step["methods"], step["jobs"], step["seeds"])
            for i in range(1, targets(j)+1)}
    require(set(slots) == want and len(slots) == len(rows), "阶段目标清单重复或缺失")
    return slots


def inspection_rows(path, step, device):
    plan, progress = check_grid(path, step, device)
    data = read(path/"summary.json")
    require(data["protocol"] == plan["protocol"] == "x650_local_inspection"
            and physics_device.planned(data) == device
            and data["phase"] == plan["phase"] == step["phase"]
            and plan["methods"] == step["methods"] and plan["layout"] == step["layout"]
            and data["verified"] == len(data["rows"]) == step["count"], "独立视点计划不符")
    def index(rows):
        cells = {(f"{r['method']}-{r['index']}", r["job"], r["seed"]): r for r in rows}
        require(len(cells) == len(rows) and set(cells) == set(map(tuple, plan["cells"])), "视点身份不匹配")
        return cells
    expected = index(data["rows"])
    require(expected == index(progress["rows"]), "视点汇总与进度不匹配")
    for (group, j, s), row in expected.items():
        folder = path/group/f"{j}-{s}"
        receipt = read(folder/"exit.json")
        require(digest(folder/"exit.json") == row["receipt_sha256"] and receipt["returncode"] == 0
                and receipt["plan_sha256"] == digest(path/"plan.json")
                and receipt["files"]["result.json"] == digest(folder/"result.json"),
                "视点飞行凭证不匹配")
        saved = read(folder/"result.json")
        physics_device.verify(saved, device)
        require(row["phase"] == step["phase"] and type(row["success"]) is bool and
                all(saved[k] == row[k] for k in ("phase","job","seed","index","success","outcome","ticks",
                                                 "views","checks","trace","handoff_error_m","error_mm","visited_voxels")),
                "视点结果不匹配")
        yield dict(row, suite="inspection")


def score_row(kind, method, job, seed, success, reason, required, entered, held,
              *, calls=None, replans=None, index=None):
    require(type(success) is bool and all(type(n) is int for n in (required, entered, held))
            and 0 <= held <= min(entered, required) and (not success or held == required),
            f"{job}-{seed} 抓取或终态计数不一致")
    return dict(suite=kind, method=method, job=job, seed=seed, index=index, required=required,
                entered=min(entered, required), extra_entries=max(0, entered-required),
                held=held, success=success, failure=None if success else reason or "unknown",
                model_calls=calls, replans=replans)


def continuous(path, step, device):
    plan, progress = check_grid(path, step, device)
    kind = step["kind"]
    checked = index_rows(progress["rows"], step)
    if kind == "full":
        # Reuse the original opportunity counter, including late disturbances to prior items.
        from scripts.export_x650_benchmark import _episode
        for (method, job, seed), p in checked.items():
            name = f"{job}-{seed}"
            folder = path/method/name
            audit = read(folder/"audit.json")
            manifest = read(folder/"manifest.json")
            require(manifest.get("transport", "direct") == step.get("transport", "direct"),
                    "整单控制链路与登记不一致")
            row, = audit["jobs"][job]
            require(audit["verified"] is True and audit["checked"] == audit["planned"] == 1
                    and row["verified"] is True and physics_device.planned(audit) == device
                    and audit["protocol"]["version"] == plan["versions"][method]
                    and (row["job"], row["seed"], row["success"], row["outcome"])
                    == (job, seed, p["success"], p["outcome"]), f"{name} 与物理判分不符")
            result = _episode(folder/name, row)
            score = score_row(kind, method, job, seed, result["success"], result["outcome"],
                              result["targets"], result["entered"], result["grasped"])
            yield dict(score, stages=result["stages"], failed_stage=result["failed_stage"],
                       targets=[v["target"] for v in result["spans"] if not v.get("unscored") and
                                not v.get("invalid_start")])
        return
    summary = read(path/"summary.json")
    require(summary["protocol"] == plan["protocol"] and physics_device.planned(summary) == device
            and summary["verified"] == len(checked) and index_rows(summary["rows"], step) == checked,
            f"{path} 汇总与原始进度不符")
    if kind == "autonomy":
        require(plan["grounding"] == summary["grounding"] == step["methods"][0]
                and plan["industrial_layout"] == summary["industrial_layout"] == step["layout"],
                "自主方案或工位布局不符")
    yield from normalize_flights(path, checked, kind, device)


def normalize_flights(path, checked, kind, device):
    plan_hash = digest(path/"plan.json")
    for (method, job, seed), row in checked.items():
        group = "surface" if kind == "autonomy" else method
        folder = path/group/f"{job}-{seed}"
        receipt = read(folder/"exit.json")
        require(receipt["returncode"] == 0 and receipt["plan_sha256"] == plan_hash
                and not (folder/"failure.txt").exists(), f"{folder} 缺少正常退出凭证")
        physics_device.verify(read(folder/"result.json"), device)
        if kind == "autonomy":
            require(row["required"] == targets(job)
                    and row["receipt_sha256"] == digest(folder/"exit.json"),
                    "目标数量或回执不匹配")
            entered, held = row["entered"], row["held"]
        else:
            entered, held = int("inspect" in row["selected_actions"]), int(row["stages"]["grasp"] is True)
        reason = row.get("stop_reason") or row.get("detail") or row["outcome"]
        events = read(folder/"events.json")
        require(receipt["files"]["events.json"] == digest(folder/"events.json"), "决策记录已改变")
        tools = events[0].get("selection", {}).get("tools", []) if events else []
        score = score_row(kind, method, job, seed, row["success"], reason, targets(job), entered, held,
                          calls=row["model_calls"], replans=row.get("replans") if kind == "recovery" else None)
        if kind == "recovery":
            score["approach_executed"] = dependencies.reached_approach(events)
        yield dict(score, tools=tools, outcome=row["outcome"],
                   stop_reason=row.get("stop_reason") or row.get("detail"),
                   stages=list(dependencies.physical_metrics(row, entered)),
                   handoff=dependencies.live_metrics(score, events))


def summarize(rows):
    groups = {}
    for row in rows:
        for job in (row["job"], "all"):
            groups.setdefault((row["suite"], row["method"], job), []).append(row)
    for (suite, method, job), group in groups.items():
        totals = {k:sum(r[k] for r in group) for k in ("success", "required", "entered", "held", "extra_entries")}
        p, e, g = (totals[k] for k in ("required", "entered", "held"))
        failures = Counter(r["failure"] for r in group if not r["success"])
        yield dict(suite=suite, method=method, job=job, scored=len(group), **totals,
                   coverage=ratio(e, p), grasp_rate=ratio(g, e), grasp_coverage=ratio(g, p),
                   task_rate=None if suite == "stage" else ratio(totals["success"], len(group)),
                   failures=dict(failures),
                   model_calls=sum(r["model_calls"] for r in group) if group[0]["model_calls"] is not None else None,
                   replans=sum(r["replans"] for r in group) if group[0]["replans"] is not None else None)


def collect(root, steps, device):
    unified = (root/"evaluation.json").is_file()
    if unified:
        state = read(root/"state.json")
        require(state["status"] == "finished" and state["exit_code"] == 0
                and state["completed"] == [s["name"] for s in steps], "批次尚未完整结束，请使用 status")
    return _collect_paths(root, steps, device, {})


def _collect_paths(root, steps, device, verified_paths):
    rows, inputs, probes, inspections = [], {}, {}, []
    for step in steps:
        path = verified_paths.get(step["name"], root/step["name"])
        kind = step["kind"]
        if kind == "view":
            inspections.extend(inspection_rows(path, step, device))
        elif kind in ("full", "autonomy", "recovery"):
            rows.extend(continuous(path, step, device))
        elif kind == "prepare":
            inputs = {(j, s, i):r["sha256"] for (_, j, s, i), r in stage_slots(path, step, device).items()}
        else:
            for (m, j, s, i), r in stage_slots(path, step, device, source=root).items():
                key = "sha256" if kind == "stage" else "source_sha256"
                require(r[key] == inputs[j, s, i], f"{j}-{s}-{i} 阶段输入已改变")
                if kind == "points":
                    probes[j, s, i] = dict(hit=r["vlm"]["hit"], source_sha256=r[key],
                                            localization=dict(r["vlm"].get("localization", {})))
                elif kind == "masks":
                    require(0 <= r["vlm"]["iou"] <= 1, "掩码 IoU 超出范围")
                    probes[j, s, i]["iou"] = r["vlm"]["iou"]
                    probes[j, s, i]["localization"].update(r["vlm"].get("localization", {}))
                else:
                    score = score_row(kind, m, j, s, r["grasped"], r["failure"], 1, 1,
                                      int(r["grasped"] is True), index=i)
                    localization = probes.get((j,s,i), {}).get("localization", {}).get(m)
                    if localization is not None:
                        folder = path/f"{m}-{i}"/f"{j}-{s}"
                        receipt = read(folder/"exit.json")
                        require(receipt["files"]["decision.json"] == digest(folder/"decision.json")
                                and read(folder/"decision.json")["perception"]["region_sha256"]
                                == localization["region_sha256"], "抓取与定位误差使用了不同的区域")
                        score["surface_error_mm"] = localization["error_mm"]
                    rows.append(dict(score, source_sha256=r[key], target=r["name"]))
    report = build_report(root, steps, device, rows, probes, len(inputs), inspections)
    if (root/"evaluation.json").is_file():
        runtime = read(root/"evaluation.json")["runtime"]
        source = runtime.get("prepared_inputs")
        if "frozen_perception" in runtime:
            receipt = runtime["frozen_perception"]
            kinds = [s["kind"] for s in steps if s["kind"] in frozen_perception.FILES]
            require(source and "points" in kinds and receipt["files"] == frozen_perception.checksums(root, kinds),
                    "复用感知凭证改变")
            report["frozen_perception"] = receipt
        audit_file = root/"inputs/prepared_source.json"
        require(bool(source) == audit_file.is_file(), "复用观测与登记不符")
        if source:
            audit = read(audit_file)
            plan = read(root/"inputs/plan.json")
            require(audit["source"] == source and audit["plan_sha256"] == digest(root/"inputs/plan.json")
                    and audit["receipts"] == [dict(cell=[group, j, s], exit_sha256=digest(
                        root/"inputs"/group/f"{j}-{s}"/"exit.json")) for group, j, s in plan["cells"]],
                    "复用观测凭证改变")
            report["prepared_source"] = source
    return report


def build_report(root, steps, device, rows, probes, count, inspections=()):
    return dict(source=str(root), imported=not (root/"evaluation.json").is_file(), physics_device=device, steps=steps,
                accepted_inputs=count, offline_summary=True, rows=rows, totals=list(summarize(rows)),
                autonomy_usage=autonomy_usage(rows),
                phases=phases.catalog(), inspections=list(inspections), **dependencies.analyze(rows, probes, inspections))


def check_recomputed(root, step, scratch):
    """Bind the stored per-trial reports to independent recomputation, in both directions."""
    kind = step["kind"]
    if kind not in ("prepare", "stage", "full"):
        return  # Visual, recovery and perception runners already compare their summaries.
    from ..check_l1 import _match

    def compare(label, observed, expected):
        _match(label, observed, expected)
        _match(label, expected, observed)

    folder = root/step["name"]
    if kind in ("prepare", "stage"):
        from scripts.x650_grasp_stage import verify
        fresh = json.loads(json.dumps(verify(folder), allow_nan=False))
        require(fresh["ready"] is True, "独立阶段重新判分未通过")
        compare(step["name"], read(folder/"report.json"), fresh)
    else:
        for method in step["methods"]:
            rebuilt = read(scratch/method/"audit.json")
            require(rebuilt["verified"] is True, "整单复核未完成")
            for job in step["jobs"]:
                for row in rebuilt["jobs"][job]:
                    path = folder/method/f"{job}-{row['seed']}"/"audit.json"
                    saved, = read(path)["jobs"][job]
                    compare(str(path), saved, row)


def attach_pair(report, other_root):
    """Compare separate controlled batches. Never treat an autonomous run as a control."""
    other = collect(other_root, *registration(other_root))
    ordered = sorted((report, other), key=lambda d: any(s["kind"] == "full" for s in d["steps"]))
    stages, full = ordered
    left = [s for s in stages["steps"] if s["kind"] == "stage"]
    right = [s for s in full["steps"] if s["kind"] == "full"]
    require(len(left) == len(right) == 1 and not any(s["kind"] == "full" for s in stages["steps"])
            and not any(s["kind"] == "stage" for s in full["steps"]), "需要独立抓取与辅助整单各一批")
    require(stages["physics_device"] == full["physics_device"]
            and all(set(left[0][k]) == set(right[0][k]) for k in ("jobs", "seeds")),
            "配对需要相同物理设备、任务和种子集合")
    a = read(Path(stages["source"])/left[0]["name"]/"plan.json")
    b = read(Path(full["source"])/right[0]["name"]/"plan.json")
    require(a["solver"] == b["solver"], "两组 ARC 求解器路径不一致")
    require(a.get("transport", "direct") == b.get("transport", "direct"), "两组控制链路不一致")
    # Only the matched grasp methods consume the same supplied target mask.
    eligible = {"stable", "midpoint"}
    controls = [r for r in stages["rows"] if r["suite"] == "stage" and r["method"] in eligible]
    tasks = [r for r in full["rows"] if r["suite"] == "full"]
    combined = dependencies.analyze(controls+tasks, {})
    paired = [r for r in combined["links"] if r["suite"] == "paired"]
    require(paired, "没有相匹配的抓取算法。需 stable 与 geometry 或 midpoint 与 mask")
    report["paired_source"] = other["source"]
    report["links"].extend(paired)
    report["dependencies"].extend(dependencies.transitions(paired))


def fraction(n, d):
    return f"{n}/{d} ({100*n/d:.1f}%)" if d else "—"


def autonomy_usage(rows):
    """Count model calls and actual menu answers without claiming a motion was executed."""
    groups = {}
    for r in rows:
        if r["suite"] != "autonomy":
            continue
        usage = groups.setdefault(r["method"], dict(orders=0, model_calls=0, choices=0, selected=0,
                                                   declined=0, invalid=0, orders_before_grasp=0))
        usage["orders"] += 1
        usage["orders_before_grasp"] += int(r["entered"] == 0)
        if usage["model_calls"] is not None:
            if r.get("model_calls") is None:
                usage["model_calls"] = None
            else:
                usage["model_calls"] += r["model_calls"]
        for decision in r.get("tools", ()):
            usage["choices"] += 1
            if decision["backend"] is not None:
                usage["selected"] += 1
            elif decision.get("reason") == "tool_declined":
                usage["declined"] += 1
            else:
                usage["invalid"] += 1
    return groups


def stopping_points(rows):
    """Separate terminal judgement from the observed decision or execution stop."""
    for row in rows:
        if row["suite"] not in ("autonomy", "recovery") or row["success"]:
            continue
        if row["entered"] == 0:
            progress = "未进入抓取"
        elif row["held"] == 0:
            progress = "进入但未抓稳"
        elif row["held"] < row["required"]:
            progress = "部分目标抓稳"
        else:
            progress = "全部抓稳后未交付或终态未通过"
        yield [row["suite"], row["method"], row["job"], row["seed"], progress,
               row.get("outcome") or "—", row.get("stop_reason") or "—"]


def render(report):
    lines = ["# X650 评测汇总", "", f"记录来源 {report['source']}", "",
             f"PhysX 记录 {report['physics_device']}。本表按已存记录离线整理，未新增仿真。原裁判复核请用 verify。",
             "抓稳按已进入的目标计算。整单要求最终交付并通过终态检查。分母为零或不适用显示 —。", ""]
    if report["totals"]:
        lines += ["## 各组分别在测什么", ""]
        for r in report["totals"]:
            if r["job"] != "all":
                continue
            method = r["method"]
            if r["suite"] == "stage":
                lines.append(f"- {method}（{LABELS.get(method, method)}）只考近景抓取，"
                             f"{r['required']} 个目标中抓稳 {r['held']} 个。")
            elif r["suite"] in ("autonomy", "full"):
                title = "自主整单" if r["suite"] == "autonomy" else "辅助整单"
                lines.append(f"- {title} {method}（{LABELS.get(method, method)}）共 {r['scored']} 单，"
                             f"完成 {r['success']} 单。计划 {r['required']} 个目标，"
                             f"进入抓取 {r['entered']} 个，抓稳 {r['held']} 个。")
            else:
                lines.append(f"- 受扰对照 {method} 共 {r['scored']} 单，完成 {r['success']} 单。"
                             "救回数另按配对条件核算。")
        lines.append("")
    usage = autonomy_usage(report["rows"])
    if usage:
        lines += ["## 自主整单中模型做了哪些决定", "",
                  "三种配置都用模型选择技能并从图像定位。动态组还会在技能允许的工具中选择实现。"
                  "选工具的提问已包含在模型总调用中。选择后还要经过运动与安全检查。", "",
                  "| 方法 | 工单数 | 模型总调用 | 其中询问工具 | 选定实现 | 选择停止 | 无效回答 | 未进入抓取的工单 |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, u in usage.items():
            calls = u["model_calls"] if u["model_calls"] is not None else "—"
            lines.append(f"| {name} | {u['orders']} | {calls} | {u['choices']} | {u['selected']} | "
                         f"{u['declined']} | {u['invalid']} | {u['orders_before_grasp']} |")
        lines += ["", "各配置的换视、提问方式、可选工具及调用预算可能不同。"
                  "这张表只比较整套配置的行为，不能单独归因于 Harness 或某个算法。", ""]
    if "supplements" in report:
        lines += ["## 初始化异常与独立补测", "",
                  "下表合并了单独登记的初始化异常补测。原批次保留，已有判分没有替换。", ""]
        for item in report["supplements"]:
            lines.append(f"- {item['method']} {item['job']} / {item['seed']}，首次观测前显存不足。"
                         f"补测目录 {item['source']}")
        lines.append("")
    if "continuation" in report:
        log = report["continuation"]
        lines += ["## 物理初始化中断与续测", "",
                  f"原始目录保持不变。已判分 {log['preserved']} 项，初始化异常单独续测 {len(log['crashed'])} 项。",
                  f"续测与复核记录 {log['source']}", f"后续未启动的实验另行登记于 {log['pending'] or '无'}", ""]
    if "paired_source" in report:
        lines += [f"跨目录配对来源 {report['paired_source']}", ""]
    if report.get("prepared_source"):
        lines += [f"准备飞行复用自 {report['prepared_source']}。完整复核原始输入，未重新飞行采图。", ""]
    if report.get("frozen_perception"):
        lines += [f"感知复用自 {report['frozen_perception']['source']}。已封存指点或分割，未重复推理。", ""]
    if report["accepted_inputs"]:
        lines += [f"独立阶段共验收 {report['accepted_inputs']} 个输入。每种方法复用同一批输入。", ""]
    for s in report["steps"]:
        if s["kind"] in ("full", "prepare", "stage", "autonomy", "recovery", "view"):
            lines.append(f"- {s['name']} 工单 {' '.join(s['jobs'])}，种子 {', '.join(map(str, s['seeds']))}"
                         + (f"，工业布局 {s['layout']}" if "layout" in s else "")
                         + (f"，控制链路 {s['transport']}" if "transport" in s else ""))
    choices = Counter((row["suite"], e["phase"], e["tool"], e["backend"] or "stop")
                      for row in report["rows"] for e in row.get("tools", []))
    choices.update(("inspection", e["phase"], e["tool"], e["backend"] or "stop")
                   for row in report.get("inspections", []) for state in row["trace"]
                   for e in state.get("tools", []))
    if choices:
        lines += ["", "## 动态工具选择", "", "按决策次数统计。选择后仍可被几何或安全检查拒绝。",
                  "", "| 实验 | 阶段 | 工具 | 实现 | 选择次数 |", "|---|---|---|---|---|"]
        lines.extend(f"| {suite} | {phase} | {tool} | {name} | {count} |"
                     for (suite, phase, tool, name), count in sorted(choices.items()))
    lines += ["", "## 五阶段证据", "",
              "定位后的首个运动请求和进入近场操作只能反映交接进度，不能证明定位准确、避障合格或已完成对齐。"
              "缺少独立实验时，不用全程记录替代单测。", "",
              "| 阶段 | 本批记录 | 尚缺的独立能力 |", "|---|---|---|"]
    for key, phase in report["phases"].items():
        measured = sorted({dependencies.METRICS[r["metric"]][1] for r in report["metrics"]
                           if r["phase"] == key})
        lines.append(f"| {phase['title']} | {'、'.join(measured) or '未测'} | {phase['missing']} |")
    if report["metrics"]:
        lines += ["", "| 实验 | 方法 | 记录项目 | 满足 / 可判 | 平均 IoU |", "|---|---|---|---|---|"]
        for r in report["metrics"]:
            if r["job"] == "all":
                metric = dependencies.METRICS[r["metric"]][1]
                average = "—" if r["mean_iou"] is None else f"{r['mean_iou']:.3f}"
                lines.append(f"| {r['suite']} | {r['method']} | {metric} | "
                             f"{fraction(r['passed'], r['eligible'])} | {average} |")
    if report.get("localization"):
        lines += ["", "## 可见表面三维定位", "",
                  "同一帧深度反投影，比较预测区域与标注区域的可见点均值。无有效预测的目标保留在分母中。"
                  "误差以毫米计，抓取分组只包含复用了相同像素区域的试次。",
                  "", "| 区域方法 | 任务 | 可估计 / 计划 | 平均误差 | 中位误差 | 抓稳组均值 | 未抓稳组均值 |",
                  "|---|---|---|---|---|---|---|"]
        for r in report["localization"]:
            values = ["—" if r[k] is None else f"{r[k]:.2f}"
                      for k in ("mean_mm", "median_mm", "held_mean_mm", "failed_mean_mm")]
            lines.append(f"| {r['method']} | {r['job']} | {fraction(r['available'], r['planned'])} | "
                         + " | ".join(values) + " |")
    if report.get("inspections"):
        lines += ["", "## 独立视点飞行", "", "搜索从第一次移动后算起。@mirror 将起点左右翻转。导航的 @ 数字为给定航点的横向偏差（毫米）。",
                  "", "| 阶段 | 工具 | 任务 | 合格 / 计划 | 第一次换视即合格 | 首次合格平均用时（秒） | 失败原因 |", "|---|---|---|---|---|---|---|"]
        for group, values in dependencies._groups(report["inspections"], ("phase", "method")):
            passed = sum(r["success"] for r in values)
            failed = Counter(r["outcome"] for r in values if not r["success"])
            why = "，".join(f"{k} ×{n}" for k, n in failed.items()) or "—"
            first, seconds = "—", "—"
            if group["phase"] == "search":
                from ..flight import HZ
                first = fraction(sum(1 in r["candidates"] for r in values), len(values))
                ticks = [r["trace"][r["candidates"][0]]["tick"] for r in values if r["candidates"]]
                if ticks:
                    seconds = f"{sum(ticks)/len(ticks)/HZ:.2f}"
            lines.append(f"| {group['phase']} | {group['method']} | {group['job']} | "
                         f"{fraction(passed, len(values))} | {first} | {seconds} | {why} |")
    if report["dependencies"]:
        names = {k:v[1] for k,v in dependencies.METRICS.items()}
        names.update(isolated_grasp="独立抓取", continuous_grasp="连续抓取")
        lines += ["", "## 阶段间依赖与配对", "",
                  "只在后项有判分时计算条件比例。独立与连续为同目标对照，其他行为同次执行记录。"
                  "前后项关联不能单独证明因果。", "",
                  "| 方法 | 前项 → 后项 | 前项满足时后项满足 | 前项未满足时后项满足 | 后项未进入 | 前项未进入 |",
                  "|---|---|---|---|---|---|"]
        for r in report["dependencies"]:
            if r["job"] == "all":
                on = fraction(r["pass_pass"], r["pass_pass"]+r["pass_fail"])
                off = fraction(r["fail_pass"], r["fail_pass"]+r["fail_fail"])
                lines.append(f"| {r['method']} | {names[r['before']]} → {names[r['after']]} | {on} | {off} | "
                             f"{r['missing_after_pass']+r['missing_after_fail']} | {r['no_input']} |")
    if report["recovery"]:
        lines += ["", "## 正常与受扰配对", "",
                  "救回率仅统计两组均实际执行抵近且受扰后单次组失败的配对。反馈组必须实际重规划并完成。抵近前停止的工单仍计入整单分母。", "",
                  "| 模式 | 条件 | 配对数 | 双方均抵近 | 单次成功 | 反馈成功 | 救回 / 可救回 | 单次成功而反馈失败 | 重规划次数 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in report["recovery"]:
            if r["job"] == "all":
                saved = (fraction(r["rescued"], r["eligible"]) if r["condition"] == "interrupted"
                         and r.get("eligible") is not None else "—")
                reached = r.get("both_reached") if r.get("both_reached") is not None else "—"
                lines.append(f"| {r['method']} | {r['condition']} | {r['pairs']} | {reached} | {r['single']} | "
                             f"{r['feedback']} | {saved} | {r['lost']} | {r['replans']} |")
    if report["totals"]:
        lines += ["", "## 目标与工单", "",
                  "进入次数按单限制在所需数量内，额外进入数见 JSON。", "",
                  "| 实验 | 方法 | 任务 | 进入 / 计划 | 抓稳 / 进入 | 抓稳 / 计划 | 整单成功 | 失败原因 |",
                  "|---|---|---|---|---|---|---|---|"]
    order = (*JOBS, "all")
    for r in sorted(report["totals"], key=lambda row: (row["suite"], row["method"], order.index(row["job"]))):
        p, e, g = r["required"], r["entered"], r["held"]
        task = fraction(r["success"], r["scored"]) if r["suite"] != "stage" else "—"
        failures = ", ".join(f"{k} ×{v}" for k, v in r["failures"].items()) or "—"
        fields = [r["suite"], r["method"], r["job"], fraction(e, p), fraction(g, e), fraction(g, p), task, failures]
        lines.append("| " + " | ".join(fields) + " |")
    stopped = list(stopping_points(report["rows"]))
    if stopped:
        lines += ["", "## 未完成工单的停止位置", "",
                  "终态描述未达到的结果。停止记录来自当次决策或执行。没有独立记录时显示 —，不推断失败原因。", "",
                  "| 实验 | 方法 | 工单 | 种子 | 已达进度 | 终态 | 停止记录 |", "|---|---|---|---|---|---|---|"]
        for fields in stopped:
            lines.append("| " + " | ".join(str(v).replace("|", "／").replace("\n", " ") for v in fields) + " |")
    return "\n".join(lines)+"\n"


def publish(report, output):
    document = render(report)
    if output:
        output.mkdir(parents=True, exist_ok=False)
        (output/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                     allow_nan=False)+"\n", encoding="utf8")
        (output/"report.md").write_text(document, encoding="utf8")
    print(document, end="")
