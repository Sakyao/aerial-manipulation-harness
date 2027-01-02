"""Read-only registration checks and score tables. Physical replay stays in the judges."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .. import physics_device
from . import dependencies, phases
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
            unit = "目标" if s["kind"] in ("prepare", "stage") else "单"
            print(prefix, "尚无进度记录，计划", s["count"], unit)
            continue
        data = read(progress)
        running = Counter(v["gpu"] for v in data["running"])
        issues = data["issues"]
        errors += len(issues)
        checked = data["checked"]
        pending = data["planned"] - checked - len(issues) - sum(running.values())
        units = "准备飞行" if s["kind"] == "prepare" else "抓取" if s["kind"] == "stage" else "工单"
        print(prefix, units, f"已检查 {checked}/{data['planned']}", "在跑", sum(running.values()),
              dict(running), "未启动", pending, "异常", len(issues))
        if checked and s["kind"] not in ("stage", "prepare"):
            print("  已检查工单中成功", sum(r["success"] is True for r in data["rows"]), "/", checked)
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
        elif kind in ("prepare", "stage"):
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


def stage_slots(path, step, device):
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
                    and plan["source_plan_sha256"] == digest(path.parent/"inputs/plan.json")
                    and all(not r["mismatch"] for r in rows), "抓取方法、输入或复现状态不符")
    slots = {(r["method"], r["job"], r["seed"], r["index"]): r for r in rows}
    want = {(m, j, s, i) for m, j, s in product(step["methods"], step["jobs"], step["seeds"])
            for i in range(1, targets(j)+1)}
    require(set(slots) == want and len(slots) == len(rows), "阶段目标清单重复或缺失")
    return slots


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
            entered, held = int(row["observations"] == 2), int(row["stages"]["grasp"] is True)
        reason = row.get("stop_reason") or row.get("detail") or row["outcome"]
        events = read(folder/"events.json")
        require(receipt["files"]["events.json"] == digest(folder/"events.json"), "决策记录已改变")
        score = score_row(kind, method, job, seed, row["success"], reason, targets(job), entered, held,
                          calls=row["model_calls"], replans=row.get("replans") if kind == "recovery" else None)
        yield dict(score, stages=list(dependencies.physical_metrics(row, entered)),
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
    rows, inputs, probes = [], {}, {}
    for step in steps:
        path = root/step["name"]
        kind = step["kind"]
        if kind in ("full", "autonomy", "recovery"):
            rows.extend(continuous(path, step, device))
        elif kind == "prepare":
            inputs = {(j, s, i):r["sha256"] for (_, j, s, i), r in stage_slots(path, step, device).items()}
        else:
            for (m, j, s, i), r in stage_slots(path, step, device).items():
                key = "sha256" if kind == "stage" else "source_sha256"
                require(r[key] == inputs[j, s, i], f"{j}-{s}-{i} 阶段输入已改变")
                if kind == "points":
                    probes[j, s, i] = dict(hit=r["vlm"]["hit"], source_sha256=r[key])
                elif kind == "masks":
                    require(0 <= r["vlm"]["iou"] <= 1, "掩码 IoU 超出范围")
                    probes[j, s, i]["iou"] = r["vlm"]["iou"]
                else:
                    score = score_row(kind, m, j, s, r["grasped"], r["failure"], 1, 1,
                                      int(r["grasped"] is True), index=i)
                    rows.append(dict(score, source_sha256=r[key], target=r["name"]))
    return dict(source=str(root), imported=not unified, physics_device=device, steps=steps,
                accepted_inputs=len(inputs), offline_summary=True, rows=rows, totals=list(summarize(rows)),
                phases=phases.catalog(), **dependencies.analyze(rows, probes))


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


def render(report):
    lines = ["# X650 评测汇总", "", f"记录来源 {report['source']}", "",
             f"PhysX 记录 {report['physics_device']}。本表按已存记录离线整理，未新增仿真。原裁判复核请用 verify。",
             "抓稳按已进入的目标计算。整单要求最终交付并通过终态检查。分母为零或不适用显示 —。", ""]
    if "paired_source" in report:
        lines += [f"跨目录配对来源 {report['paired_source']}", ""]
    if report["accepted_inputs"]:
        lines += [f"独立阶段共验收 {report['accepted_inputs']} 个输入。每种方法复用同一批输入。", ""]
    for s in report["steps"]:
        if s["kind"] in ("full", "stage", "autonomy", "recovery"):
            lines.append(f"- {s['name']} 工单 {' '.join(s['jobs'])}，种子 {', '.join(map(str, s['seeds']))}"
                         + (f"，工业布局 {s['layout']}" if "layout" in s else ""))
    lines += ["", "## 五阶段证据", "",
              "首个运动请求和进入近场操作只能反映交接进度，不能证明定位准确、避障合格或已完成对齐。"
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
                  "救回要求中断条件下单次策略失败、反馈策略实际重规划且最终完成。单次就能完成的任务单列。", "",
                  "| 模式 | 条件 | 配对数 | 单次成功 | 反馈成功 | 救回 | 单次成功而反馈失败 | 重规划次数 |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in report["recovery"]:
            if r["job"] == "all":
                saved = r["rescued"] if r["condition"] == "interrupted" else "—"
                lines.append(f"| {r['method']} | {r['condition']} | {r['pairs']} | {r['single']} | "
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
    return "\n".join(lines)+"\n"


def publish(report, output):
    document = render(report)
    if output:
        output.mkdir(parents=True, exist_ok=False)
        (output/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                     allow_nan=False)+"\n", encoding="utf8")
        (output/"report.md").write_text(document, encoding="utf8")
    print(document, end="")
