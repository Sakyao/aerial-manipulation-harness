"""Export the planned X650 matrix, rechecking verified audit entries.

PYTHONPATH=src python scripts/export_x650_benchmark.py --input MERGED --output NEW
For incomplete input add --partial. For relocated evidence use --map-root OLD NEW.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import beta

from ambench_harness.unified import missions
from ambench_harness.x650 import benchmark, high_lamp, side_plan
from ambench_harness.x650.flight import HZ

if __package__:
    from . import x650_benchmark as batch
else:
    import x650_benchmark as batch

SEEDS = benchmark.SEEDS
JOBS = batch.JOBS
GRID = tuple(product(JOBS, SEEDS))
NAMES = dict(K1="岛台搬罐", K2="开架取肉罐", K3="推门取肉罐", A1="分拣台搬果", A2="单果采摘",
             A3="连续采摘三果", I1="高位拆灯回收", I2="高位安装新灯", I3="连续拆旧换新")
TARGETS = {job: {"A3": 3, "I3": 2}.get(job, 1) for job in JOBS}
STAGES = dict(access="开门", grasp="抓取", transport="运输", release="释放", place="放稳",
              retreat="撤离", recycle="回收对位", insert="插入对位", lamp_release="灯具释放并放稳",
              lamp_retreat="灯具撤离")
STANDARD = ("grasp", "transport", "release", "place", "retreat")
RATES = dict(tsr="完整 TSR", gsr="条件 GSR", coverage="机会覆盖率", yield_rate="成功覆盖率")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _load(path, digests=None):
    def pairs(items):
        data = dict(items)
        _require(len(items) == len(data), f"{path}: duplicate JSON keys")
        return data

    payload = path.read_bytes()
    data = json.loads(payload, object_pairs_hook=pairs)
    json.dumps(data, allow_nan=False)
    if digests is not None:
        digests[str(path)] = sha256(payload).hexdigest()
    return data


def _mapped(path, roots):
    path = Path(path)
    _require(path.is_absolute(), f"Expected absolute evidence path: {path}")
    for original, local in roots:
        if path.is_relative_to(original):
            return (local/path.relative_to(original)).resolve()
    return path.resolve()


def _read_audit(path, roots, digests=None):
    """A partially written progress audit contains an ordered prefix of its matrix."""
    data = _load(path, digests)
    jobs, seeds = list(data["jobs"]), data["seeds"]
    batch._validate(jobs, seeds)
    _require(data["protocol"] == batch.PROTOCOL and set(seeds) <= set(SEEDS), f"{path}: incompatible protocol")
    keys = list(product(jobs, seeds))
    entries = [row for job in jobs for row in data["jobs"][job]]
    errors = []
    _require(data["planned"] == len(keys) and data["checked"] == len(entries) <= len(keys), "Wrong audit counts")
    for key, row in zip(keys, entries):
        _require((row["job"], row["seed"]) == key and type(row["seed"]) is int, "Duplicate or misplaced row")
        _require(row["status"] in ("verified", "missing", "verification_failure", "infrastructure_failure")
                 and row["verified"] is (row["status"] == "verified"), "Inconsistent audit status")
        if not row["verified"]:
            errors.append(f"{row['job']}-{row['seed']}: {row['error']}")
    _require(data["errors"] == errors and data["verified"] is (not errors and len(entries) == len(keys)),
             "Audit completion flag or errors disagree with rows")
    sources = {}
    for source in data["inputs"]:
        root = _mapped(source, roots)
        plan = batch._manifest(root)
        _require(batch.physics_device.planned(plan) == batch.physics_device.planned(data),
                 "Audit and manifest disagree on the physics device")
        _require(plan == _load(root/"manifest.json"), "Manifest changed while reading")
        for key in product(plan["jobs"], plan["seeds"]):
            _require(key not in sources, f"Duplicate source for {key}")
            sources[key] = root, plan
    _require(sources, "No benchmark source")
    for job, rows in data["jobs"].items():
        _require(all(r["job"] == job for r in rows), "Row under wrong job")
    return keys, entries, sources


def _recheck(row, source, roots):
    """A summary copied without its underlying trial cannot establish a result."""
    root, plan = source
    job, seed = row["job"], row["seed"]
    folder, log, exit_file = batch._files(root, f"{job}-{seed}")
    _require(folder.resolve() == folder and _mapped(row["directory"], roots) == folder and
             _mapped(row["log"], roots) == log.resolve(), "Wrong episode directory or log")
    if exit_file.exists():
        _require(_load(exit_file)["returncode"] == 0, "Worker did not exit normally")
    fresh = batch._inspect(root, plan, job, seed)
    _require(fresh["verified"], fresh.get("error", "Replay failed"))
    expected = dict(row, directory=str(folder), log=str(log))
    # Both directions exclude missing and injected keys as well as altered scores.
    batch.check_l1._match("audit", expected, fresh)
    batch.check_l1._match("audit", fresh, expected)
    return folder, fresh


def _pick_spans(folder, case):
    """Join each real pick interval to its first exposure. Reframing is not a new attempt."""
    if case["job"] in high_lamp.ORDERS:
        targets = high_lamp.targets(case)
    else:
        targets = side_plan.targets(case)
    _require(len(targets) == len(set(targets)) == TARGETS[case["job"]], "Inconsistent target list")
    with np.load(folder/"states.npz", allow_pickle=False) as data:
        cycles, phase = data["cycle"], data["phase"]
    captures = _load(folder/"observations.json")
    groups = defaultdict(list)
    for record in captures:
        tick = record["tick"]
        _require(type(tick) is int and 0 <= tick < len(cycles) and phase[tick] == "pick",
                 "Exposure outside a pick phase")
        i = int(cycles[tick])
        _require(0 <= i < len(targets) and record["target"] == targets[i], "Wrong exposure target")
        groups[i].append(tick)
    spans = []
    for i, target in enumerate(targets):
        ids = np.flatnonzero((cycles == i) & (phase == "pick"))
        if not len(ids):
            continue
        _require(i == len(spans) and np.all(np.diff(ids) == 1) and 1 <= len(groups[i]) <= 2
                 and groups[i] == sorted(set(groups[i])), "Missing, split or repeated pick exposure")
        spans.append(dict(target=target, start=int(ids[0]), stop=int(ids[-1])+1, views=len(groups[i])))
    return spans


def _episode(folder, row):
    """Count scored opportunities, not images, closes or non-null planned slots."""
    raw = _load(folder/"result.json")
    case = _load(folder/"case.json")
    job, seed, score = row["job"], row["seed"], row["score"]
    _require((job, seed) == (raw["job"], raw["seed"]) == (case["job"], case["seed"])
             and score["success"] is raw["success"] is row["success"]
             and score["outcome"] == raw["outcome"] == row["outcome"], "Episode identity or outcome mismatch")
    stages, failed, detail = [], "", raw.get("detail", "")
    cycle, failure_cycle = None, None

    def count(key, verdict):
        nonlocal failed, failure_cycle
        _require(verdict is None or type(verdict) is bool, f"Invalid verdict for {key}")
        if verdict is not None:
            stages.append((key, verdict))
            if not verdict and not failed:
                failed = key
                failure_cycle = cycle

    if batch.top_entry(job):
        # The settled wrist observation is the L1 entry, even when no motion follows.
        spans = [dict(target=case["target"], start=0, views=raw["observation_count"])]
        cycle = 0
        for key in STANDARD:
            count(key, score["stages"][key])
        motion = folder/"states.csv"
        observations = folder/"wrist.npz"
    else:
        spans = _pick_spans(folder, case)
        motion, observations = folder/"states.npz", folder/"observations.json"
        if job in batch.LAMPS:
            steps = [("old", "recycle")] if job in ("I1", "I3") else []
            if job in ("I2", "I3"):
                steps.append(("new", "insert"))
            for i, (label, action) in enumerate(steps):
                cycle = i
                verdict = score["stages"][label+"_grasp"]
                if i >= len(spans):
                    _require(verdict is not True, "Lamp grasp reported without a pickup")
                    continue
                if verdict is None:
                    # The final I3 judge checks the FIRST lamp through the end of the
                    # whole trajectory. A later disturbance can invalidate its retreat
                    # after the original gate admitted the second pickup.
                    old_changed = score["outcome"] == "old_disturbed_after_release"
                    if score["outcome"] == "no_grasp":
                        # A simultaneous refusal takes precedence in the raw outcome.
                        # Retain it without turning the absent final verdict into a zero.
                        last = _load(observations)[-1]
                        old_changed = (last["target"] == spans[i]["target"] and bool(last.get("refusal"))
                                       and last["refusal"] == score.get("detail"))
                    _require(job == "I3" and i == 1 and old_changed
                             and all(score["stages"][k] is True for k in ("old_grasp", "recycle", "old_release"))
                             and score["stages"]["old_retreat"] is False and failure_cycle == 0
                             and all(score["stages"][k] is None for k in ("insert", "new_release", "new_retreat"))
                             and _load(folder/"boundary_1.json")["stages"]["old_retreat"] is True,
                             "Entered lamp pickup has no adjudicated verdict")
                    spans[i]["unscored"] = "old_disturbed_after_release"
                    continue
                count("grasp", verdict)
                count(action, score["stages"][action])
                for key in ("release", "retreat"):
                    count("lamp_"+key, score["stages"][label+"_"+key])
        else:
            cycles = score["cycles"]
            if job == "K3":
                opened = score["access"]["opening_m"] >= missions.MIN_OPEN
                count("access", bool(opened))
                _require(opened == bool(spans), "Door prerequisite inconsistent with pick entry")
            if score["outcome"] == "invalid_reference_already_detached":
                _require(len(spans) == len(cycles)+1, "Missing invalid fruit start")
                spans[-1]["invalid_start"] = True
                failed = "invalid_start"
                failure_cycle = len(spans)-1
            else:
                _require(len(spans) == len(cycles), "Pick count inconsistent with adjudicated cycles")
            for cycle, (span, trial) in enumerate(zip(spans, cycles)):
                _require(trial["target"] == span["target"] and trial["start_tick"] == span["start"],
                         "Scored target or pick boundary mismatch")
                for key in STANDARD:
                    count(key, trial["stages"][key])
                if not trial["success"]:
                    detail = trial.get("detail", detail)
    grasps = [passed for key, passed in stages if key == "grasp"]
    _require(len(grasps) == sum(scored_pick(s) for s in spans), "Unscored pickup")
    if score["success"]:
        _require(sum(grasps) == TARGETS[job] and not failed, "Successful task with missing stages")
    elif score["outcome"] in ("protected_fruit_moved", "prior_fruit_outside_bin") and not failed:
        failed = "orchard"
        failure_cycle = len(spans)-1
    warnings = []
    if any(s.get("unscored") for s in spans):
        warnings.append("旧灯事后扰动，新灯已观察但没有独立抓取判分")
    if score.get("audit_passed") is False and score["success"]:
        warnings.append("I1 独立持物诊断未通过")
    if row.get("nmpc", {}).get("failures", 0):
        warnings.append("求解器存在非零状态")
    return dict(job=job, seed=seed, status="verified", success=score["success"], outcome=score["outcome"],
                targets=TARGETS[job], entered=len(grasps), grasped=sum(grasps), spans=spans,
                exposed=len(spans), unscored=sum(not scored_pick(s) for s in spans),
                stages=stages, reframes=sum(s["views"]-1 for s in spans), seconds=raw.get("ticks", 0)/HZ,
                failed_stage=failed or ("" if score["success"] else "other"), detail=detail,
                failed_cycle=failure_cycle+1 if failure_cycle is not None else "",
                failed_target=spans[failure_cycle]["target"] if failure_cycle is not None else "",
                warnings=warnings, directory=str(folder), result=str(folder/"result.json"),
                trajectory=str(motion) if motion.is_file() else "", observations=str(observations),
                video=str(folder/"overview.mp4") if row["video"] == "verified" else "",
                video_requested=row["video_requested"], video_status=row["video"])


def scored_pick(span):
    return not (span.get("invalid_start") or span.get("unscored"))


def collect(inputs, roots=(), partial=False, digests=None):
    registry, records, seen = set(), {}, set()
    devices = set()
    for source in inputs:
        audit = Path(source).resolve()
        if audit.is_dir():
            audit /= "audit.json"
        keys, entries, sources = _read_audit(audit, roots, digests)
        _require(not registry.intersection(keys), "Duplicate job/seed across audit files")
        registry.update(keys)
        devices.update(batch.physics_device.planned(p) for _, p in sources.values())
        _require(len(devices) == 1, "Cannot pool CPU and GPU physics results")
        for key, row in zip(keys, entries):
            data = dict(job=key[0], seed=key[1], status=row["status"], detail=row.get("error", ""),
                        directory=row.get("directory", ""))
            if row["verified"]:
                _require(key in sources, "Verified row has no source plan")
                try:
                    folder, fresh = _recheck(row, sources[key], roots)
                    data = _episode(folder, fresh)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    if not partial:
                        raise ValueError(f"{key}: {exc}") from exc
                    data.update(status="verification_failure", detail=str(exc))
                else:
                    _require(folder not in seen, "Reused episode directory")
                    seen.add(folder)
            records[key] = dict(data, audit=str(audit))
    rows = [records.get((j, s), dict(job=j, seed=s, status="pending", detail="无已核验记录")) for j, s in GRID]
    if not partial:
        _require(all(r["status"] == "verified" for r in rows), "Incomplete benchmark matrix. Use --partial for a draft")
    if devices:
        for row in rows:
            row.update(batch.physics_device.options(next(iter(devices))))
    return rows


def _ratio(a, b):
    return a/b if b else None


def _interval(x, n):
    if not n:
        return [None, None]
    return [0. if x == 0 else float(beta.ppf(.025, x, n-x+1)),
            1. if x == n else float(beta.ppf(.975, x+1, n-x))]


def summarize(records, *, partial):
    _require(Counter((r["job"], r["seed"]) for r in records) == Counter(GRID), "Unexpected evaluation matrix")
    valid = [r for r in records if r["status"] == "verified"]
    complete = len(valid) == len(GRID)
    _require(partial or complete, "Cannot publish incomplete results")
    tasks, stages = [], []
    for job in JOBS:
        rows = [r for r in valid if r["job"] == job]
        n, success = len(rows), sum(r["success"] for r in rows)
        planned = n*TARGETS[job]
        entered, grasped = [sum(r[key] for r in rows) for key in ("entered", "grasped")]
        elapsed = [r["seconds"] for r in rows if r["success"]]
        tasks.append(dict(job=job, name=NAMES[job], level=job[1], episodes=n, successes=success,
                          targets=planned, entered=entered, grasped=grasped, tsr=_ratio(success, n),
                          gsr=_ratio(grasped, entered), coverage=_ratio(entered, planned),
                          yield_rate=_ratio(grasped, planned), interval=_interval(success, n),
                          median_success_s=median(elapsed) if elapsed else None,
                          reframes=sum(r["reframes"] for r in rows), videos=sum(bool(r["video"]) for r in rows)))
        verdicts = defaultdict(list)
        for row in rows:
            for key, value in row["stages"]:
                verdicts[key].append(value)
        applicable = set(STANDARD) if job not in batch.LAMPS else {"grasp", "insert", "lamp_release", "lamp_retreat"}
        if job == "I1" and job in batch.LAMPS:
            action = "recycle"
            applicable = (applicable - {"insert"}) | {action}
        if job == "K3":
            applicable.add("access")
        if job == "I3":
            applicable.add("recycle")
        for key in STAGES:
            if key in applicable:
                values = verdicts[key]
                stages.append(dict(job=job, stage=key, success=sum(values), adjudicated=len(values),
                                   rate=_ratio(sum(values), len(values))))
    macro = {k: mean(t[k] for t in tasks) if not partial and all(t[k] is not None for t in tasks) else None
             for k in RATES}
    levels = []
    for level in "123":
        selected = [t for t in tasks if t["level"] == level]
        gap = None
        if any(t["episodes"] < len(SEEDS) for t in selected):
            reason = "同级三项尚未收齐"
        else:
            values = [t["tsr"] for t in selected]
            gap = max(values)-min(values)
            reason = "三项均满分，存在天花板效应" if min(values) == 1. else "仅能描述样本差异"
        levels.append(dict(level=level, jobs=[t["job"] for t in selected], gap=gap,
                           conclusion=reason+"，未证明难度相当"))
    totals = {k: sum(t[k] for t in tasks) for k in ("episodes", "successes", "targets", "entered", "grasped")}
    devices = {batch.physics_device.planned(r) for r in records}
    _require(len(devices) == 1, "Cannot pool CPU and GPU physics results")
    return dict(physics_device=devices.pop(), mode="进度稿" if partial else "完整批次", protocol=batch.PROTOCOL, seeds=list(SEEDS),
                expected_runs=len(GRID), expected_targets=sum(TARGETS.values())*len(SEEDS),
                statuses=dict(Counter(r["status"] for r in records)), tasks=tasks, totals=totals, macro=macro,
                stages=stages, levels=levels, records=records)


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _stage(key):
    return {**STAGES, "invalid_start": "前序操作破坏起点", "orchard": "果园保护与留存",
            "other": "任务终态", "": ""}.get(key, key)


def _cell(value):
    text = " ".join(str(value).splitlines())
    return "'"+text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _tsv(path, mode, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["报告状态", *header])
        for row in rows:
            writer.writerow([mode, *map(_cell, row)])


def _document(report):
    totals, mode = report["totals"], report["mode"]
    view_policy = ("每个目标只观测一次，失败后不重抓。" if report.get("protocol", {}).get("viewpoint_mode") == "single"
                   else "允许闭爪前调整观察位，无失败重抓。")
    partial = mode == "进度稿"
    lines = [f"# X650 空中操作九任务评测（{mode}）", "",
             f"PhysX 计算设备为 `{batch.physics_device.planned(report)}`。", ""]
    if partial:
        lines.extend(["**批次尚未定稿。表中只统计已复核回合，未运行、仿真异常和证据异常均不计为任务失败。**", ""])
    lines += [
        f"计划每项 10 个种子，编号为 {list(SEEDS)}。已复核 {totals['episodes']} 个回合，计划 90 个。",
        f"已复核回合共需抓取 {totals['targets']} 个目标，实际进入 {totals['entered']} 个，"
        f"通过抓取判据 {totals['grasped']} 个。完整计划包含 120 个目标。",
        "",
        "本批次使用 Isaac Lab 连续仿真和 X650 倾转平台，控制器为原生 ARC NMPC。"
        "腕部深度和指定目标的实例掩码用于几何抓取，其他动作按任务脚本执行。"
        f"{view_policy}本报告复算存档，未启动新的物理实验。",
        "",
        "## 任务结果", "",
        "| 任务 | 回合 | 全程成功 | 应抓 | 进入 | 抓稳 | 完整 TSR | 条件 GSR | 机会覆盖率 | 成功覆盖率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task in report["tasks"]:
        values = [task[k] for k in ("episodes", "successes", "targets", "entered", "grasped")]
        lines.append("| " + " | ".join([task["job"]+" "+task["name"], *map(str, values),
                                        *[_pct(task[k]) for k in RATES]])+" |")
    if not partial:
        lines.append("| 九任务等权宏平均 | | | | | | "+" | ".join(_pct(report["macro"][k]) for k in RATES)+" |")
    lines += [
        "",
        "完整 TSR 按整回合统计。条件 GSR 的分母是实际进入且具有有效目标的抓取机会，"
        "已进入后拒绝候选或未提取均为失败。机会覆盖率以应抓目标数为分母，分子为实际进入数。"
        "成功覆盖率以同一分母统计抓稳数。分母为零时显示“—”。",
        "",
        "A3 一回合最多三次抓取，I3 的旧灯与新灯各一次。提前终止导致后续目标未进入，"
        "会降低覆盖率。补拍不增加机会。连续目标共享同一回合状态，不能视作独立随机种子。",
        "",
        "## 阶段与失败定位", "",
        "各阶段的分母是裁判给出明确通过或未通过的次数。未到达或没有判分的阶段不补零。"
        "完整分母见 [阶段明细](stages.tsv)。表中各列展示条件通过率。",
        "",
        "| 任务 | "+" | ".join(STAGES.values())+" |",
        "| --- |"+" ---: |"*len(STAGES),
    ]
    by_stage = {(r["job"], r["stage"]): r["rate"] for r in report["stages"]}
    for job in JOBS:
        lines.append(f"| {job} | "+" | ".join(_pct(by_stage.get((job, key))) for key in STAGES)+" |")
    lines += [""]
    failures = Counter((r["job"], r["failed_stage"], r["outcome"]) for r in report["records"]
                       if r["status"] == "verified" and not r["success"])
    for (job, phase, outcome), n in failures.items():
        lines.append(f"- {job} 在{_stage(phase)}有 {n} 个失败回合，裁判结果为 `{outcome}`。")
    if not failures:
        lines.append("已复核回合中未记录任务失败。" if totals["episodes"] else "当前还没有可统计的已复核回合。")
    counts = Counter(w for row in report["records"] for w in row.get("warnings", []))
    lines += [f"- 另有 {n} 条诊断需检查，{w}。主裁判得分保持不变。" for w, n in counts.items()]
    if partial:
        lines += ["", "复核状态按任务和种子计数，"+"，".join(f"{k} {v}" for k, v in report["statuses"].items())+"。"]
    lines += ["", "## 同级难度", ""]
    for level in report["levels"]:
        gap = "" if level["gap"] is None else f"三项 TSR 极差为 {100*level['gap']:.2f} 个百分点，"
        lines.append(f"- L{level['level']} 的 {', '.join(level['jobs'])}，{gap}{level['conclusion']}。")
    lines += [
        "",
        "目前只能评价这套策略在指定扰动下的表现。单项仅 10 个种子，即便全部成功，"
        "按独立伯努利回合计算的双侧 95% 精确区间下界也只有 69.15%。灯具任务只改变观察位，"
        "没有随机化灯具或工位几何。要检验等难度，需要事先约定可接受差距，"
        "扩大独立场景采样，并考察多种策略。时长差异不直接代表难度。",
        "",
        "详见 [任务分列数据](tasks.tsv)、[汇总](aggregate.tsv)、[失败和未复核记录](failures.tsv)、[证据路径](evidence.tsv)、"
        "[同级比较](difficulty.tsv) 及 [机器可读报告](summary.json)。",
    ]
    return "\n".join(lines)+"\n"


def write(report, output):
    output = Path(output)
    mode = report["mode"]
    rows = report["records"]
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    md = _document(report)
    output.mkdir(parents=True, exist_ok=False)
    (output/"summary.json").write_text(payload, encoding="utf-8")
    (output/"report.md").write_text(md, encoding="utf-8")
    total = report["totals"]
    _tsv(output/"aggregate.tsv", mode, ["已核验回合", "完整成功", "应抓目标", "进入", "抓稳",
         *["宏平均"+key for key in RATES.values()]],
         [[*[total[k] for k in ("episodes", "successes", "targets", "entered", "grasped")],
           *[_pct(report["macro"][k]) for k in RATES]]])
    _tsv(output/"tasks.tsv", mode, ["任务", "名称", "已复核回合", "完整成功", "应抓目标", "实际进入", "抓取成功",
         *RATES.values(), "TSR下界95%", "TSR上界95%", "成功回合时长中位秒", "补拍次数", "已核验视频数"],
         ([r["job"], r["name"], r["episodes"], r["successes"], r["targets"], r["entered"], r["grasped"],
           *[_pct(r[k]) for k in RATES], *map(_pct, r["interval"]),
           round(r["median_success_s"], 3) if r["median_success_s"] is not None else "", r["reframes"], r["videos"]]
          for r in report["tasks"]))
    _tsv(output/"stages.tsv", mode, ["任务", "阶段", "判分次数", "通过次数", "条件通过率"],
         ([r["job"], _stage(r["stage"]), r["adjudicated"], r["success"], _pct(r["rate"])]
          for r in report["stages"]))
    _tsv(output/"difficulty.tsv", mode, ["级别", "任务", "TSR极差百分点", "结论"],
         (["L"+r["level"], " ".join(r["jobs"]), "" if r["gap"] is None else round(100*r["gap"], 3),
           r["conclusion"]] for r in report["levels"]))
    _tsv(output/"failures.tsv", mode, ["任务", "种子", "核验状态", "目标序号", "目标", "首个未过阶段", "原始结果", "说明", "证据目录"],
         ([r["job"], r["seed"], r["status"], r.get("failed_cycle", ""), r.get("failed_target", ""),
           _stage(r.get("failed_stage", "")), r.get("outcome", ""),
           r.get("detail", ""), r.get("directory", "")] for r in rows if not r.get("success")))
    fields = ("job", "seed", "status", "success", "targets", "exposed", "unscored", "entered", "grasped", "reframes", "seconds",
              "audit", "directory", "result", "trajectory", "observations", "video_requested", "video_status", "video")
    _tsv(output/"evidence.tsv", mode, ["任务", "种子", "核验状态", "全程成功", "目标", "已观察", "已观察未判分", "进入", "抓稳", "补拍",
         "时长秒", "审计文件", "证据目录", "结果", "轨迹", "观测", "要求录像", "录像状态", "已核验录像", "诊断"],
         ([*[r.get(k, "") for k in fields], " | ".join(r.get("warnings", []))] for r in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", required=True, action="extend")
    parser.add_argument("--map-root", type=Path, nargs=2, action="append", default=[], metavar=("OLD", "LOCAL"))
    parser.add_argument("--partial", action="store_true", help="Mark all outputs as a draft, allow missing trials")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    try:
        roots = [(old, new.resolve()) for old, new in args.map_root]
        _require(len(set(k for k, _ in roots)) == len(roots) and all(k.is_absolute() for k, _ in roots),
                 "Expected unique absolute source roots")
        roots.sort(key=lambda pair: -len(pair[0].parts))
        digests = {}
        rows = collect(args.input, roots, args.partial, digests)
        summary = summarize(rows, partial=args.partial)
        summary["audits"] = digests
        write(summary, args.output)
        print(summary["mode"], summary["totals"], args.output/"report.md")
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
