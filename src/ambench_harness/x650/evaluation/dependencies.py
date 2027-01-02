"""Judge-side accounting. Never pass these records to a policy or trigger another action."""
from collections import Counter, defaultdict
from statistics import mean, median
from math import isfinite

from .phases import PHASES
from .plan import require

# A proxy is an observable transition in a live episode, never a stand-alone stage pass.
METRICS = {
    "hit": ("perception", "近景指点命中"),
    "estimated": ("perception", "可见表面有三维估计"),
    "iou50": ("perception", "近景分割 IoU ≥ 0.5"),
    "motion": ("perception", "定位后发出运动指令（交接指标）"),
    "view_change": ("search", "实际执行换视动作（行为记录）"),
    "contact": ("navigation", "进入至少一次近场操作（交接指标）"),
    "hold": ("operation", "至少一个目标抓稳"),
    "grasp": ("operation", "逐目标抓稳"),
    "transport": ("operation", "持物运输"),
    "place": ("operation", "放置稳定"),
    "release": ("operation", "释放"),
    "retreat": ("navigation", "释放后撤离"),
    "access": ("operation", "前置开门"),
    "recycle": ("operation", "回收对位"),
    "insert": ("operation", "插入对位"),
    "lamp_release": ("operation", "灯具释放并放稳"),
    "lamp_retreat": ("navigation", "灯具撤离"),
    "replan": ("recovery", "发生重规划（动作记录）"),
    "order": ("judge", "整单完成"),
    "view_coverage": ("search", "换视角后覆盖合格近景"),
    "usable_handoff": ("navigation", "抵近稳定且可交接"),
}


def ratio(n, d):
    return n/d if d else None


def _groups(rows, fields):
    by_key = defaultdict(list)
    for row in rows:
        for job in (row["job"], "all"):
            by_key[tuple(row[k] for k in fields)+(job,)].append(row)
    for key, records in sorted(by_key.items()):
        yield dict(zip((*fields, "job"), key)), records


def transitions(pairs):
    """Keep all four outcomes, downstream non-entry and absent upstream evidence distinct."""
    for keys, records in _groups(pairs, ("suite", "method", "before", "after")):
        counts = Counter()
        for row in records:
            a, b = row["upstream"], row["downstream"]
            require(all(v is None or type(v) is bool for v in (a, b)), "阶段结果须为布尔值或未进入")
            if a is None:
                counts["no_input"] += 1
            elif b is None:
                counts["missing_after_pass" if a else "missing_after_fail"] += 1
            else:
                counts[("pass" if a else "fail")+("_pass" if b else "_fail")] += 1
        n = {k:counts[k] for k in ("pass_pass", "pass_fail", "fail_pass", "fail_fail",
                                    "missing_after_pass", "missing_after_fail", "no_input")}
        yield dict(**keys, total=len(records), **n,
                   rate_after_pass=ratio(n["pass_pass"], n["pass_pass"]+n["pass_fail"]),
                   rate_after_fail=ratio(n["fail_pass"], n["fail_pass"]+n["fail_fail"]))


def reached_approach(events):
    """The disturbance can only happen when the first commanded approach actually runs."""
    return any(e["action"]["skill"] == "approach" and "veto" not in e
               and events[i+1]["tick"] > e["tick"] for i, e in enumerate(events[:-1]))


def recovery_pairs(rows):
    """Pair within a seed, work order, input mode and intervention. Never credit natural recovery."""
    arms = defaultdict(dict)
    for row in rows:
        if row["suite"] != "recovery":
            continue
        mode, response, condition = row["method"].split("-")
        pair = arms[mode, row["job"], row["seed"], condition]
        require(response not in pair, "恢复条件重复")
        pair[response] = row
    for (mode, job, seed, condition), pair in arms.items():
        require(set(pair) == {"single", "feedback"}, "缺少配对的单次或反馈实验")
        single, feedback = pair["single"], pair["feedback"]
        changed = feedback["replans"] > 0
        # Compatibility with pre-event exports: an absent flag is "unknown".
        reached = all(row.get("approach_executed") is True for row in (single, feedback))
        known = all("approach_executed" in row for row in (single, feedback))
        eligible = reached and condition == "interrupted" and not single["success"]
        yield dict(method=mode, job=job, seed=seed, condition=condition,
                   both_reached=reached if known else None, eligible=eligible if known else None,
                   single=single["success"], feedback=feedback["success"], replans=feedback["replans"],
                   rescued=condition == "interrupted" and changed and (reached or not known)
                           and not single["success"] and feedback["success"],
                   lost=single["success"] and not feedback["success"],
                   nominal_replan=condition == "nominal" and changed)


def summarize_recovery(rows):
    for keys, pairs in _groups(rows, ("method", "condition")):
        totals = {key:sum(r[key] for r in pairs)
                  for key in ("single", "feedback", "replans", "rescued", "lost", "nominal_replan")}
        known = all(p["both_reached"] is not None for p in pairs)
        eligible = sum(bool(p["eligible"]) for p in pairs) if known else None
        yield dict(**keys, pairs=len(pairs), **totals,
                   both_reached=sum(p["both_reached"] for p in pairs) if known else None,
                   eligible=eligible, rescue_rate=ratio(totals["rescued"], eligible)
                   if keys["condition"] == "interrupted" and known else None)


def live_metrics(record, events):
    """The first command and near-view entry are observable. Neither is localization accuracy."""
    require(events and isinstance(events[0]["action"]["skill"], str), "缺少首个决策")
    shifted = events[0]["action"]["skill"] == "change_view"
    first = events[int(shifted)] if len(events) > int(shifted) else None
    motion = first is not None and first["action"]["skill"] != "stop" and "veto" not in first
    contact = record["entered"] > 0
    return dict(view_change=shifted if "initial_view" in events[0].get("selection", {}) else None,
                motion=motion, contact=contact if motion else None,
                hold=record["held"] > 0 if contact else None, order=record["success"])


def physical_metrics(row, entered):
    """Read the existing judge, including only actual contact cycles."""
    if "physical" in row:
        stages = row["physical"]["stages"]
        starts = [s for s in ("old", "new") if s+"_grasp" in stages][:entered]
        for label in starts:
            for name in ("_grasp", "_release", "_retreat"):
                result = stages.get(label+name)
                if result is not None:
                    yield "grasp" if name == "_grasp" else "lamp"+name, result
            action = "recycle" if label == "old" else "insert"
            if stages.get(action) is not None:
                yield action, stages[action]
    else:
        cycles = row["cycles"] if "cycles" in row else [row] if entered else []
        for cycle in cycles:
            for name, value in cycle["stages"].items():
                if value is not None:
                    yield name, value


def surface_summary(measures, rows):
    held = {(r["job"], r["seed"], r["index"], r["method"]): r["success"]
            for r in rows if r["suite"] == "stage" and "surface_error_mm" in r}
    samples = [m for m in measures if m["metric"] == "estimated"]
    for group, values in _groups(samples, ("method",)):
        errors, parts = [], {True:[], False:[]}
        for item in values:
            if not item["passed"]:
                continue
            error = item["value"]
            errors.append(error)
            key = tuple(item[k] for k in ("job", "seed", "index", "method"))
            if key in held:
                parts[held[key]].append(error)
        yield dict(**group, planned=len(values), available=len(errors),
                   mean_mm=mean(errors) if errors else None, median_mm=median(errors) if errors else None,
                   held=len(parts[True]), failed=len(parts[False]),
                   held_mean_mm=mean(parts[True]) if parts[True] else None,
                   failed_mean_mm=mean(parts[False]) if parts[False] else None)


def analyze(rows, probes, inspections=()):
    """Join by observed input identity. Missing upstream data is never converted into failure."""
    measures, pairs = [], []

    def add(base, name, passed, value=None):
        require(name in METRICS and type(passed) is bool, "阶段指标缺少可核验的判分")
        measures.append(dict(**base, phase=METRICS[name][0], metric=name, passed=passed, value=value))

    def edge(base, before, after, a, b):
        pairs.append(dict(**base, before=before, after=after, upstream=a, downstream=b))

    for record in inspections:
        base = {key:record[key] for key in ("suite","method","job","seed","index")}
        metric = "view_coverage" if record["phase"] == "search" else "usable_handoff"
        add(base, metric, record["success"])
    for (j, s, i), item in probes.items():
        base = dict(suite="stage", job=j, seed=s, index=i, method="vlm")
        add(base, "hit", item["hit"])
        for method, result in item.get("localization", {}).items():
            error = result["error_mm"]
            require(method in ("pointed", "surface", "segmented") and (error is None or
                    type(error) in (float,int) and isfinite(error) and error >= 0), "无效三维误差")
            add(dict(base, method=method), "estimated", error is not None, error)
        if "iou" in item:
            add(dict(base, method="segmented"), "iou50", item["iou"] >= .5, item["iou"])
    for row in rows:
        base = {k:row[k] for k in ("suite", "job", "seed", "index", "method")}
        if row["suite"] == "stage":
            add(base, "grasp", row["success"])
            if row["method"] in ("pointed", "surface", "segmented"):
                item = probes[row["job"], row["seed"], row["index"]]
                require(item["source_sha256"] == row["source_sha256"], "感知与抓取不属于同一份观测")
                edge(base, "hit", "grasp", item["hit"], row["success"])
                if "surface_error_mm" in row:
                    require(item["localization"][row["method"]]["error_mm"] == row["surface_error_mm"],
                            "不同的三维估计")
                    edge(base, "estimated", "grasp", row["surface_error_mm"] is not None, row["success"])
                if row["method"] == "segmented":
                    edge(base, "iou50", "grasp", item["iou"] >= .5, row["success"])
            continue
        for name, passed in row["stages"]:
            add(base, name, passed)
        if row.get("handoff"):
            data = row["handoff"]
            for name in ("view_change", "motion", "contact", "hold"):
                if data.get(name) is not None:
                    add(base, name, data[name])
            for a, b in (("motion", "contact"), ("contact", "hold"), ("hold", "order")):
                edge(base, a, b, data[a], data[b])
        else:
            edge(base, "hold", "order", row["held"] > 0 if row["entered"] else None, row["success"])
        if row["suite"] == "recovery":
            edge(base, "replan", "order", row["replans"] > 0, row["success"])
    # Full and isolated methods can be compared only under their common supplied
    # scene protocol. Do not pair a seeded autonomous scene with a fixed fixture.
    links = {"geometry": "stable", "mask": "midpoint"}
    isolated = {(r["method"], r["job"], r["seed"], r["index"]): r for r in rows if r["suite"] == "stage"}
    for row in rows:
        if row["suite"] != "full":
            continue
        method = links[row["method"]]
        grasps = [v for k, v in row["stages"] if k == "grasp"]
        require(len(grasps) == len(row["targets"]), "连续流程的目标和抓取判分不对应")
        for i in range(1, row["required"]+1):
            ref = isolated.get((method, row["job"], row["seed"], i))
            if ref is None:
                continue
            if i <= len(grasps):
                require(ref["target"] == row["targets"][i-1], "连续与独立目标次序不符")
            base = dict(suite="paired", method=method+"/"+row["method"], job=row["job"],
                        seed=row["seed"], index=i)
            edge(base, "isolated_grasp", "continuous_grasp", ref["success"],
                 grasps[i-1] if i <= len(grasps) else None)
    totals = []
    for keys, records in _groups(measures, ("suite", "method", "phase", "metric")):
        n = len(records)
        passed = sum(r["passed"] for r in records)
        totals.append(dict(**keys, passed=passed, eligible=n, rate=passed/n,
                           mean_iou=mean(r["value"] for r in records) if keys["metric"] == "iou50" else None))
    recovery = list(recovery_pairs(rows))
    return dict(measurements=measures, metrics=totals, links=pairs, dependencies=list(transitions(pairs)),
                localization=list(surface_summary(measures, rows)),
                recovery_pairs=recovery, recovery=list(summarize_recovery(recovery)),
                absent_phases=[name for name in PHASES if not any(t["phase"] == name for t in totals)])
