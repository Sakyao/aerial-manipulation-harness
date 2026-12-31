"""Recompute the fixed X650 H2 study and export seed-paired paper tables."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from scipy.stats import binomtest

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import cross_evidence as audit, cross_study as study

JOBS = ("K1", "A1", "I1")
SEEDS = tuple(range(401, 411))
CELLS = tuple(f"{u}-{c}" for u, c in product(study.UPSTREAM, study.CARRY))
EVENTS = dict(carry_end="运输末步", arrived="判定到达", stable="放稳确认",
              retreat_stable="撤离后确认", final="最终位置")
UP = {"feedback": "视觉", "center": "中心专家"}
PATH = {"standard": "标准", "bend": "变轨"}
LABELS = {f"{u}-{c}":UP[u]+" · "+PATH[c] for u,c in product(UP, PATH)}
REASONS = {"incomplete":"未收齐", "upstream_failed":"未共同抓稳至交接", "reset_mismatch":"复位记录不一致",
           "prefix_or_motion_mismatch":"前缀或变轨验证未通过"}
FAILURES = {"no_grasp":"未得到抓姿", "extraction_not_held":"提取后未抓稳", "dropped_in_transit":"运输中失物",
            "transport_missed_zone":"未到达接收区", "not_released":"未释放", "placement_not_stable":"放稳失败",
            "disturbed_on_retreat":"撤离扰动物体", "outside_tray":"落在托盘外"}
FLAGS = {"nmpc_failures":"求解器失败", "jaw_stop_conflict":"夹爪开度触及失物阈值但轨迹仍共同运动",
         "extraction_100mm":"未独立确认提取 100 mm", "audit_passed":"整段运动复查未通过",
         "hold_consistent":"未独立确认持物", "release_consistent":"未独立确认释放"}
# Sign convention for the upstream, route and difference-in-differences comparisons.
CONTRASTS = {"standard": ("feedback-standard", "center-standard"),
             "bend": ("feedback-bend", "center-bend"),
             "feedback": ("feedback-bend", "feedback-standard"),
             "center": ("center-bend", "center-standard")}


def _rate(x, n):
    if not n:
        return dict(n=0, count=0, rate=None, ci95_low=None, ci95_high=None)
    ci = binomtest(x, n).proportion_ci(method="exact")
    return dict(n=n, count=x, rate=x/n, ci95_low=float(ci.low), ci95_high=float(ci.high))


def _numbers(values):
    observed = [v for v in values if v is not None]
    if not observed:
        return dict(n=0, mean=None, median=None, minimum=None, maximum=None)
    return dict(n=len(observed), mean=mean(observed), median=median(observed),
                minimum=min(observed), maximum=max(observed))


def _check_grid(evidence, partial):
    groups = evidence["groups"]
    if (evidence["protocol"] != study.PROTOCOL
            or Counter((g["job"],g["seed"]) for g in groups) != Counter(product(JOBS, SEEDS))):
        raise ValueError("Expected each H2 task and seed exactly once")
    missing = []
    for g in groups:
        cells = g["cells"]
        if not cells.keys() <= set(CELLS) or g["complete"] != (set(cells) == set(CELLS)):
            raise ValueError("Inconsistent H2 cell inventory")
        for k in CELLS:
            path = f"{k}/{g['job']}-{g['seed']}"
            if k not in cells:
                missing.append(path)
                continue
            row = cells[k]
            if (row["file"] != path or k != row["upstream"]+"-"+row["carry"]
                    or any(type(row[f]) is not bool for f in ("grasp","eligible","success"))):
                raise ValueError("Wrong condition, episode identity or verdict")
        matched = (g["complete"] and g["same_reset"] and all(r["eligible"] for r in cells.values())
                   and all(g["pairs"][u]["matched"] for u in UP))
        if g["matched"] != matched or (not matched and g["excluded"] not in REASONS):
            raise ValueError("Inconsistent H2 pairing status")
    if (Counter(missing) != Counter(evidence["missing"]) or evidence["complete"] != (not missing)
            or (not partial and missing)):
        raise ValueError("A formal H2 report requires all 120 verified physical episodes")
    return 120-len(missing)


def _episode(g, key):
    row = g["cells"].get(key)
    data = dict(job=g["job"], seed=g["seed"], cell=key, status="missing" if row is None else "verified",
                quartet_matched=g["matched"], exclusion=g.get("excluded"),
                directory=f"{key}/{g['job']}-{g['seed']}")
    if row is None:
        return data
    data.update({k:row.get(k) for k in ("upstream", "carry", "grasp", "eligible", "success", "outcome",
                "refusal", "exposures", "hold_evidence", "open_gap_ticks", "dropped", "receipt_sha256")})
    data.update(conflicts="、".join(row["conflicts"]), conflict_count=len(row["conflicts"]),
                max_drift_mm=row.get("relative_drift", {}).get("max_mm"))
    data.update({"stage_"+k:v for k,v in row["stages"].items()})
    data.update({k+"_tick":v for k,v in row.get("event_ticks", {}).items()})
    for event in EVENTS:
        point = row.get("placement", {}).get(event)
        if point:
            data.update({event+"_tick":point["tick"], event+"_radius_mm":point["radius_mm"],
                         event+"_dx_mm":point["error_xy_mm"][0], event+"_dy_mm":point["error_xy_mm"][1],
                         event+"_above_support_mm":point["height_over_support_mm"]})
    return data


def _pair(g):
    """Retain failed starts and missing cells. Only matched quartets contribute contrasts."""
    cells = g["cells"]
    row = dict(job=g["job"], seed=g["seed"], n_verified=len(cells), complete=g["complete"],
               shared_start=all(r["eligible"] for r in cells.values()) if g["complete"] else None,
               same_reset=g.get("same_reset"), matched=g["matched"], excluded=g.get("excluded"))
    for k in CELLS:
        record = cells.get(k, {})
        for field in ("grasp", "eligible", "success", "outcome"):
            row[k+"_"+field] = record.get(field)
    for u in UP:
        pair = g["pairs"].get(u, {})
        row[u+"_pair_matched"] = pair.get("matched")
        row[u+"_reason"] = pair.get("reason")
        row[u+"_prefix"] = pair.get("prefix", {}).get("status")
        row[u+"_same_warm_state"] = pair.get("same_logged_warm_state")
        row[u+"_same_inputs"] = pair.get("camera", {}).get("policy_inputs_exact")
        row[u+"_plant_response"] = pair.get("plant_traces_differ")
    if not g["matched"]:
        return row
    for u in UP:
        motion = g["pairs"][u]["motion"]
        for label in ("reference", "tcp", "object"):
            for k, v in motion[label].items():
                row[f"{u}_{label}_{k}"] = v
    for name,(a,b) in CONTRASTS.items():
        row[name+"_delivery_delta"] = int(cells[a]["success"])-int(cells[b]["success"])
    row["interaction"] = row["bend_delivery_delta"]-row["standard_delivery_delta"]
    for k in PATH:
        contrast = g["between_upstream"][k]
        row[k+"_object_in_tcp_distance_mm"] = contrast["handoff"]["object_in_tcp_mm"]
        row[k+"_max_drift_delta_mm"] = contrast["max_drift_delta_mm"]
    return row


def _event(g, event):
    """Never substitute an unconditional sample for an unreachable event."""
    row = dict(job=g["job"], seed=g["seed"], event=event, matched=g["matched"])
    values = {}
    for k in CELLS:
        point = g["cells"].get(k, {}).get("placement", {}).get(event) or {}
        row[k+"_tick"] = point.get("tick")
        values[k] = row[k+"_mm"] = point.get("radius_mm")
    for name, (a,b) in CONTRASTS.items():
        paired = g["matched"] and values[a] is not None and values[b] is not None
        row[name+"_delta_mm"] = values[a]-values[b] if paired else None
    row["interaction_mm"] = (row["bend_delta_mm"]-row["standard_delta_mm"]
                             if g["matched"] and None not in values.values() else None)
    return row


def _event_summary(rows):
    results = []
    for (job, event), contrast in product(product(JOBS, EVENTS), (*CONTRASTS, "interaction")):
        key = "interaction_mm" if contrast == "interaction" else contrast+"_delta_mm"
        shared = [r for r in rows if r["job"] == job and r["event"] == event and r[key] is not None]
        result = dict(job=job, event=event, contrast=contrast, seeds=[r["seed"] for r in shared],
                      delta_mm=_numbers(r[key] for r in shared))
        if contrast in CONTRASTS:
            left, right = CONTRASTS[contrast]
            result.update(left=left, right=right, left_mm=_numbers(r[left+"_mm"] for r in shared),
                          right_mm=_numbers(r[right+"_mm"] for r in shared))
        else:
            # The interaction and both component means must use exactly
            # the same four-way event overlap, even when one route fails.
            for u in UP:
                result[u+"_route_mm"] = _numbers(r[u+"_delta_mm"] for r in shared)
        results.append(result)
    return results


def _effect(rows, field):
    return dict(**_numbers(row[field] for row in rows),
                positive=[r["seed"] for r in rows if r[field] > 0],
                negative=[r["seed"] for r in rows if r[field] < 0])


def _job(groups, pairs):
    verified = [r for r in pairs if r["complete"]]
    matched = [r for r in verified if r["matched"]]
    original = audit.summarize(groups)
    rates = {}
    for key in CELLS:
        total, common = original["all_starts"][key], original["conditional"][key]
        rates[key] = dict(gsr=_rate(total["grasps"], total["n"]), tsr=_rate(total["successful"], total["n"]),
                          eligible=total["transport_eligible"], conflicts=total["conflicts"],
                          conditional=_rate(common["successful"], common["n"]),
                          failures={k:v for k,v in total["outcomes"].items() if k != "delivery_success"})
    delta = {key:_effect(matched, key+"_delivery_delta") for key in CONTRASTS}
    delta["interaction"] = _effect(matched, "interaction")
    motion = {u:{label:_numbers(p[f"{u}_{label}_midpoint_change_mm"] for p in matched)
                 for label in ("reference", "tcp", "object")} for u in UP}
    return dict(complete=len(verified), verified=sum(r["n_verified"] for r in pairs), planned=len(pairs),
                shared=_rate(sum(r["shared_start"] for r in verified), len(verified)),
                matched=_rate(len(matched), len(verified)), matched_seeds=[r["seed"] for r in matched],
                exclusions={k:[p["seed"] for p in pairs if p["excluded"] == k] for k in REASONS},
                cells=rates, contrasts=delta, motion=motion)


def build(evidence, *, partial):
    n = _check_grid(evidence, partial)
    groups = evidence["groups"]
    episodes = [_episode(g, k) for g,k in product(groups, CELLS)]
    pairs = [_pair(g) for g in groups]
    events = [_event(g,k) for g,k in product(groups, EVENTS)]
    conflicts = [dict(job=g["job"], seed=g["seed"], cell=k, matched=g["matched"], outcome=r["outcome"],
                      flag=flag, description=FLAGS.get(flag,flag), open_gap_ticks=r.get("open_gap_ticks"),
                      hold_evidence=r.get("hold_evidence"), directory=r["file"])
                 for g in groups for k,r in g["cells"].items() for flag in r["conflicts"]]
    jobs = {job:_job([g for g in groups if g["job"] == job], [p for p in pairs if p["job"] == job])
            for job in JOBS}
    return dict(protocol=study.PROTOCOL, status="progress" if partial else "formal", verified=n,
                planned=120, jobs=jobs, events=_event_summary(events), conflicts=conflicts,
                episodes=episodes, pairs=pairs, paired_events=events,
                missing=evidence["missing"], schedule_sha256=evidence["schedule_sha256"],
                verifier_sha256=evidence["verifier_sha256"], exporter_sha256=digest(Path(__file__)))


def collect(root, *, partial):
    plan = study.load(root/"schedule.json")
    if plan["jobs"] != list(JOBS) or plan["seeds"] != list(SEEDS):
        raise ValueError("H2 requires K1 A1 I1 and the complete seed plan 401–410")
    if not partial and any(not (root/i["directory"]/"cross.json").is_file() for i in study.schedule(JOBS, SEEDS)):
        raise ValueError("Missing receipts. Use --partial only for a progress report")
    result = build(audit.verify(root, partial=partial), partial=partial)
    if result["schedule_sha256"] != digest(root/"schedule.json") or plan != study.load(root/"schedule.json"):
        raise ValueError("H2 schedule changed during review")
    current = study._sources()
    result.update(source_hashes=plan["sources"], solver_files=plan["solver_files"], video=plan["video"],
                  source_differences=sorted(k for k in current.keys() | plan["sources"].keys()
                                            if current.get(k) != plan["sources"].get(k)))
    return result


def _pct(rate):
    return "—" if not rate["n"] else f"{100*rate['rate']:.1f}%（{rate['n']} 中 {rate['count']}）"


def _pp(effect):
    return "—" if not effect["n"] else f"{100*effect['mean']:+.1f}"


def _mm(entry):
    if not entry["n"]:
        return "—"
    return f"{entry['median']:.3f}（{entry['minimum']:.3f} 至 {entry['maximum']:.3f}）"


def _tags(items):
    return "、".join(map(str, items)) or "无"


def _text(report):
    progress = report["status"] == "progress"
    jobs = report["jobs"]
    lines = ["# H2 抓取与运输交叉试验" + ("（进度版）" if progress else ""), ""]
    if progress:
        lines.extend(["> 仅供检查进度。缺少收据的回合未计为失败。当前配对来自先完成的种子，不能据此报告最终效应。", ""])
    lines.extend([
        f"计划 120 回合，已复核 {report['verified']} 回合，尚缺 {len(report['missing'])} 回合。"
        f"其中 {sum(j['complete'] for j in jobs.values())} 个任务与种子组合收齐四组，"
        f"{sum(j['matched']['count'] for j in jobs.values())} 个可用于条件比较。",
        "",
        "问题是两种上游都把物体抓稳后，交付率和放置误差是否仍不同，运输中横向变轨是否改变这种差异。"
        "视觉组使用 Geometry Search feedback、腕视深度和目标实例掩码。中心专家读取稳定后的真实位姿与已知几何。"
        "它是特权诊断对照。两组使用同一控制器、轨迹生成器与物理裁判。", "",
        "## 全部已复核回合", "",
        "K1 为岛台搬罐，A1 为分拣台搬果，I1 为毛坯搬运。GSR 要求沿提取轴移动至少 100 mm 并抓稳 0.5 s。"
        "闭爪前补拍属于同一次抓取，拒绝抓姿也计入该组分母。TSR 要求完整交付和撤离。", "",
        "| 任务 | 上游与下游 | GSR | TSR | 可交接数 | 判据冲突回合 | 失败原因与次数 |",
        "|---|---|---|---|---:|---:|---|"])
    for job, data in jobs.items():
        for key, row in data["cells"].items():
            reasons = "、".join(f"{FAILURES.get(k,k)} {v}" for k,v in row["failures"].items())
            reasons = reasons or ("无" if row["gsr"]["n"] else "—")
            lines.append(f"| {job} | {LABELS[key]} | {_pct(row['gsr'])} | {_pct(row['tsr'])} | "
                         f"{row['eligible']} | {row['conflicts']} | {reasons} |")
    lines.extend(["", "## 交接资格和配对", "",
        "同一任务内以种子为单位。抓取阶段最后一个样本是第 2099 步，首次运输指令在 17.5 s 发出。"
        "共同可交接要求四组在交接前都实际持稳。有效配对另要求复位一致，且每种上游的标准与变轨回合"
        "通过前缀、观测、求解器已记录状态和变轨检查。两列比例均以收齐四组的种子为分母。", "",
        "| 任务 | 已核验回合 | 四组共同可交接 | 有效配对 | 有效种子 | 未进入比较的种子 |",
        "|---|---:|---|---|---|---|"])
    for job, data in jobs.items():
        excluded = "。".join(REASONS[k]+" "+_tags(v) for k,v in data["exclusions"].items() if v)
        lines.append(f"| {job} | {data['verified']} | {_pct(data['shared'])} | {_pct(data['matched'])} | "
                     f"{_tags(data['matched_seeds'])} | {excluded or '无'} |")
    lines.extend(["", "## 相同种子上的条件交付率", "",
        "只比较有效配对。差值是同一路线的视觉组减中心专家组，交互是变轨差值减标准差值，单位为百分点。"
        "仅视觉成功与仅专家成功的次数能揭示净差为零时是否存在互相抵消的变化。", "",
        "| 任务 | 路线 | 视觉交付 | 专家交付 | 仅视觉成功 | 仅专家成功 | 差值 | 交互 |",
        "|---|---|---|---|---:|---:|---:|---:|"])
    for job, data in jobs.items():
        for route, name in PATH.items():
            x = data["contrasts"][route]
            a,b = [data["cells"][k]["conditional"] for k in CONTRASTS[route]]
            interaction = _pp(data["contrasts"]["interaction"]) if route == "bend" else "—"
            lines.append(f"| {job} | {name} | {_pct(a)} | {_pct(b)} | {len(x['positive']) if x['n'] else '—'} | "
                         f"{len(x['negative']) if x['n'] else '—'} | {_pp(x)} | {interaction} |")
    if not any(j["matched"]["count"] for j in jobs.values()):
        lines.extend(["", "目前没有有效配对，差值与交互均无法估计。"])
    elif all(not e["positive"] and not e["negative"] for j in jobs.values()
             for e in j["contrasts"].values()):
        lines.extend(["", "已配对种子中没有出现交付成败的分歧。当前观察不足以证明两种抓取等效，也不支持宣称变轨提高了交付率。"])
    lines.extend(["", "## 运输中点横向变化", "",
        "下表是变轨减标准在 24.625 s 的水平法向位移，扣除 19 s 前已有的分离量。正向指向标准路线左侧。"
        "按同一上游和种子计算，给出中位数和最小至最大值，单位为毫米。", "",
        "| 任务 | 上游 | 配对数 | 参考 | 夹爪中心 | 实际物体 |",
        "|---|---|---:|---:|---:|---:|"])
    for job, data in jobs.items():
        for u, values in data["motion"].items():
            lines.append(f"| {job} | {UP[u]} | {values['object']['n']} | {_mm(values['reference'])} | "
                         f"{_mm(values['tcp'])} | {_mm(values['object'])} |")
    lines.extend(["", "## 物体相对接收中心的水平误差", "",
        "同一种子、同一路线、双方都达到这一事件才计算。先求每个回合水平误差向量的长度，"
        "再对配对种子取均值。差值为逐种子视觉减专家的均值，正值表示视觉组离中心更远。"
        "确认放稳与撤离后确认使用各自的实际事件时刻。运输末步和最终位置另存于 event_stats.tsv，"
        "这两个固定时刻即使交付失败也可有读数。所有距离单位为毫米。", "",
        "| 任务 | 事件 | 路线 | 共同达到数 | 视觉均值 | 专家均值 | 差值 |",
        "|---|---|---|---:|---:|---:|---:|"])
    for row in report["events"]:
        if row["contrast"] not in PATH or row["event"] in ("carry_end", "final"):
            continue
        n = row["delta_mm"]["n"]
        vals = " | ".join(f"{row[k]['mean']:.3f}" if n else "—" for k in ("left_mm","right_mm","delta_mm"))
        lines.append(f"| {row['job']} | {EVENTS[row['event']]} | {PATH[row['contrast']]} | {n} | {vals} |")
    lines.extend(["", "### 同一种子四组均放稳时的变轨影响", "",
        "每种上游的变化为变轨后的放稳误差减标准路线误差，正值表示离中心更远。"
        "交互为视觉组变化减中心专家组变化。三列均使用四组都确认放稳的同一批种子，报告均值，单位为毫米。", "",
        "| 任务 | 种子数 | 视觉组变化 | 专家组变化 | 放稳误差交互 |", "|---|---:|---:|---:|---:|"])
    for r in report["events"]:
        if r["event"] == "stable" and r["contrast"] == "interaction":
            n = r["delta_mm"]["n"]
            values = " | ".join(f"{r[k]['mean']:.3f}" if n else "—"
                                for k in ("feedback_route_mm","center_route_mm","delta_mm"))
            lines.append(f"| {r['job']} | {n} | {values} |")
    lines.extend(["", "## 判据冲突与局限", ""])
    if report["conflicts"]:
        lines.extend(["| 任务 | 种子 | 组别 | 原判 | 独立检查 |", "|---|---:|---|---|---|"])
        for c in report["conflicts"]:
            lines.append(f"| {c['job']} | {c['seed']} | {LABELS[c['cell']]} | {c['outcome']} | {c['description']} |")
        lines.append("")
    else:
        lines.extend(["已核验回合未记录判据冲突。" if report["verified"] else "暂无可检查的回合。", ""])
    lines.extend(["- 独立运动学检查只提示矛盾，保留 原判和全部有效分母。共同运动不能证明实际夹持力。"
                  "原始仿真由独立 Isaac Lab 进程执行，此报告只在归档上复核。",
                  "- 每任务最多十个独立种子。四个条件共用同一批种子，跨任务也重复使用种子编号。"
                  "不把四回合当成四个独立样本。共同交接和共同达到事件都存在筛选，不能将其结论外推到未进入的回合。",
                  "- rates.tsv 给出各单项比例的 95% Clopper–Pearson 区间，采用独立同分布种子的二项抽样假设。"
                  "区间未作多重比较调整，不是配对差或交互的置信区间。样本很小时应结合增损种子解读。",
                  "- 两种上游同时改变信息来源、抓姿和可能的取景动作。毫米级差异不能单独证明哪一种误差导致了任务失败。"
                  "空白和破折号表示缺少有效读数。"])
    if report.get("source_differences"):
        lines.append("- 本机源码与运行清单中的摘要不同，涉及 "+_tags(report["source_differences"])+
                     "。已按当前复核程序重算，未据此认定两份源码完全相同。")
    return "\n".join(lines)+"\n"


def _tsv(path, rows, fields=()):
    keys = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=keys, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:int(v) if type(v) is bool else _tags(v) if isinstance(v,list) else v
                             for k,v in row.items()})


def write(report, output):
    rates = []
    for job, item in report["jobs"].items():
        for name in ("shared", "matched"):
            rates.append(dict(job=job, cell="all", metric=name, **item[name]))
        for cell, values in item["cells"].items():
            for name in ("gsr", "tsr", "conditional"):
                rates.append(dict(job=job, cell=cell, metric=name, **values[name]))
    events = []
    for row in report["events"]:
        flat = {k:v for k,v in row.items() if not isinstance(v, dict)}
        for name in ("left_mm","right_mm","delta_mm","feedback_route_mm","center_route_mm"):
            flat.update({name+"_"+k:v for k,v in row.get(name, {}).items()})
        events.append(flat)
    text = _text(report)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output/"report.md").write_text(text, encoding="utf-8")
    (output/"report.json").write_text(payload+"\n", encoding="utf-8")
    for name, rows in (("episodes",report["episodes"]), ("pairs",report["pairs"]),
                       ("paired_events",report["paired_events"]), ("event_stats",events), ("rates",rates)):
        _tsv(output/(name+".tsv"), [dict(report_status=report["status"], **r) for r in rows])
    _tsv(output/"conflicts.tsv", [dict(report_status=report["status"], **r) for r in report["conflicts"]],
         ("report_status", "job", "seed", "cell", "matched", "outcome", "flag", "description",
          "open_gap_ticks", "hold_evidence", "directory"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Label as progress and leave missing receipts unscored")
    args = parser.parse_args(argv)
    root, out = args.input.resolve(), args.output.resolve()
    if out.exists() or out.is_relative_to(root):
        parser.error("Choose a new output directory outside the original archive")
    result = collect(root, partial=args.partial)
    write(result, out)
    print(result["status"], result["verified"], "verified,", len(result["missing"]), "missing", out/"report.md")


if __name__ == "__main__":
    main()
