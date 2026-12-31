"""Compare two raw K1 recovery experiments after independent and joint replay.

All conditions share an identical protocol for the physical plant.
The VLM can differ from the rules only after the 32.25 s handoff.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from ambench_harness.x650 import recover_protocol as protocol
from ambench_harness.x650 import recover_run, recover_vlm

AGENTS = (*protocol.AGENTS, *recover_vlm.AGENTS)
LABELS = dict(zip(AGENTS, ("C0 原样继续", "C1 传感器规则", "C2 直接询问模型", "C3 模型加几何误差工具")))
LABELS["preview"] = "C4 模型加动作预估"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def rate(success, total):
    if not total:
        return {"success": success, "n": total, "rate": None, "ci95": None}
    lo, hi = binomtest(success, total).proportion_ci(method="exact")
    return {"success": success, "n": total, "rate": success / total, "ci95": [float(lo), float(hi)]}


def paired(a, b):
    """Signed effect on the same units. The exact test conditions on all discordances."""
    _require(len(a) == len(b), "Unpaired outcomes")
    gained = sum(int(y and not x) for x, y in zip(a, b))
    lost = sum(int(x and not y) for x, y in zip(a, b))
    discordant = gained + lost
    p = binomtest(gained, discordant).pvalue if discordant else 1. if a else None
    return dict(n=len(a), gained=gained, lost=lost, both_succeed=sum(int(x and y) for x, y in zip(a, b)),
                both_fail=sum(int(not x and not y) for x, y in zip(a, b)),
                net_gain=(gained-lost)/len(a) if a else None, two_sided_p=p)


def _verify_protocol(rule, vlm):
    # These records have distinct prompt protocols. All plant options must match.
    _require(rule["protocol"] == protocol.PROTOCOL
             and vlm["protocol"] in (recover_vlm.VERSION, recover_vlm.PREVIEW_VERSION)
             and rule.get("execution") == "fresh_kit_per_episode", "Expected isolated rule and VLM schedules")
    model = dict(vlm)
    model.pop("model")
    model["protocol"] = model.pop("physics_protocol")
    _require(rule == model, "Independent runs do not use the same physical protocol")


def _numbers(path):
    with np.load(path/"trace.npz", allow_pickle=False) as trace:
        return dict(trace)


def _physical(a, b, k):
    """Check the full state and command histories, not just the boundary sample."""
    test = protocol.compare(a, b, k)
    # Force/compensator histories up to, but not including, the new command.
    extra = np.max(np.abs(a["flight"][:k, 22:29] - b["flight"][:k, 22:29]), axis=0)
    test["peak_thrust_difference_n"] = float(extra[:4].max())
    test["peak_compensation_difference_n"] = float(extra[4:].max())
    return test


def _pixels(left, right):
    # Report every mismatch. PhysX repeatability need not imply bitwise equal RGB rendering.
    with (np.load(left/"wrist_handoff.npz", allow_pickle=False) as a,
          np.load(right/"wrist_handoff.npz", allow_pickle=False) as b):
        rgb = abs(a["rgb"].astype(np.int16) - b["rgb"].astype(np.int16))
        return dict(rgb_identical=not bool(np.any(rgb)), rgb_mae=float(rgb.mean()), rgb_max=int(rgb.max()),
                    depth_identical=np.array_equal(a["depth"], b["depth"], equal_nan=True))


def _audit_seed(roots, groups, agents):
    seed = groups[0]["seed"]
    _require(groups[1]["seed"] == seed, "Mismatched seed")
    records, paths = {}, {}
    for condition in protocol.CONDITIONS:
        for root, group in zip(roots, groups):
            for agent, case in group["cases"][condition].items():
                key = (condition, agent)
                paths[key] = root/case["directory"]
                records[key] = case
    rejected = [f"{c}/{a} {r['excluded']}" for (c, a), r in records.items() if r["excluded"]]
    for label, group in zip(("rule", "vlm"), groups):
        if not group["matched"]:
            rejected.append(label + "_unmatched")
    sources = {(v["mass_kg"], v["files"]["case.json"], v["files"][f"K1_native_{seed}.json"])
               for v in records.values()}
    if len(sources) != 1:
        rejected.append("scene_mismatch")
    tests = {}
    if not rejected:
        traces = {k: _numbers(d) for k, d in paths.items()}
        for c in protocol.CONDITIONS:
            # Use every pair; passing matches against a single reference is not transitive.
            for i, a in enumerate(agents):
                k = c, a
                for b in agents[i+1:]:
                    j = c, b
                    tag = f"{c}/{a}/{b}"
                    check = _physical(traces[k], traces[j], protocol.HANDOFF)
                    check.update(_pixels(paths[k], paths[j]))
                    check["public_identical"] = records[k]["files"]["public.json"] == records[j]["files"]["public.json"]
                    tests[tag] = check
                    if not check["passed"]:
                        rejected.append(tag)
    return dict(seed=seed, eligible=not rejected, excluded=rejected, joint_checks=tests), records

def _row(seed, condition, agent, case, matched):
    final = case.get("final", {})
    decision = case.get("decision", {})
    valid = decision.get("valid", True) if final else None
    correct = "translate" if condition == "short" else "continue"
    skill = case.get("action", {}).get("skill")
    return dict(seed=seed, condition=condition, agent=agent, eligible=matched, directory=case["directory"],
                excluded=case["excluded"], first_verified=case.get("first", {}).get("verified"),
                offset_y_m=case.get("first", {}).get("offset_xy_m", [None, None])[1],
                decision_valid=valid, answer=decision.get("response", {}).get("raw"), skill=skill,
                correct_skill=(valid and skill == correct), intervened=final.get("intervened"),
                reached_zone=final.get("recovered"), physical_success=final.get("success"),
                valid_success=(valid and final.get("success")), outcome=final.get("outcome"),
                decision_wall_s=case.get("decision_wall_s"),
                inference_s=decision.get("response", {}).get("inference_s"))


def _metrics(rows, agents=AGENTS):
    results = {}
    for c in protocol.CONDITIONS:
        selected = sorted([x for x in rows if x["eligible"] and x["condition"] == c], key=lambda r:r["seed"])
        table = {a: [r for r in selected if r["agent"] == a] for a in agents}
        seeds = [x["seed"] for x in table[AGENTS[0]]]
        _require(len(set(seeds)) == len(seeds) and all([x["seed"] for x in g] == seeds for g in table.values()),
                 "Expected the same distinct eligible seeds for all conditions")
        summary = {}
        for agent, group in table.items():
            stats = {name: rate(sum(bool(r[name]) for r in group), len(group)) for name in (
                "decision_valid", "correct_skill", "intervened", "reached_zone", "physical_success", "valid_success")}
            for key in ("decision_wall_s", "inference_s"):
                times = [r[key] for r in group if r[key] is not None]
                stats[key] = dict(n=len(times), median=float(np.median(times)), p95=float(np.percentile(times,95))) if times else None
            summary[agent] = stats
        pairs = {}
        contrasts = [("continue", "harness"), ("continue", "feedback"),
                     ("feedback", "harness"), ("direct", "harness")]
        if "preview" in agents:
            contrasts.extend((ref, "preview") for ref in ("continue", "feedback", "harness"))
        for baseline, agent in contrasts:
            pairs[f"{agent}_vs_{baseline}"] = paired([r["valid_success"] for r in table[baseline]],
                                                      [r["valid_success"] for r in table[agent]])
        results[c] = dict(agents=summary, comparisons=pairs)
    return results


def audit(rules, vlm, expected=None):
    """Public entry point. Recompute from raw evidence. Saved summary rows are not trusted."""
    rules, vlm = Path(rules), Path(vlm)
    a = recover_run.verify(rules)
    b = recover_vlm.verify(vlm)
    _require("groups" in b, "Need live VLM runs, not offline questions")
    _verify_protocol(a["config"], b["config"])
    agents = (*AGENTS, "preview") if b["config"]["protocol"] == recover_vlm.PREVIEW_VERSION else AGENTS
    groups = tuple({g["seed"]:g for g in t["groups"]} for t in (a,b))
    seeds = sorted(groups[0])
    _require(seeds == sorted(groups[1]) and (expected is None or seeds == sorted(expected)),
             "Supply the complete paired seed list without cherry-picking")
    units, rows = [], []
    for seed in seeds:
        unit, records = _audit_seed((rules,vlm), [g[seed] for g in groups], agents)
        units.append(unit)
        rows.extend(_row(seed, c, agent, r, unit["eligible"]) for (c, agent), r in records.items())
    eligible = [g for g in units if g["eligible"]]
    comparisons = [r for u in eligible for r in u["joint_checks"].values()]
    same_rgb = [u["seed"] for u in eligible if all(x["rgb_identical"] for x in u["joint_checks"].values())]
    same_inputs = [u["seed"] for u in eligible if all(x["public_identical"] for x in u["joint_checks"].values())]
    identical = [r for r in rows if r["seed"] in same_inputs]
    return dict(protocol="x650-k1-joint-audit-v1", rules=rules.name, vlm=vlm.name, configs=[a["config"], b["config"]],
                planned=len(seeds), matched=len(eligible), seeds=seeds, rows=rows, groups=units, agents=agents,
                metrics=_metrics(rows, agents), exact_rgb_seeds=same_rgb, exact_public_seeds=same_inputs,
                exact_public_metrics=_metrics(identical, agents),
                rgb_max_diff=max((x["rgb_max"] for x in comparisons), default=None),
                max_error={k:max(x["maxima"][k] for x in comparisons) for k in comparisons[0]["maxima"]} if comparisons else {})


def _frac(metric):
    return f"{metric['success']} / {metric['n']}" if metric["n"] else "未定义"


def _effect(pair):
    return f"{pair['net_gain']:+.1%}" if pair["n"] else "未定义"


def report(stats):
    cfg, vlm = stats["configs"]
    model = vlm["model"]["model"]
    preview = ("C4 在 C3 上增加两项动作的预估距离和预估剩余偏差，以及 50 mm 的策略偏好值，"
               "不会代替模型选择动作。" if "preview" in stats["agents"] else "")
    lines = ["# K1 运输后现场恢复对照", "",
             f"本批包含 {stats['planned']} 个原始种子，每个种子有正常与偏离两种情形，各比较 {len(stats['agents'])} 种决策，共 {len(stats['rows'])} 个物理回合。"
             f"通过全部物理配对检查的种子有 {stats['matched']} 个。各列的分母为配对种子数。",
             "", "## 现场观察与动作", "",
             f"前段使用 {cfg['observation_policy']}、X650 与 ARC 非线性 MPC。运输参考少走 {cfg['short_m']*1000:.0f} mm，"
             f"再由独立裁判确认实测偏差。交接时刻为 {cfg['handoff_tick']/cfg['hz']:.2f} 秒，"
             f"余下的修正时段为 {cfg['extra_ticks']/cfg['hz']:.1f} 秒。各组在原来的物理回合中继续下放与撤离。没有自动重抓。",
             "", f"各模型条件都由 {model} 读取腕视 RGB、托盘坐标和最近一秒的传感器数据，"
             "在继续与平移两个预先实现的技能之间选择。C3 额外展示由公开数据计算的水平误差。"
             f"{preview}C1 的规则不调用模型。仿真在模型回答时暂停，推理耗时按墙钟记录。",
             "", "|情形|策略|选对技能|主动平移|运抵|物理交付|有效交付|推理中位秒|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in protocol.CONDITIONS:
        for a in stats["agents"]:
            one = stats["metrics"][c]["agents"][a]
            times = one["inference_s"]
            values = [_frac(one[k]) for k in ("correct_skill", "intervened", "reached_zone", "physical_success", "valid_success")]
            lines.append("|"+"|".join(["正常" if c=="nominal" else "偏离",LABELS[a],*values,
                                       f"{times['median']:.2f}" if times else "—"])+"|")
    lines.extend(["", "模型回复无效时保留物理结果，有效交付另计失败。正常情形中的主动平移计作误干预。",
                  "", "## 偏离情形的配对净改善", "",
                  "|对照|救回数|损失数|有效交付率差|双侧精确 p 值|", "|---|---:|---:|---:|---:|"])
    for name, pair in stats["metrics"]["short"]["comparisons"].items():
        a,b = name.split("_vs_")
        p = f"{pair['two_sided_p']:.4g}" if pair["n"] else "未定义"
        lines.append(f"|{LABELS[a]} 相对 {LABELS[b]}|{pair['gained']}|{pair['lost']}|{_effect(pair)}|{p}|")
    lines.extend(["", "主对照为 C3 相对 C0。其余比较为探索性结果，未作多重校正。"
                  "C3 相对 C1 可以说明模型在简单反馈规则基础上是否还有增益。机体、抓姿和底层执行控制在各组保持一致。",
                  "", f"两种情形各组腕图 RGB 均逐像素一致的种子数为 {len(stats['exact_rgb_seeds'])}，"
                  f"公开包也完全一致的为 {len(stats['exact_public_seeds'])}。物理状态匹配不保证渲染输入逐字节相同。"
                  "原始公开包完全一致的子集成绩、各指标精确二项区间、配对误差和未匹配原因见 summary.json。"
                  "只覆盖 K1 的一类受控偏差与固定决策点，不能外推到未知异常的连续在线发现、真实部署或其他任务。"])
    return "\n".join(lines)+"\n"


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rules", type=Path, required=True)
    cli.add_argument("--vlm", type=Path, required=True)
    cli.add_argument("--seed", nargs="+", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    data = audit(args.rules, args.vlm, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "summary.json").write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)+"\n")
    (args.output / "report.md").write_text(report(data))
    with (args.output / "episodes.tsv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, delimiter="\t", fieldnames=data["rows"][0].keys())
        writer.writeheader()
        writer.writerows(data["rows"])
    print(f"{data['matched']} / {data['planned']} complete seeds matched")
    return 0 if data["matched"] == data["planned"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
