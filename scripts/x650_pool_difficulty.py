"""Pool complete, disjoint X650 v2 comparison.json reports at the seed level.

python scripts/x650_pool_difficulty.py --input PAIR_A PAIR_B --output NEW [--margin-pp 10]
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v2_difficulty as single

paired, export = single.paired, single.export
_require = export._require
METHODS = (paired.PRIMARY, paired.BASELINE)


def _conditions(report):
    """Check recorded permissions and video requests, not the outcome-dependent frame count."""
    arms = [report[k] for k in ("primary", "baseline")]
    _require(all(arm["physical_replay_performed"] is False for arm in arms), "Expected audited reports")
    requests = defaultdict(list)
    for a, b, match in zip(*(arm["records"] for arm in arms), report["matching"], strict=True):
        job = match["job"]
        sensor = "wrist_axial_depth_and_instance_mask" if job.endswith("1") else "wrist_depth_instance_mask_public_shape"
        _require(match["perception"] == sensor, "Incompatible perception permissions")
        _require(a["directory"] != b["directory"] and a["audit"] in arms[0]["audits"]
                 and b["audit"] in arms[1]["audits"], "Inconsistent source pairing")
        _require(type(a["video_requested"]) is bool and a["video_requested"] is b["video_requested"],
                 "Different video requests within pair")
        requests[job].append(a["video_requested"])
    return dict(protocols=[arm["protocol"] for arm in arms], video_requested=dict(requests))


def analyze(inputs, margin_pp=None):
    samples, seen, batches = defaultdict(dict), set(), []
    conditions = None
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            path /= "comparison.json"
        digests = {}
        report = export._load(path, digests)
        seeds = report["seeds"]
        # Reconstruct the original ten-seed summaries, pairing and intervals under
        # the frozen v2 contexts. Never resize the original grid to the pooled n.
        with single.v2._grid(seeds):
            _require(not seen.intersection(seeds), "Overlapping seeds across batches")
            block, _ = single._checked(report)
            current = _conditions(report)
        if conditions is None:
            conditions = current
        _require(current == conditions, "Different protocols or recording schedules across batches")
        for cell, values in block.items():
            samples[cell].update(values)
        batches.append(dict(seeds=seeds, comparison_sha256=digests[str(path)]))
        seen.update(seeds)
    _require(batches, "At least one complete paired report is required")
    seeds = sorted(seen)
    screen = paired.calibration.compare_rates(
        samples, methods=METHODS, seeds=seeds, margin=None if margin_pp is None else margin_pp/100)
    checks = screen["contrasts"]
    _require(not screen["missing"] and Counter(c["kind"] for c in checks)
             == {"same_level":18, "easier_minus_harder":12}, "Incomplete pooled matrix")
    levels = {}
    for level in "123":
        same = [c for c in checks if c["kind"] == "same_level" and c["pair"][0][1] == level]
        levels[level] = dict(counts=dict(Counter(c["status"] for c in same)),
                             envelope=max(abs(x) for c in same for x in c["interval"]),
                             saturated=[s for s in screen["floor_or_ceiling"] if s[1][1] == level])
    return dict(batches=batches, conditions=conditions, seeds=seeds, n_per_cell=len(seeds), episodes=18*len(seeds),
                margin_pp=margin_pp, margin_role="none" if margin_pp is None else "sensitivity",
                raw_evidence_rechecked=False, physical_replay_performed=False,
                same_level_equivalence="not_established", levels=levels, calibration=screen)


def _write(data, out):
    screen, margin = data["calibration"], data["margin_pp"]
    levels = data["levels"]
    cells, contrasts = [], []
    lines = ["# X650 v2 多批次难度复核", "",
             f"复算 {len(data['batches'])} 份十种子双组报告。每种方法每项任务共 {data['n_per_cell']} 个不同种子，"
             f"合计 {data['episodes']} 个完整任务回合。每回合只计一次，以整单交付和撤离判定 TSR。",
             "本次汇总未读取原始轨迹，未重新运行物理仿真。区间以各方法和任务内种子独立同分布为前提。",
             "", "未指定同级容差。" if margin is None else f"±{margin:g} 个百分点仅用于同级差异的敏感性分析。",
             "18 个单元采用 Bonferroni 校正的精确二项区间。各单元上下界交叉相减，得到至少 95% 同时覆盖的差值区间。"
             "区间含零不能证明同级等难。", ""]
    for level, row in levels.items():
        flags = "、".join(f"{single.STATUS[k]} {v} 组" for k,v in row["counts"].items())
        lines.append(f"- L{level} 的六项同级对照中，{flags}。覆盖所有区间所需的最小对称半宽向上取整为 "
                     f"{paired._halfwidth(row['envelope'])} 个百分点。")
    if screen["floor_or_ceiling"]:
        lines.extend(["", "**全成或全败警告**　以下单元无法充分区分难度。"])
        for method, job in screen["floor_or_ceiling"]:
            label = "全成" if screen["rates"][method][job]["success"] else "全败"
            lines.append(f"- {paired.LABEL[method]} {job} {label}")
    lines += ["", "| 方法 | 任务 | 成功回合 | 总回合 | TSR (%) | 同时区间 (%) |",
              "|---|---|---:|---:|---:|---|"]
    for method, group in screen["rates"].items():
        for job, row in group.items():
            k, n = row["success"], row["trials"]
            cells.append([method,job,k,n,row["tsr"],*row["interval"],"全成" if k == n else "全败" if not k else ""])
            lines.append(f"| {paired.LABEL[method]} | {job} {export.NAMES[job]} | {k} | {n} | "
                         f"{paired._pp(row['tsr'])} | {paired._range(row['interval'])} |")
    lines += ["", "前项减后项，差值和区间以百分点表示。相邻比较中正值表示后一级完成率较低。", "",
              "| 方法 | 类型 | 前项 | 后项 | TSR 差 | 同时区间 | 判断 |", "|---|---|---|---|---:|---|---|"]
    for c in screen["contrasts"]:
        method, (a,b), status = c["method"], c["pair"], c["status"]
        kind = "同级" if c["kind"] == "same_level" else "相邻"
        contrasts.append([method,kind,a,b,c["delta"],*c["interval"],status])
        lines.append(f"| {paired.LABEL[method]} | {kind} | {a} | {b} | {paired._pp(c['delta'])} | "
                     f"{paired._range(c['interval'])} | {single.STATUS[status]} |")
    out.mkdir(parents=True, exist_ok=False)
    (out/"difficulty.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    export._tsv(out/"cells.tsv", "v2 汇总", ["方法","任务","成功","种子数","TSR","下界","上界","警告"], cells)
    export._tsv(out/"contrasts.tsv", "v2 汇总", ["方法","类型","前项","后项","TSR 差","下界","上界","判断"], contrasts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True, nargs="+", action="extend")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin-pp", type=float, help="Optional sensitivity margin, in percentage points")
    args = parser.parse_args(argv)
    try:
        _require(not args.output.exists() and not args.output.is_symlink(), "Use a fresh output directory")
        _write(analyze(args.input, args.margin_pp), args.output)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(args.output/"report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
