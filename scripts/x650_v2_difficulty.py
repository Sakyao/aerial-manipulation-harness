"""Check an audited v2 comparison and explain difficulty without changing task scores.

python scripts/x650_v2_difficulty.py --input PAIRED --output NEW [--margin-pp PP]
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import x650_v2_report as v2

paired, export = v2.paired, v2.export
_require = export._require
CHECKS = {
    "K1": "按罐盖距图边的余量分层，对照首帧与闭爪前补拍。",
    "K2": "固定罐体惯量，核查层板净空和提罐后退出时的偏移。",
    "K3": "按柜门初开度分层，区分开门未达标和开门后取罐失败。",
    "A1": "按果实初始朝向复查夹持中心和落盘时的网格余量。",
    "A2": "分开检查果墙遮挡、果柄脱离和轮末邻果位移。",
    "A3": "先核对前果交付与留存，再在可达的同一目标上复测返程后的抓取。",
    "I1": "按毛坯短轴朝向检查夹持宽度和运输中的相对滑移。",
    "I2": "区分低位取件与高位插入，核对插深和撤离后自持。",
    "I3": "拆分旧灯拔出、回收和新灯安装，复查旧灯事后扰动。",
}
STATUS = dict(no_margin="未设容差", outside_margin="区间在界外", within_margin="区间在界内",
              inconclusive="证据不足", ordered="后一级成功率较低", reversed="后一级成功率较高")


def _checked(report, edition=v2.benchmark_v2):
    """Rebuild the summary with each arm active separately. Do not invoke Isaac."""
    _require(report["audits"] and report["physical_replay_performed"] is False, "Expected a paired report")
    groups, samples = [], {}
    for label, method in (("primary", "geometry"), ("baseline", "mask")):
        arm = report[label]
        with edition.audit_context(method):
            desc, trials = v2.difficulty._arm(arm, allow_partial=False)
        _require(desc["by_job"] == arm["attrition"] and arm["seeds"] == report["seeds"]
                 and arm["audits"] and arm["audits"].items() <= report["audits"].items()
                 and list(trials) == list(export.GRID), "Inconsistent arm or seed order")
        for (job, seed), row in trials.items():
            evidence = row["edition_evidence"]
            _require((evidence["edition"], evidence["job"], evidence["seed"]) ==
                     (edition.VERSIONS[method], job, seed), "Wrong evidence edition or identity")
            samples.setdefault((desc["method"], job), {})[seed] = row["success"]
        groups.append(trials)
    for key, match in zip(export.GRID, report["matching"], strict=True):
        hashes = [rows[key]["edition_evidence"]["layer_sha256"] for rows in groups]
        _require((match["job"], match["seed"]) == key and match["layer"]["raw"] == hashes,
                 "Different pairing or layer evidence")
    rebuilt = paired.compare(report["primary"], report["baseline"])
    for key, expected in rebuilt.items():
        # The paired writer converts tuples to JSON arrays. Preserve its numerical precision.
        _require(json.dumps(report[key], sort_keys=True) == json.dumps(expected, sort_keys=True),
                 f"Inconsistent paired {key}")
    return samples, rebuilt


def _actions(report, comparison, checks=CHECKS):
    tasks = {}
    for metric in comparison["metrics"]:
        if metric["metric"] != "tsr":
            continue
        job = metric["job"]
        a, b = [report[label]["attrition"][job] for label in ("primary", "baseline")]
        common = sorted(a["failed_stages"].keys() & b["failed_stages"].keys())
        if not a["failed_stages"] and not b["failed_stages"]:
            reason = "两组全成，优先扩充独立样本。"
        elif common:
            reason = "两组均在" + "、".join(map(export._stage, common)) + "出现失败，先复查共同环节。"
        else:
            reason = "未见共同失败阶段，先核查方法差异。"
        losses = {k:b["losses"][k]-a["losses"][k] for k in v2.difficulty.LOSSES}
        _require(sum(losses.values()) == metric["wins"]-metric["losses"], "Inconsistent loss decomposition")
        tasks[job] = dict(tsr_pair=metric, primary=a, baseline=b, fewer_losses=losses, check=reason+checks[job])
    return tasks


def analyze(report, margin_pp=None, *, edition=v2.benchmark_v2):
    version = edition.VERSIONS["geometry"].split("-")[-1]
    checks = dict(CHECKS)
    if version == "v5":
        checks["K1"] = "按首帧轮廓完整性、手指可见空间和路径检查结果区分拒抓原因。"
    if version in ("v3", "v4", "v5"):
        checks.update(I1="核对新灯取起后在盘内是否放稳，以及撤手是否碰到灯。",
                      K2="核对肉罐两侧可夹宽度、退出层板时的间距和托盘边沿间距。")
    with v2._grid(report["seeds"]):
        samples, comparison = _checked(report, edition)
        screen = paired.calibration.compare_rates(samples, methods=(paired.PRIMARY, paired.BASELINE),
            seeds=export.SEEDS, margin=None if margin_pp is None else margin_pp/100)
    levels = {}
    for level in "123":
        same = [c for c in screen["contrasts"] if c["kind"] == "same_level" and c["pair"][0][1] == level]
        counts = Counter(c["status"] for c in same)
        levels[level] = dict(counts=dict(counts), envelope=max(abs(x) for c in same for x in c["interval"]),
                             saturated=[s for s in screen["floor_or_ceiling"] if s[1][1] == level])
    return dict(edition=version, seeds=report["seeds"], margin_pp=margin_pp, margin_role="none" if margin_pp is None else "sensitivity",
                same_level_equivalence="not_established", raw_evidence_rechecked=False,
                levels=levels, calibration=screen, tasks=_actions(report, comparison, checks))


def _failures(group):
    return "、".join(f"{export._stage(k)} {n}" for k,n in sorted(group["failed_stages"].items())) or "无"


def _document(data):
    margin = data["margin_pp"]
    lines = [f"# X650 {data['edition']} 九任务难度复核", "",
             "九项任务各用同一组十个种子 " + "、".join(map(str, data["seeds"])) + "。"
             "按任务和种子配对，合计 90 对整单。此处复算双组报告中的计数和区间，未重新审查原始轨迹。",
             "", "## 同级对照", "",
             "未指定容差，暂不判断是否落入容差。" if margin is None else
             f"按 ±{margin:g} 个百分点做敏感性检查，未核验容差是否事先登记。",
             "每级有两种方法各三个跨场景比较。以下半宽向上取整，表示包住六个差值区间所需的对称范围。"
             "它不决定允许的差距。全成或全败会限制区分能力。同级等难尚未证明。", ""]
    for level, group in data["levels"].items():
        flags = "、".join(f"{STATUS[k]} {n} 组" for k,n in group["counts"].items())
        lines.append(f"- L{level} 有 {flags}，所需半宽 {paired._halfwidth(group['envelope'])} 个百分点，"
                     f"全成或全败单元 {len(group['saturated'])} 个。")
    lines += ["", "## 各任务完成情况与复查建议", "",
              "下表按完整工单计算 TSR。独过数只计一种方法成功的配对。差值为主组减基线，单位为百分点。"
              "保守 95% 区间针对单项方法差。失败阶段列只计每条工单首次未通过的判据。"
              "建议用于规划下一轮对照，不能从中认定失败原因。", "",
              "| 任务 | 主组成功 | 基线成功 | 主组独过 | 基线独过 | TSR 差及区间 | 主组首次失败 | 基线首次失败 | 待核查 |",
              "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |"]
    for job, item in data["tasks"].items():
        m = item["tsr_pair"]
        lines.append(f"| {job} {export.NAMES[job]} | {m['primary']} | {m['baseline']} | {m['wins']} | {m['losses']} | "
                     f"{paired._pp(m['delta'])} {paired._range(m['conservative'])} | "
                     f"{_failures(item['primary'])} | {_failures(item['baseline'])} | {item['check']} |")
    lines += ["", "## 同级与相邻等级的逐项差异", "",
              "在每个方法和任务单元内假设种子独立同分布。对 18 个单元的成功率作 Bonferroni 校正的精确二项区间，"
              "交叉相减得到至少 95% 同时覆盖的保守差值区间。差值为前项减后项，单位为百分点。"
              "相邻等级仅在区间完全大于零时支持后一级成功率下降。区间含零不能证明相等。", "",
              "| 方法 | 对照 | 前项 | 后项 | TSR 差 | 同时区间 | 判断 |", "| --- | --- | --- | --- | ---: | --- | --- |"]
    for c in data["calibration"]["contrasts"]:
        kind = "同级" if c["kind"] == "same_level" else "相邻"
        a, b = c["pair"]
        lines.append(f"| {paired.LABEL[c['method']]} | {kind} | {a} | {b} | {paired._pp(c['delta'])} | "
                     f"{paired._range(c['interval'])} | {STATUS[c['status']]} |")
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--edition", choices=("v2", "v3", "v4", "v5"), default="v2")
    parser.add_argument("--input", type=Path, required=True, help="Paired directory or comparison.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--margin-pp", type=float, help="Sensitivity margin in percentage points, default unset")
    args = parser.parse_args(argv)
    try:
        source = args.input/"comparison.json" if args.input.is_dir() else args.input
        digests = {}
        if args.edition == "v5":
            from scripts import x650_v5_report as v5
            with v5.labels():
                report = analyze(export._load(source, digests), args.margin_pp, edition=v5.benchmark_v5)
                text = _document(report)
        elif args.edition in ("v3", "v4"):
            from scripts import x650_v3_report as v3
            from ambench_harness.x650 import benchmark_v4
            engine = benchmark_v4 if args.edition == "v4" else v3.benchmark_v3
            with v3.labels():
                report = analyze(export._load(source, digests), args.margin_pp, edition=engine)
                text = _document(report)
        else:
            report = analyze(export._load(source, digests), args.margin_pp)
            text = _document(report)
        report["source_sha256"] = digests[str(source)]
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output/"difficulty.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                               allow_nan=False)+"\n", encoding="utf-8")
        (args.output/"report.md").write_text(text, encoding="utf-8")
        print(args.output/"report.md")
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
