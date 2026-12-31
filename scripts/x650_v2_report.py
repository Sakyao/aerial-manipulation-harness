"""Recheck and report complete X650 v2 runs, one protocol at a time.

python scripts/x650_v2_report.py --primary RUN_A RUN_B --output NEW
python scripts/x650_v2_report.py --primary GEO --baseline MASK --output PAIRED
"""
import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

if not __package__:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root/"src"), str(root/"benchmarks/ambench/source/ambench_learn")]

from scripts import compare_x650_benchmark as paired, x650_difficulty as difficulty
from ambench_harness.x650 import benchmark_v2

export = paired.export
_require = export._require
DEFAULT_SEEDS = tuple(range(801, 811))
REVISION = (
    "K2、K3 保留罐体质量，按均质圆柱计算转动惯量，并核对 PhysX 实测值。"
    "A1、A2、A3 按实测位姿变换果实碰撞网格，取各顶点到四面侧壁的最小有符号距离作为水平余量，"
    "负值表示越界。已交付果实也按此复查。支撑高度、静稳时间和撤离要求不变。"
    "各组沿用各自的上游抓姿算法、观测权限与控制预算。物理修订可能改变后续状态和机会数。"
    "目标实例与工位已给定，未检验自主搜索、识别或理解装配流程的能力。"
    "本表只纳入本版完整批次，不能将跨版本差异单独归因于抓取算法，也不能由此证明同级等难。"
)


@contextmanager
def _grid(seeds):
    seeds = tuple(seeds)
    _require(len(seeds) == 10, "Specify exactly ten distinct seeds")
    export.batch._validate(export.JOBS, seeds)
    with patch.object(export, "SEEDS", seeds), patch.object(export, "GRID", tuple(product(export.JOBS, seeds))):
        yield


def _arm(method, inputs, roots, edition=benchmark_v2):
    audits = {}
    policy = paired.PRIMARY if method == "geometry" else paired.BASELINE
    episode = export._episode

    def checked(folder, row):
        # Keep the physical evidence returned by the versioned replayer, including lamp layer hashes.
        return dict(episode(folder, row), edition_evidence=row["edition_evidence"])

    with edition.audit_context(method) as batch, patch.object(export, "_episode", checked):
        _require(batch is export.batch and batch.PROTOCOL["version"] == edition.VERSIONS[method]
                 and batch.PROTOCOL["observation_policy"] == policy, "Wrong audit context")
        try:
            records = export.collect(inputs, roots, partial=False, digests=audits)
        except ValueError as exc:
            if str(exc).startswith("Incomplete 301–310 matrix"):
                raise ValueError(f"Incomplete {edition.VERSIONS[method].split('-')[-1]} matrix, all nine jobs and ten seeds must verify") from exc
            raise
        summary = export.summarize(records, partial=False)
        attrition, _ = difficulty._arm(summary, allow_partial=False)
        return dict(summary, audits=audits, attrition=attrition["by_job"], physical_replay_performed=False)


def _run(primary, baseline, roots, texture_proof=None, edition=benchmark_v2):
    first = _arm("geometry", primary, roots, edition)
    if not baseline:
        return first
    second = _arm("mask", baseline, roots, edition)
    audits = {**first["audits"], **second["audits"]}
    proof = export._load(texture_proof, audits) if texture_proof else None
    matches = []
    for a, b in zip(first["records"], second["records"], strict=True):
        match = paired._match(a, b, proof)
        hashes = [row["edition_evidence"]["layer_sha256"] for row in (a, b)]
        _require(match["layer"] and match["layer"]["raw"] == hashes, "Unverified scene layers")
        matches.append(match)
    return dict(primary=first, baseline=second, matching=matches, audits=audits, seeds=list(export.SEEDS),
                physical_replay_performed=False, **paired.compare(first, second))


def _document(report):
    dual = "primary" in report
    arms = [report["primary"], report["baseline"]] if dual else [report]
    labels = [paired.LABEL[arm["protocol"]["observation_policy"]] for arm in arms]
    versions = "、".join(f"{label} `{arm['protocol']['version']}`" for label, arm in zip(labels, arms))
    seeds = "、".join(map(str, report["seeds"]))
    if dual:
        header = "双方法配对复核"
        content = paired._text(report)
        content = content.replace("按任务和种子 301 至 310 配对", "按任务和上述种子配对")
    else:
        header = labels[0]+"完整批次"
        content = export._document(report).replace("，范围 301 至 310", "")
        if labels[0] == paired.LABEL[paired.BASELINE]:
            content = content.replace("用于几何抓取", "用于生成掩码中点候选")
    _require("301 至 310" not in content, "Unexpected legacy report template")
    version = arms[0]["protocol"]["version"].split("-")[-1]
    lines = [f"# X650 九任务 {version} {header}", "", f"复核协议为{versions}。每项采用相同的十个种子 {seeds}。",
             "", REVISION, "", content.split("\n", 1)[1].strip(), "", "## 整回合损失分解", "",
             "每个种子在每项任务内只计一次。前四类损失和完整成功相加为十。"
             "未获首个有效判分包括未进入及入口无效。首抓通过后未抓齐也可能由前序交付失败造成。"
             "这些计数描述任务在哪一步中断，不能当作各阶段的独立成功概率。", "",
             "| 方法 | 任务 | 未获首次判分 | 首抓未过 | 首抓通过但未抓齐 | 全部抓稳仍未完成 | 完整成功 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, arm in zip(labels, arms):
        for job, row in arm["attrition"].items():
            counts = [row["losses"][key] for key in difficulty.LOSSES] + [row["completed"]]
            lines.append("| "+" | ".join([label, job, *map(str, counts)])+" |")
    if dual:
        lines += ["", "完整阶段分母与单组证据见[主组](primary/report.md)和[基线](baseline/report.md)。"]
    return "\n".join(lines)+"\n"


def write(report, output):
    # Reuse the verified JSON and TSV schemas. Change prose locally, never an existing report.
    if "primary" in report:
        with patch.object(paired, "_text", return_value=_document(report)):
            paired.write(report, output)
        for key in ("primary", "baseline"):
            write(report[key], output/key)
    else:
        with patch.object(export, "_document", return_value=_document(report)):
            export.write(report, output)


def main(argv=None, *, edition=benchmark_v2, default_seeds=DEFAULT_SEEDS):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--primary", type=Path, nargs="+", required=True, action="extend")
    parser.add_argument("--baseline", type=Path, nargs="+", action="extend")
    parser.add_argument("--seed", type=int, nargs="+", action="extend", help=f"Ten distinct seeds, default {default_seeds[0]}–{default_seeds[-1]}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-root", type=Path, nargs=2, action="append", default=[], metavar=("OLD", "NEW"))
    parser.add_argument("--texture-proof", type=Path, help="Optional paired texture relocation proof")
    args = parser.parse_args(argv)
    try:
        _require(not args.output.exists() and not args.output.is_symlink(), "Use a fresh output directory")
        _require(not args.texture_proof or args.baseline, "Texture proof requires a paired comparison")
        roots = [(old, new.resolve()) for old, new in args.map_root]
        _require(len(set(k for k, _ in roots)) == len(roots) and all(k.is_absolute() for k, _ in roots),
                 "Expected unique absolute source roots")
        roots.sort(key=lambda pair: -len(pair[0].parts))
        with _grid(args.seed or default_seeds):
            report = _run(args.primary, args.baseline, roots, args.texture_proof, edition)
            write(report, args.output)
        print(args.output/"report.md")
        return 0
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
