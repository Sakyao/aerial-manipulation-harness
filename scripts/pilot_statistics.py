"""Paired, per-task comparisons from the audited work order pilot tables."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from scipy.stats import binomtest

from ambench_harness.x650.calibration import compare_rates
from ambench_harness.unified.missions import JOBS


def paired(samples, left, right, seeds):
    pairs = []
    for job in JOBS:
        a, b = samples[left, job], samples[right, job]
        keys = sorted(a.keys() & b.keys())
        outcomes = Counter((a[k], b[k]) for k in keys)
        wins = outcomes[True, False]
        losses = outcomes[False, True]
        # Only fully observed task pairs get a test. Adjust for all nine planned tests.
        p = None
        if len(keys) == len(seeds):
            p = binomtest(wins, wins+losses, .5).pvalue if wins+losses else 1.
        pairs.append(dict(job=job, n=len(keys), matched_seeds=keys, both=outcomes[True, True],
                          left_only=wins, right_only=losses, neither=outcomes[False, False],
                          delta=(wins-losses)/len(keys) if keys else None,
                          exact_p=p, bonferroni_p=min(1., p*len(JOBS)) if p is not None else None))
    return pairs


def statistics(audit, rows):
    seeds, methods = audit["seeds"], audit["methods"]
    if set(methods) != {"geometry", "ggcnn"} or len(methods) != 2:
        raise ValueError("Expected Geometry Search and GG-CNN")
    remaining = {(m, j, s) for m in methods for j in JOBS for s in seeds}
    samples, reasons = defaultdict(dict), defaultdict(Counter)
    if len(remaining) != audit["planned"]:
        raise ValueError("Unexpected planned trial count")
    for row in rows:
        m, j, s = key = row["method"], row["job"], int(row["seed"])
        if key not in remaining:
            raise ValueError(f"Duplicate or unexpected episode {key}")
        remaining.remove(key)
        if row["status"] == "missing" and not row["success"]:
            continue
        if row["status"] != "scored" or row["success"] not in ("1", "0"):
            raise ValueError(f"Malformed audited outcome {key}")
        samples[m, j][s] = row["success"] == "1"
        if not samples[m, j][s]:
            reasons[m, j][row["outcome"]] += 1
    if remaining or sum(map(len, samples.values())) != audit["scored"]:
        raise ValueError("Incomplete export or incorrect audited denominator")
    full = {}
    details = []
    for method in methods:
        for job in JOBS:
            results = samples[method, job]
            n, k = len(results), sum(results.values())
            cell = audit["summary"][method]["by_job"][job]
            if (k, n) != (cell["tsr"]["successes"], cell["tsr"]["n"]):
                raise ValueError("Aggregate disagrees with episode scores")
            if n == len(seeds):
                full[method, job] = results
            details.append(dict(method=method, job=job, successes=k, scored=n, missing=len(seeds)-n,
                                failures=dict(reasons[method, job])))
    return dict(catalogue=audit["task_catalogue"], scope="descriptive pilot, no equivalence margin",
                complete=len(full) == 2*len(JOBS), details=details,
                pairs=paired(samples, "geometry", "ggcnn", seeds),
                difficulty=compare_rates(full, methods=methods, seeds=seeds))


def markdown(report):
    lines = ["# 同起点全程对照", "",
             "以同作业同种子组成一对。只比较双方都有完整有效结果的回合。任务失败保留，缺测另外列出。",
             "表中差值为 Geometry Search 减去 GG-CNN 的完整任务成功率，单位为百分点。",
             "两种抓取器的执行适配不同，差值反映整套配置。完整配对后才给出双侧精确 McNemar 检验，按九项比较进行 Bonferroni 校正。", "",
             "| 任务 | 配对数 | 均通过 | 仅 Geometry | 仅 GG-CNN | 均失败 | 差值 | 校正后 p |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in report["pairs"]:
        d = "—" if p["delta"] is None else f'{100*p["delta"]:+.1f}'
        prob = "—" if p["bonferroni_p"] is None else f'{p["bonferroni_p"]:.4g}'
        lines.append(f'| {p["job"]} | {p["n"]} | {p["both"]} | {p["left_only"]} | '
                     f'{p["right_only"]} | {p["neither"]} | {d} | {prob} |')
    lines += ["", "## 任务难度", "",
              "缺少完整样本的比较留空。区间由 18 个成功率的同时精确二项区间相减得到，整体覆盖率至少 95%，假设各任务内的种子独立。",
              "同级比较按表中左项减右项，递进比较按低等级减高等级。没有预先锁定等效界限，不宣称同级等难。", "",
              "| 方法 | 比较 | TSR 差值（百分点） | 同时区间（百分点） |",
              "|---|---|---:|---:|"]
    for c in report["difficulty"]["contrasts"]:
        d, interval = "—", "—"
        if c["status"] != "missing":
            d = f'{100*c["delta"]:+.1f}'
            interval = " 至 ".join(f"{100*x:+.1f}" for x in c["interval"])
        lines.append(f'| {c["method"]} | {" − ".join(c["pair"])} | {d} | {interval} |')
    lines += ["", "## 失败记录", "", "仅列已判分的失败。详细原因见原始轨迹与逐目标表。", ""]
    for c in report["details"]:
        if c["failures"]:
            reasons = "，".join(f"{k} × {v}" for k, v in c["failures"].items())
            lines.append(f'- {c["method"]} {c["job"]}　{reasons}')
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    audit = json.loads((folder/"audit.json").read_text())
    with (folder/"episodes.tsv").open(newline="") as f:
        report = statistics(audit, csv.DictReader(f, delimiter="\t"))
    for name, value in (("statistics.json", json.dumps(report, indent=2, allow_nan=False)+"\n"),
                        ("comparisons.md", markdown(report))):
        with (folder/name).open("x", encoding="utf-8") as f:
            f.write(value)


if __name__ == "__main__":
    main()
