"""Plan X650 sample sizes using the frozen 18-cell screen. No episode data or simulation."""
import argparse
import csv
from functools import lru_cache
import json
from math import fsum, isfinite
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom, binomtest


CELLS = 2 * 9
CONFIDENCE = 1 - .05 / CELLS
DEFAULT_SIZES = (10, 30, 50, 100, 200, 500, 1000)


@lru_cache(maxsize=16)
def _bounds(n):
    """Use the very same SciPy exact interval as calibration.compare_rates."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    ci = np.array([binomtest(k, n).proportion_ci(confidence_level=CONFIDENCE, method="exact")
                   for k in range(n + 1)])
    ci.setflags(write=False)
    return ci[:, 0], ci[:, 1]


def _counts(event):
    # Each axis is one task's count of successes. Remove 0 and n on every axis.
    interior = event[(slice(1, -1),) * event.ndim]
    return dict(total_vectors=event.size, passing=int(event.sum()),
                nonsaturated_vectors=interior.size, passing_nonsaturated=int(interior.sum()))


def enumerate_ten(margins_pp):
    """Exhaust all pairs and triples of counts. Their frequencies are not probabilities."""
    low, high = _bounds(10)
    lower = low[:, None] - high[None, :]
    upper = high[:, None] - low[None, :]
    ordered = lower > 0
    reversed_order = upper < 0
    # L2 is shared by both adjacent comparisons. Do not combine unrelated L2 counts.
    chain = ordered[:, :, None] & ordered[None, :, :]
    same = []
    for pp in margins_pp:
        inside = (lower >= -pp / 100) & (upper <= pp / 100)
        triple = inside[:, :, None] & inside[:, None, :] & inside[None, :, :]
        same.append(dict(margin_pp=pp, pair=_counts(inside), three_sites=_counts(triple)))
    return dict(n=10, adjacent=_counts(ordered), reversed=_counts(reversed_order),
                inconclusive=_counts(~(ordered | reversed_order)),
                strict_order_vectors=np.argwhere(ordered).tolist(), both_adjacent=_counts(chain),
                two_perfect_halfwidth_pp=float(100 * upper[-1, -1]), same_level=same,
                # A strict chain is necessary for the full screen, regardless of the margin.
                global_screen_impossible_from_ordering=not bool(chain[1:-1, 1:-1, 1:-1].any()))


def _pair_probability(n, rates, margin):
    """Sum independent binomial masses, using O(n) memory and no simulated draws."""
    low, high = _bounds(n)
    x, y = (binom.pmf(np.arange(n + 1), n, p) for p in rates)
    rows, interior = [], []
    for i, px in enumerate(x):
        if px == 0:
            continue
        if margin is None:
            event = low[i] - high > 0
        else:
            event = (low[i] - high >= -margin) & (high[i] - low <= margin)
        rows.append(px * y[event].sum())
        if 0 < i < n:
            interior.append(px * y[1:-1][event[1:-1]].sum())
    # Tiny round-off near 1 is possible when summing the probability mass.
    raw = min(1., fsum(rows))
    return dict(interval_probability=raw, joint_nonsaturated_probability=min(raw, fsum(interior)))


def plan(order_rates, same_rates, margins_pp, sizes=DEFAULT_SIZES):
    """Rates are probabilities, candidate margins are in percentage points."""
    for rates in (order_rates, same_rates):
        if len(rates) != 2 or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in rates):
            raise ValueError("Provide two assumed probabilities in [0, 1] for each contrast")
    if (not margins_pp or any(type(m) not in (int, float) or not 0 < m < 100 for m in margins_pp)
            or len(set(margins_pp)) != len(margins_pp)):
        raise ValueError("Use distinct candidate margins strictly between 0 and 100 percentage points")
    if (not sizes or any(type(n) is not int or n < 1 for n in sizes)
            or len(set(sizes)) != len(sizes)):
        raise ValueError("Sample sizes must be distinct positive integers")
    rows = []
    for n in sizes:
        for pp in (None, *margins_pp):
            rates = order_rates if pp is None else same_rates
            event = "ordered" if pp is None else "within_margin"
            margin = None if pp is None else pp / 100
            rows.append(dict(event=event, n_per_cell=n, p_first=rates[0], p_second=rates[1],
                             margin_pp=pp, **_pair_probability(n, rates, margin)))
    return dict(kind="hypothetical_design_only", physics_executed=False, observed_episodes=0,
                cells=CELLS, family_confidence=.95, per_cell_confidence=CONFIDENCE,
                interval="Clopper-Pearson", scipy=scipy.__version__, numpy=np.__version__,
                assumption="independent binomial counts for one pair, iid trials within each cell",
                global_power=None, ten=enumerate_ten(margins_pp), pair_probabilities=rows)


def _prob(value):
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid probability")
    if 0 < value < 1.e-4:
        return f"{value:.3e}"
    if .999999 < value < 1:
        return ">0.999999"
    return f"{value:.6f}"


def document(data):
    ten = data["ten"]
    lines = [
        "# X650 九任务样本规划", "",
        "**仅为设计计算，没有读取仿真成绩。** 两种方法各九项任务，共 18 个单元。"
        "每单元按 1 − 0.05 / 18 构造 Clopper–Pearson 区间，交叉相减得到至少 95% 同时覆盖的差值区间。",
        "", "## 每项十次可以判出什么", "",
        f"每个任务有 0 至 10 共 11 种成功数。两项共有 121 种计数组合，其中"
        f"{ten['adjacent']['passing']} 个支持前级成功率更高，{ten['reversed']['passing']} 个支持倒置，"
        f"{ten['inconclusive']['passing']} 个无法判定。两项全成时差值区间仍为"
        f" ±{ten['two_perfect_halfwidth_pp']:.2f} 个百分点。", "",
        "下表逐一枚举同一方法的计数组合，未给组合赋概率。"
        "排除饱和指涉及的每项都至少一次成功、一次失败。", "",
        "| 要求 | 候选容差（百分点） | 全部组合 | 满足要求 | 排除饱和后组合 | 排除饱和后满足 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(label, counts, margin="—"):
        lines.append(f"| {label} | {margin} | {counts['total_vectors']} | {counts['passing']} | "
                     f"{counts['nonsaturated_vectors']} | {counts['passing_nonsaturated']} |")

    row("前级高于后级", ten["adjacent"])
    row("L1 高于 L2 且 L2 高于 L3", ten["both_adjacent"])
    for item in ten["same_level"]:
        row("同级两地差值区间在界内", item["pair"], f"±{item['margin_pp']:g}")
        row("同级三地两两均在界内", item["three_sites"], f"±{item['margin_pp']:g}")
    if ten["global_screen_impossible_from_ordering"]:
        lines += ["", "十次时仅前级全成、后级全败支持严格递进。中间等级不能同时全成和全败。"
                  "整体筛查还排除饱和单元，因此任何候选容差下都无法通过。"]
    lines += [
        "", "## 两项任务的检出概率", "",
        "表中 p₁、p₂ 为假设整单成功率，n 是每种方法每个任务的独立回合数。假设各项内独立同分布，"
        "两项计数也独立。递进要求前项减后项的区间下界大于零，同级要求整个区间在候选容差内。",
        "", "两列概率都以所有抽样结果为分母。后一列额外要求两项都未饱和。"
        "共用种子可能引入相关性。不能乘各行概率推算全局通过率。", "",
        "| 单对要求 | n | p₁ | p₂ | 候选容差（百分点） | 区间满足 | 区间满足且双方未饱和 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in data["pair_probabilities"]:
        label = "递进" if item["event"] == "ordered" else "同级"
        margin = "—" if item["margin_pp"] is None else f"±{item['margin_pp']:g}"
        lines.append(f"| {label} | {item['n_per_cell']} | {item['p_first']:g} | {item['p_second']:g} | "
                     f"{margin} | {_prob(item['interval_probability'])} | "
                     f"{_prob(item['joint_nonsaturated_probability'])} |")
    lines += ["", "概率按二项分布求和，极小尾部受浮点精度限制。容差只用于比较方案。"
              "正式研究需先确定实际可接受差距、检出目标和相关结构，再选择样本量。"
              "v2 配对入口每批接收十个种子。独立批次可用 x650_pool_difficulty.py 汇总，其他规模为规划值。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--order-rates", type=float, nargs=2, required=True, metavar=("EARLIER", "LATER"))
    parser.add_argument("--same-rates", type=float, nargs=2, required=True, metavar=("FIRST", "SECOND"))
    parser.add_argument("--margin-pp", type=float, nargs="+", required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    args = parser.parse_args(argv)
    try:
        data = plan(args.order_rates, args.same_rates, args.margin_pp, args.sizes)
        report = document(data)
        encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        dest = args.output
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "report.md").write_text(report, encoding="utf-8")
        (dest / "planning.json").write_text(encoded + "\n", encoding="utf-8")
        rows = data["pair_probabilities"]
        with (dest / "pairs.tsv").open("w", encoding="utf-8-sig", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0].keys(), delimiter="\t")
            out.writeheader()
            out.writerows(rows)
        print(dest / "report.md")
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
