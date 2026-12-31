"""Inspect the nine native layouts and compare verified, full-episode outcomes.

Runs of the same seed are for repeatability only. A seed is a block across methods,
not a reason to assume that two different jobs have independent difficulty.
"""
from collections import Counter
from itertools import combinations
import json
from math import isfinite

from scipy.stats import binomtest

from ..unified import missions


def _key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def inspect_design(seeds):
    """Read the production case builder without spawning a simulator."""
    cases = missions.suite(dict(mission="work_order", jobs=list(missions.JOBS), seeds=list(seeds)))
    by_job = {j: [c for c in cases if c["job"] == j] for j in missions.JOBS}
    result = {}
    for j, group in by_job.items():
        def distinct(*fields):
            return len({_key([c.get(k) for k in fields]) for c in group})

        counts = {len(c.get("assembly_steps", c.get("targets", [c["target"]]))) for c in group}
        if len(counts) != 1:
            raise ValueError(f"Inconsistent target counts in {j}")
        n = counts.pop()
        result[j] = dict(cases=len(group), targets_per_episode=n, layouts=distinct("layout"),
                         approach_offsets=distinct("tool_offset_m"),
                         starts=distinct("layout", "tool_offset_m", "initial_open_m"),
                         target_poses={name: len({_key(c["layout"][name]) for c in group})
                                       for name in group[0]["layout"]})
    paired = {}
    for left, right in (("K2", "K3"), ("A2", "A3")):
        paired[left + "_" + right] = all(
            all(a[k] == b[k] for k in ("seed", "layout", "target", "tool_offset_m"))
            for a, b in zip(by_job[left], by_job[right]))
    return dict(source="V5 native pin, design only, no physics", seeds=list(seeds), jobs=result,
                paired_geometry_and_first_approach=paired,
                k3_initial_open_mm=dict(Counter(round(c["initial_open_m"]*1000) for c in by_job["K3"])),
                planned_episodes_per_method=len(cases),
                planned_grasps_per_method=sum(r["targets_per_episode"]*r["cases"] for r in result.values()))


def compare_rates(samples, *, methods, seeds, margin=None):
    """Screen already audited episodes, without inferring equivalence from a tie.

    samples[(method, job)] maps seed to one Boolean TSR outcome. Simultaneous
    exact intervals on proportions also cover derived differences by subtraction.
    This is conditional on independent draws within each cell. A margin must have
    been set before looking at formal data. This function cannot certify that.
    """
    methods, seeds = tuple(methods), tuple(seeds)
    if (not methods or len(set(methods)) != len(methods) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or s < 0 for s in seeds)):
        raise ValueError("Expected distinct methods and unique non-negative seeds")
    if margin is not None and (not isfinite(margin) or not 0 < margin < 1):
        raise ValueError("Equivalence margin must be in (0,1)")
    cells = [(m, j) for m in methods for j in missions.JOBS]
    if samples.keys() - set(cells):
        raise ValueError("Unexpected method or task")
    confidence = 1 - .05/len(cells)
    rates, absent, saturated = {}, [], []
    for m, j in cells:
        if (m, j) not in samples:
            absent.append([m, j])
            continue
        rows = samples[m, j]
        if set(rows) != set(seeds) or any(type(v) is not bool for v in rows.values()):
            raise ValueError(f"{m}/{j} needs one Boolean outcome per seed")
        k, n = sum(rows.values()), len(rows)
        lo, hi = binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
        rates.setdefault(m, {})[j] = dict(success=k, trials=n, tsr=k/n, interval=[float(lo), float(hi)])
        if k in (0, n):
            saturated.append([m, j])

    contrasts = []
    for m in methods:
        def contrast(a, b, kind):
            summary = rates.get(m, {})
            if a not in summary or b not in summary:
                return dict(method=m, pair=[a, b], kind=kind, status="missing")
            x, y = summary[a], summary[b]
            low = x["interval"][0]-y["interval"][1]
            high = x["interval"][1]-y["interval"][0]
            status = "inconclusive"
            if kind == "easier_minus_harder":
                if low > 0:
                    status = "ordered"
                elif high < 0:
                    status = "reversed"
            elif margin is None:
                status = "no_margin"
            elif low > margin or high < -margin:
                status = "outside_margin"
            elif low >= -margin and high <= margin:
                status = "within_margin"
            return dict(method=m, pair=[a, b], kind=kind, delta=x["tsr"]-y["tsr"],
                        interval=[low, high], status=status)

        for level in "123":
            contrasts.extend(contrast(a+level, b+level, "same_level") for a, b in combinations("KAI", 2))
        for zone in "KAI":
            contrasts.extend(contrast(zone+a, zone+b, "easier_minus_harder") for a, b in ("12", "23"))
    return dict(methods=methods, per_cell_confidence=confidence, family_confidence=.95, margin=margin,
                rates=rates, missing=absent, floor_or_ceiling=saturated, contrasts=contrasts,
                statistical_screen_passed=not absent and not saturated and len(methods) >= 2 and all(
                    c["status"] in ("ordered", "within_margin") for c in contrasts))
