"""Aggregate official episode outcomes and build a standalone evaluation dashboard."""

from __future__ import annotations

import csv
import html
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


_STATUSES = ("success", "timeout", "policy_failed", "infra_error")
_TIMING_FIELDS = ("startup_seconds", "sim_seconds", "wall_seconds")
_CSV_FIELDS = (
    "benchmark", "policy", "task", "env_id", "seed", "seed_semantics", "success_protocol", "status", "success", "official_subtasks",
    *_TIMING_FIELDS, "vlm_calls", "tool_calls", "vlm_input_tokens",
    "vlm_output_tokens", "vlm_calls_missing_tokens", "blocked_union_seconds",
    "last_reported_stage", "reason", "error",
)


def _measurement(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _percentile(ordered: list[float], fraction: float) -> float | None:
    if not ordered:
        return None
    rank = fraction * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def _timing(values: list[float | None]) -> dict:
    ordered = sorted(value for value in values if value is not None)
    return {
        "samples": len(ordered),
        "missing": len(values) - len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
    }


def _total(values: list[float | None]) -> dict:
    measured = [value for value in values if value is not None]
    return {
        "total": sum(measured) if measured else None,
        "samples": len(measured),
        "missing": len(values) - len(measured),
    }


def _blocking(events: list[dict]) -> tuple[float | None, list[float | None]]:
    """Combine only intervals on the shared episode clock, with known coverage."""
    intervals = []
    durations = []
    complete = bool(events)
    for event in events:
        start = _measurement(event.get("blocked_start_s"))
        end = _measurement(event.get("blocked_end_s"))
        duration = _measurement(event.get("blocked_s"))
        if start is not None and end is not None and start <= end:
            intervals.append((start, end))
            duration = end - start
        elif duration != 0:
            complete = False
        durations.append(duration)

    if not complete:
        return None, durations

    total = 0.0
    last_end = 0.0
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, last_end))
        last_end = max(last_end, end)
    return total, durations


def _episode_row(episode: dict) -> dict:
    events = episode.get("events", [])
    calls = [event for event in events if event.get("kind") == "vlm"]
    tools = [event for event in events if event.get("kind") == "tool"]
    blocked_union, blocked_durations = _blocking(calls + tools)
    inputs = [_measurement(call.get("input_tokens")) for call in calls]
    outputs = [_measurement(call.get("output_tokens")) for call in calls]
    return {
        "benchmark": episode.get("benchmark", "ambench"),
        "policy": episode.get("policy", "harness"),
        "task": episode["task"],
        "env_id": episode.get("env_id"),
        "seed": episode.get("seed"),
        "seed_semantics": episode.get("seed_semantics", "simulation_seed"),
        "success_protocol": episode.get("success_protocol"),
        "status": episode["status"],
        "success": episode["success"],
        "official_subtasks": episode.get("official_subtasks", {}),
        **{field: _measurement(episode.get(field)) for field in _TIMING_FIELDS},
        "vlm_calls": len(calls),
        "tool_calls": len(tools),
        "vlm_input_tokens": _total(inputs)["total"],
        "vlm_output_tokens": _total(outputs)["total"],
        "vlm_calls_missing_tokens": sum(
            input_tokens is None or output_tokens is None
            for input_tokens, output_tokens in zip(inputs, outputs)
        ),
        "blocked_union_seconds": blocked_union,
        "last_reported_stage": next(
            (str(event["stage"]) for event in reversed(events) if event.get("stage") is not None),
            None,
        ),
        "reason": episode.get("reason"),
        "error": episode.get("error"),
        "_inputs": inputs,
        "_outputs": outputs,
        "_costs": [_measurement(call.get("cost_usd")) for call in calls],
        "_blocked_durations": blocked_durations,
        "_vlm_events": calls,
        "_tool_events": tools,
    }


def _episode_summary(rows: list[dict]) -> dict:
    status_counts = Counter(row["status"] for row in rows)
    attempts = len(rows)
    scored = attempts - status_counts["infra_error"]
    successes = sum(row["success"] is True for row in rows if row["status"] != "infra_error")
    subtask_counts = defaultdict(Counter)
    for row in rows:
        if row["status"] == "infra_error":
            continue
        for subtask, passed in row["official_subtasks"].items():
            subtask_counts[subtask][passed] += 1

    vlm_events = [event for row in rows for event in row["_vlm_events"]]
    tool_events = [event for row in rows for event in row["_tool_events"]]
    return {
        "attempts": attempts,
        "scored_episodes": scored,
        "infra_errors": status_counts["infra_error"],
        "successes": successes,
        "success_rate": successes / scored if scored else None,
        "success_per_attempt": successes / attempts if attempts else None,
        "status_counts": {status: status_counts[status] for status in _STATUSES},
        "official_subtasks": {
            name: {"passed": outcomes[True], "reported": sum(outcomes.values())}
            for name, outcomes in sorted(subtask_counts.items())
        },
        "timing": {
            **{field: _timing([row[field] for row in rows]) for field in _TIMING_FIELDS},
            "blocked_union_seconds": _timing([row["blocked_union_seconds"] for row in rows]),
            "blocked_event_seconds": _timing([value for row in rows for value in row["_blocked_durations"]]),
        },
        "vlm": {
            "calls": len(vlm_events),
            "latency_seconds": _timing([_measurement(event.get("duration_s")) for event in vlm_events]),
            "input_tokens": _total([value for row in rows for value in row["_inputs"]]),
            "output_tokens": _total([value for row in rows for value in row["_outputs"]]),
            "calls_missing_tokens": sum(row["vlm_calls_missing_tokens"] for row in rows),
            "reported_cost_usd": _total([value for row in rows for value in row["_costs"]]),
        },
        "tools": {
            "calls": len(tool_events),
            "latency_seconds": _timing([_measurement(event.get("duration_s")) for event in tool_events]),
        },
    }


def _tool_summary(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    attempted_episodes = Counter()
    successful_episodes = Counter()
    for row in rows:
        attempted, successful = set(), set()
        for event in row["_tool_events"]:
            key = (event.get("tool") or "unreported", event.get("backend") or "unreported")
            grouped[key].append(event)
            attempted.add(key)
            if event.get("outcome") == "ok":
                successful.add(key)
        attempted_episodes.update(attempted)
        successful_episodes.update(successful)
    return [
        {
            "tool": tool,
            "backend": backend,
            "attempted_episodes": attempted_episodes[(tool, backend)],
            "successful_tool_episodes": successful_episodes[(tool, backend)],
            "calls": len(events),
            "outcomes": dict(sorted(Counter(event.get("outcome") or "unreported" for event in events).items())),
            "latency_seconds": _timing([_measurement(event.get("duration_s")) for event in events]),
        }
        for (tool, backend), events in sorted(grouped.items())
    ]


def _csv(rows: list[dict]) -> str:
    content = io.StringIO(newline="")
    writer = csv.DictWriter(content, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for row in rows:
        csv_row = {key: row[key] for key in _CSV_FIELDS}
        csv_row["official_subtasks"] = json.dumps(row["official_subtasks"], ensure_ascii=False, sort_keys=True)
        writer.writerow(csv_row)
    return content.getvalue()


def _table(headers: tuple, rows: list[tuple]) -> str:
    def render_row(tag: str, cells: tuple) -> str:
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(cell))}</{tag}>" for cell in cells) + "</tr>"

    body = "".join(render_row("td", row) for row in rows)
    return f'<div class="scroll"><table><thead>{render_row("th", headers)}</thead><tbody>{body}</tbody></table></div>'


def _as_percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _value(value: object) -> str:
    if value is None:
        return "—"
    return f"{value:,.3f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def _dashboard(summary: dict, rows: list[dict]) -> str:
    overall = summary["overall"]
    manifest = summary["manifest"]
    benchmark = "AIR-VLA" if manifest.get("benchmark") == "air-vla" or "air_vla" in manifest else "AM-Bench"
    trial_label = "重复编号" if benchmark == "AIR-VLA" else "种子"
    outcome_rows = []
    tasks = [("所有任务", overall), *summary["by_task"].items()]
    for name, stats in tasks:
        outcome_rows.append((
            name, stats["successes"], stats["scored_episodes"], _as_percent(stats["success_rate"]),
            stats["attempts"], _as_percent(stats["success_per_attempt"]), stats["status_counts"]["timeout"],
            stats["status_counts"]["policy_failed"], stats["infra_errors"],
        ))
    subtasks = [
        (task, subtask, stats["passed"], stats["reported"])
        for task, group in summary["by_task"].items()
        for subtask, stats in group["official_subtasks"].items()
    ]
    timing_rows = []
    for name, stats in tasks:
        timing_stats = [
            ("启动", stats["timing"]["startup_seconds"]),
            ("仿真时长", stats["timing"]["sim_seconds"]),
            ("回合墙钟时长", stats["timing"]["wall_seconds"]),
            ("每回合阻塞区间并集", stats["timing"]["blocked_union_seconds"]),
            ("单次调用阻塞时长", stats["timing"]["blocked_event_seconds"]),
            ("VLM 单次调用", stats["vlm"]["latency_seconds"]),
            ("工具单次调用", stats["tools"]["latency_seconds"]),
        ]
        timing_rows.extend(
            (name, metric, _value(timing["p50"]), _value(timing["p95"]), timing["samples"], timing["missing"])
            for metric, timing in timing_stats
        )
    usage_rows = []
    for name, stats in tasks:
        vlm = stats["vlm"]
        usage_rows.append((
            name, vlm["calls"], stats["tools"]["calls"], _value(vlm["input_tokens"]["total"]),
            _value(vlm["output_tokens"]["total"]), vlm["calls_missing_tokens"],
            _value(vlm["reported_cost_usd"]["total"]), vlm["reported_cost_usd"]["samples"],
        ))
    tool_rows = [
        (tool["tool"], tool["backend"], tool["attempted_episodes"], tool["successful_tool_episodes"], tool["calls"],
         ", ".join(f"{outcome} {count}" for outcome, count in tool["outcomes"].items()),
         _value(tool["latency_seconds"]["p50"]), _value(tool["latency_seconds"]["p95"]), tool["latency_seconds"]["samples"])
        for tool in summary["by_tool"]
    ]
    failure_rows = [
        (failure["status"], _value(failure["last_reported_stage"]), _value(failure["reason"]), failure["episodes"])
        for failure in summary["failure_breakdown"]
    ]
    unsuccessful = [
        (row["task"], _value(row["seed"]), row["status"], _value(row["last_reported_stage"]), _value(row["reason"] or row["error"]))
        for row in rows if row["status"] != "success"
    ]
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{benchmark} 评测看板</title>
  <style>
    body {{ color: #17253b; background: #f5f7fa; margin: 0; font: 16px/1.6 system-ui, sans-serif; }}
    main {{ max-width: 1160px; padding: 28px 24px 48px; margin: auto; }}
    h1, h2, h3 {{ line-height: 1.3; margin: 0 0 14px; }}
    main > section {{ background: white; border: 1px solid #d9e1ed; border-radius: 12px; padding: 20px; margin: 18px 0; }}
    .scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #dde5ee; overflow-wrap: anywhere; }}
    th {{ background: #edf3fa; }}
    p {{ margin: 10px 0; }}
    a {{ color: #174b88; }}
    .downloads {{ display: flex; flex-wrap: wrap; gap: 18px; }}
  </style>
</head>
<body>
<main>
  <h1>{benchmark} 评测看板</h1>
  <p class="downloads"><a href="eval_summary.json">汇总 JSON</a><a href="episodes.csv">逐回合 CSV</a><a href="stage_dashboard.md">阶段记录</a></p>
  <section>
    <h2>任务结果</h2>
    <p>计分回合包括成功、超时和策略失败。基础设施异常单列，并计入总尝试数。</p>
    {_table(("任务", "成功", "计分回合", "计分通过率", "尝试", "每次尝试通过率", "超时", "策略失败", "基础设施异常"), outcome_rows)}
  </section>
  <section>
    <h2>官方子任务结果</h2>
    {_table(("任务", "子任务", "通过", "有记录的计分回合"), subtasks) if subtasks else "<p>当前汇总没有官方子任务记录。</p>"}
  </section>
  <section>
    <h2>耗时与阻塞</h2>
    <p>耗时单位为秒。回合阻塞按共享时钟上的区间合并，仅统计覆盖完整的回合。单次阻塞时长按调用报告。</p>
    {_table(("任务", "指标", "P50", "P95", "有记录", "缺失"), timing_rows)}
  </section>
  <section>
    <h2>调用、令牌与已报告成本</h2>
    <p>令牌和 USD 合计来自已报告的数据。成本样本数为有成本记录的调用数。</p>
    {_table(("任务", "VLM 调用", "工具调用", "输入令牌", "输出令牌", "缺少令牌的调用", "已报告 USD", "成本样本"), usage_rows)}
  </section>
  <section>
    <h2>工具与后端</h2>
    <p>完成该工具的回合数按工具返回成功去重。抓取工具以夹爪反馈为准，任务结果仍由官方判据给出。</p>
    {_table(("工具", "后端", "调用过的回合", "完成该工具的回合", "调用", "返回结果", "P50 秒", "P95 秒", "耗时样本"), tool_rows) if tool_rows else "<p>当前汇总没有工具调用记录。</p>"}
  </section>
  <section>
    <h2>失败与异常</h2>
    <p>末次记录阶段表示最近的有阶段标签的事件。</p>
    {_table(("状态", "末次记录阶段", "原因", "回合数"), failure_rows) if failure_rows else "<p>当前汇总没有失败或异常记录。</p>"}
    {f'<h3>逐回合记录</h3>{_table(("任务", trial_label, "状态", "末次记录阶段", "原因"), unsuccessful)}' if unsuccessful else ""}
  </section>
</main>
</body>
</html>
"""


def write_report(output_dir: Path, manifest: dict, episodes: list[dict]) -> dict:
    """Write dashboard artifacts and return the same summary stored as JSON."""
    rows = [_episode_row(episode) for episode in episodes]
    grouped = defaultdict(list)
    failures = Counter()
    for row in rows:
        grouped[row["task"]].append(row)
        if row["status"] != "success":
            failures[row["status"], row["last_reported_stage"] or "", row["reason"] or ""] += 1

    summary = {
        "manifest": manifest,
        "overall": _episode_summary(rows),
        "by_task": {task: _episode_summary(task_rows) for task, task_rows in sorted(grouped.items())},
        "by_tool": _tool_summary(rows),
        "failure_breakdown": [
            {"status": status, "last_reported_stage": stage or None, "reason": reason or None, "episodes": count}
            for (status, stage, reason), count in sorted(failures.items())
        ],
    }
    payloads = {
        "episodes.csv": _csv(rows),
        "dashboard.html": _dashboard(summary, rows),
        "eval_summary.json": json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        (output_dir / name).write_text(content, encoding="utf-8", newline="")
    return summary
