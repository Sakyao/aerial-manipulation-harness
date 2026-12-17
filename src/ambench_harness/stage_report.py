"""Summarize stage evidence from recorded evaluation outputs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


LABELS = {
    "planning": "VLM 任务理解与 Skill 选择",
    "search_object": "目标换视角",
    "search_destination": "目的地换视角",
    "recover_object": "目标重新定位",
    "recover_destination": "目的地重新定位",
    "detection": "目标检测",
    "segmentation": "目标分割",
    "localization_3d": "RGB-D 三维定位",
    "operation_points": "操作点候选生成",
    "operation_point_selection": "操作点选取",
    "grasp_candidates": "抓姿候选生成",
    "grasp_selection": "抓姿选取",
    "grasp_approach": "抓取接近",
    "grasp_execution": "抓取执行",
    "grip_check": "夹宽核验",
    "extract": "摘取与持物撤离",
    "destination": "目的地定位",
    "destination_detection": "目的地检测",
    "destination_segmentation": "目的地分割",
    "destination_localization_3d": "目的地三维定位",
    "place": "搬运与释放",
    "post_release_retreat": "释放后撤离",
    "guide": "导轨定位",
    "contact": "接触",
    "push_along": "沿导轨推动",
    "official": "基准整任务判分",
}
PHASES = {
    "建图与搜索": ("search_object", "search_destination"),
    "识别、分割与三维定位": ("detection", "segmentation", "localization_3d", "guide", "destination",
                           "destination_detection", "destination_segmentation", "destination_localization_3d"),
    "导航、抵近与对齐": ("grasp_approach", "post_release_retreat"),
    "抓取或接触操作": ("operation_points", "operation_point_selection", "grasp_candidates",
                       "grasp_selection", "grasp_execution", "extract", "place", "contact", "push_along"),
    "核验与恢复": ("recover_object", "recover_destination", "grip_check"),
}
PHASE_LABELS = {stage: phase for phase, stages in PHASES.items() for stage in stages}

STATUS = {
    "ok": "产出或完成",
    "failed": "失败",
    "not_reached": "未到达",
    "not_applicable": "流程未启用",
    "unknown": "证据不足",
}


def row(stage, state, **evidence):
    return {"stage": stage, "state": state, **evidence}


def _json_lines(filename):
    with filename.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _annotation(run_dir, native, path):
    if not path:
        return None, None
    overlay = native / path
    relative = overlay.relative_to(run_dir).as_posix()
    try:
        data = json.loads(overlay.with_name("frame.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = None
    return data, relative if overlay.is_file() else None


def _event_row(stage, event):
    if event is None:
        return row(stage, "not_reached")
    outcome = event["outcome"]
    if outcome in ("ok", "official_episode_succeeded"):
        state = "ok"
    elif outcome == "episode_ended":
        state = "unknown"
    else:
        state = "failed"
    return row(stage, state, outcome=outcome, backend=event.get("backend"),
               sim_s=event.get("sim_seconds"), wall_s=event.get("duration_s"))


def _visual_rows(run_dir, native, event, segmenter):
    if event is None:
        return [row(stage, "not_reached") for stage in ("detection", "segmentation", "localization_3d")]
    attempts = []
    proposals = event.get("proposals", {})
    for camera, source in proposals.items():
        frame, overlay = _annotation(run_dir, native, source.get("visualization"))
        attempts.append({"camera": camera, "boxes": len(source.get("boxes", [])), "frame": frame,
                         "overlay": overlay, "wall_s": source.get("detection_seconds"),
                         "segmentation_error": source.get("segmentation_error")})
    count = sum(attempt["boxes"] for attempt in attempts)
    detector_times = [attempt["wall_s"] for attempt in attempts if attempt["wall_s"] is not None]
    detected = row("detection", "ok" if count else "failed", boxes=count,
                   wall_s=sum(detector_times) if detector_times else None,
                   cameras=[a["camera"] for a in attempts], backend=event.get("backend"),
                   artifacts=[a["overlay"] for a in attempts if a["overlay"]])
    measured_masks = [len(a["frame"].get("masks", {})) for a in attempts if a["frame"] is not None]
    mask_counts = [source["mask_count"] for source in proposals.values() if "mask_count" in source]
    if mask_counts:
        measured_masks = mask_counts
    selected_mask = any(source.get("selected_mask") for source in proposals.values()) or any(
        a["frame"].get("selected_mask") for a in attempts if a["frame"] is not None
    )
    segmentation_times = [source["segmentation_seconds"] for source in proposals.values()
                          if source.get("segmentation_seconds") is not None]
    projection_times = [source["projection_seconds"] for source in proposals.values()
                        if source.get("projection_seconds") is not None]
    if segmenter == "none":
        mask_state = "not_applicable"
    elif count == 0:
        mask_state = "not_reached"
    elif any(measured_masks):
        mask_state = "ok"
    elif any(a["segmentation_error"] for a in attempts):
        mask_state = "failed"
    else:
        mask_state = "unknown"
    segmented = row("segmentation", mask_state, masks=sum(measured_masks) if measured_masks else None,
                    selected_mask=selected_mask, backend=segmenter,
                    wall_s=sum(segmentation_times) if segmentation_times else None)
    geometry = _event_row("localization_3d", event) if count else row("localization_3d", "not_reached")
    geometry.update(point_m=event.get("point_m"), selected_box=event.get("box"), camera=event.get("camera"),
                    locate_wall_s=event.get("duration_s"), wall_s=sum(projection_times) if projection_times else None)
    return [detected, segmented, geometry]


def _grasp_rows(run_dir, native, event):
    if event is None:
        return [row(stage, "not_reached") for stage in
                ("grasp_candidates", "grasp_selection", "grasp_approach", "grasp_execution")]
    traces = sorted((native / "grasp_trace").glob("*/grasps.csv"))
    total = 0
    for trace in traces:
        with trace.open(encoding="utf-8") as source:
            total += sum(bool(line.strip()) for line in source)
    detail = event.get("detail")
    diagnostics = event.get("diagnostics", {})
    total = diagnostics.get("candidate_count", total if traces else None)
    unavailable = event["outcome"] == "tool_unavailable"
    if total is not None:
        candidate_state = "ok" if total else "failed"
    elif detail == "no_target_depth":
        candidate_state = "not_reached"
    elif detail == "gpd_inference_timeout":
        candidate_state = "failed"
    else:
        candidate_state = "unknown"

    picked = event["outcome"] in ("ok", "motion_unreached", "grasp_unconfirmed",
                                  "official_episode_succeeded", "episode_ended")
    selection = "ok" if picked else "unknown"
    if unavailable:
        selection = "failed" if total else "not_reached" if candidate_state != "unknown" else "unknown"
    chosen = row("grasp_selection", selection, evidence="waypoints_issued" if picked else detail,
                 selected_grasp=diagnostics.get("selected_grasp"))
    executed = _event_row("grasp_execution", event) if picked else row("grasp_execution", "not_reached")
    executed.update(error_m=event.get("error_m"), angle_rad=event.get("angle_rad"),
                    planned_waypoints=len(event["planned_waypoints"]) if "planned_waypoints" in event else None,
                    completed_waypoints=event.get("completed_waypoints"))
    if picked and all(event.get(field) is not None for field in ("duration_s", "blocked_start_s", "blocked_end_s")):
        executed["wall_s"] = max(0., event["duration_s"] - (event["blocked_end_s"] - event["blocked_start_s"]))
    approaching = row("grasp_approach", "unknown" if picked else "not_reached")
    preclose = diagnostics.get("preclose_waypoints")
    if picked and preclose is not None and event.get("completed_waypoints") is not None:
        completed = min(event["completed_waypoints"], preclose)
        reached = completed == preclose
        state = "ok" if reached else executed["state"]
        approaching = row("grasp_approach", state, completed_waypoints=completed, planned_waypoints=preclose,
                          outcome=event["outcome"] if not reached else None,
                          error_m=event.get("error_m") if not reached else None)
        if not reached:
            executed = row("grasp_execution", "not_reached")
    candidates = row("grasp_candidates", candidate_state, backend=event.get("backend"), candidates=total,
                     wall_s=diagnostics.get("candidate_generation_wall_s"),
                     target_depth_samples=diagnostics.get("target_depth_samples"),
                     artifacts=[p.relative_to(run_dir).as_posix() for p in traces])
    return [candidates, chosen, approaching, executed]


def _operation_point_rows(event, *, direct_pose=False):
    stages = ("operation_points", "operation_point_selection")
    if direct_pose:
        return [row(stage, "not_applicable", evidence="直接生成抓姿") for stage in stages]
    if event is None:
        return [row(stage, "not_reached") for stage in stages]
    point = event.get("diagnostics", {}).get("selected_operation_point")
    if point is not None:
        return [row("operation_points", "not_applicable", evidence="使用单个测得的几何参考点"),
                row("operation_point_selection", "ok", **point)]
    return [row(stage, "unknown") for stage in stages]


def _retreat_row(event, detach, *, stage="extract"):
    if not detach:
        return row(stage, "not_applicable", evidence="detach=false")
    result = _event_row(stage, event)
    if event and "withdrawal" in event:
        withdrawal = event["withdrawal"]
        result.update(withdrawal_summary={k: v for k, v in withdrawal.items() if k != "samples"},
                      samples=len(withdrawal["samples"]), artifacts=["tool_events.jsonl"])
    return result


def _search_rows(events, name, method, localization):
    if not method or method == "none":
        return [row(f"search_{name}", "not_applicable"), row(f"recover_{name}", "not_applicable")]
    locates = [event for event in events if event.get("kind") == "tool" and event.get("tool") == "locate"
               and event["args"].get("name") == name]
    search = [event for event in events if event.get("kind") == "tool" and event.get("tool") == "search"
              and event["args"].get("name") == name]
    if not search and not any(e.get("recovery_enabled") for e in locates):
        state = "not_applicable" if localization else "not_reached"
        return [row(f"search_{name}", state), row(f"recover_{name}", state)]
    moves = [e for e in search if e["args"].get("viewpoint")]
    reached = sum(e["outcome"] == "ok" for e in moves)
    recovered = localization is not None and localization["outcome"] == "ok"
    outcome = search[-1]["outcome"] if search else "episode_ended"
    move_state = "ok" if reached else "unknown" if outcome == "episode_ended" else "failed"
    recovery_state = "ok" if recovered else "failed" if outcome in ("search_exhausted", "search_unavailable") else "unknown"
    history = [{"viewpoint": e["args"]["viewpoint"], "outcome": e["outcome"],
                "selector": e.get("diagnostics", {}).get("selector"), "sim_s": e.get("sim_seconds"),
                "angle_rad": e.get("angle_rad")} for e in moves]
    return [
        row(f"search_{name}", move_state, backend=method, search_moves=len(moves), reached_views=reached,
            outcome=outcome, wall_s=sum(e.get("duration_s", 0.) for e in search) if search else None,
            viewpoints=history),
        row(f"recover_{name}", recovery_state, relocalization_attempts=max(0, len(locates) - 1),
            initial_locate_outcome=locates[0]["outcome"] if locates else None,
            attempts=[{"outcome": e["outcome"], "sim_s": e.get("sim_seconds"),
                       "wall_s": e.get("duration_s"),
                       "box_count": sum(len(p.get("boxes", [])) for p in e.get("proposals", {}).values())}
                      for e in locates],
            sim_s=localization.get("sim_seconds") if recovered else None,
            evidence="检测与三维定位产出有效候选" if recovered else None),
    ]


def _per_episode(run_dir, episode, events, methods, *, air_vla):
    native = run_dir / "episodes" / episode["task"] / str(episode["seed"]) / "native"
    plan = next((e for e in events if e.get("kind") == "transition" and e.get("stage") == "select_skill"), None)
    infer = next((e for e in events if e.get("kind") == "vlm" and e.get("stage") == "select_skill"), None)
    planning = _event_row("planning", plan or infer)
    if plan is None and infer and infer["outcome"] == "ok":
        planning["state"] = "unknown"
    if infer:
        planning.update(wall_s=infer.get("duration_s"), backend=infer.get("model"))
    args = (plan or {}).get("args", {})
    skill = (plan or {}).get("skill") or episode.get("skill")
    tools = {(e.get("tool"), e.get("args", {}).get("name")): e for e in events if e.get("kind") == "tool"}
    policy = episode.get("policy", "harness")
    stages = [planning] if policy == "harness" else [
        row("planning", "not_applicable", evidence=f"{policy} 直接生成动作")]
    if skill:
        stages.extend(_visual_rows(run_dir, native, tools.get(("locate", "object")), methods.get("segmentation")))
    if skill == "acquire_and_place":
        stages.extend(_search_rows(events, "object", methods.get("search"), tools.get(("locate", "object"))))
        grasp = tools.get(("grasp", None))
        stages.extend(_operation_point_rows(grasp, direct_pose=methods.get("grasp_pose") in ("gpd", "gpd_amg", "ggcnn", "geometry")))
        stages.extend(_grasp_rows(run_dir, native, grasp))
        grip = row("grip_check", "not_reached")
        if grasp and grasp.get("jaw_width_m") is not None:
            grip = _event_row("grip_check", grasp)
            grip.update(jaw_width_m=grasp["jaw_width_m"], wall_s=None)
        stages.append(grip)
        stages.append(_retreat_row(tools.get(("extract", None)), args.get("detach") is True))
        destination = tools.get(("locate", "destination"))
        stages.extend(_search_rows(events, "destination", methods.get("search"), destination))
        stages.extend({**stage, "stage": f"destination_{stage['stage']}"}
                      for stage in _visual_rows(run_dir, native, destination, methods.get("segmentation")))
        stages.extend((_event_row("destination", destination),
                       _event_row("place", tools.get(("place", None)))))
        if air_vla:
            stages.append(_retreat_row(tools.get(("retreat", None)), True, stage="post_release_retreat"))
        elif methods.get("place", "native") == "native":
            stages.append(row("post_release_retreat", "not_applicable", evidence="原生 place 在释放后结束"))
    elif skill == "contact_manipulation":
        contact = tools.get(("contact", None))
        stages.extend(_operation_point_rows(contact))
        stages.append(_event_row("guide", tools.get(("locate", "guide"))) if args.get("motion") == "slide"
                      else row("guide", "not_applicable"))
        stages.append(_event_row("contact", contact))
        if args.get("motion") == "slide":
            stages.append(_event_row("push_along", tools.get(("push_along", None))))
    official_state = "unknown" if episode["status"] == "infra_error" else "ok" if episode["success"] else "failed"
    stages.append(row("official", official_state, outcome=episode.get("reason"),
                      subtasks=episode.get("official_subtasks", {})))
    for item in stages:
        item["phase"] = PHASE_LABELS.get(item["stage"])
    return {"task": episode["task"], "seed": episode["seed"], "skill": skill, "policy": policy,
            "benchmark": episode.get("benchmark", "ambench"), "seed_semantics": episode.get("seed_semantics"),
            "status": episode["status"], "stages": stages}


def _details(item):
    details = []
    for key, name in (("backend", "方法"), ("outcome", "结果"), ("evidence", "依据"), ("boxes", "候选框"),
                      ("masks", "掩码"), ("candidates", "候选抓姿"), ("camera", "相机")):
        if item.get(key) is not None:
            details.append(f"{name} `{item[key]}`")
    for key, name in (("wall_s", "耗时"), ("locate_wall_s", "定位总耗时"),
                      ("sim_s", "仿真时刻"), ("error_m", "末端位置误差")):
        if item.get(key) is not None:
            unit = "m" if key == "error_m" else "s"
            details.append(f"{name} {item[key]:.3f} {unit}")
    if item.get("search_moves") is not None:
        details.append(f"到位 {item['reached_views']}/{item['search_moves']} 次")
        details.extend(f"{view['viewpoint']}（{view['outcome']}）" for view in item["viewpoints"])
    if item.get("relocalization_attempts") is not None:
        details.append(f"重新定位 {item['relocalization_attempts']} 次")
    if item.get("jaw_width_m") is not None:
        details.append(f"实测夹宽 {1000 * item['jaw_width_m']:.1f} mm")
    if item.get("selected_box") is not None:
        details.append(f"框 `{item['selected_box']}`")
    if item.get("point_m") is not None:
        point = ", ".join(f"{value:.3f}" for value in item["point_m"])
        details.append(f"三维点 `[{point}] m`")
    if point := item.get("point_local_m"):
        details.append("参考点 `[" + ", ".join(f"{value:.3f}" for value in point) + "] m`")
    if grasp := item.get("selected_grasp"):
        details.append(f"候选第 {grasp['detector_rank']} 名，分数 {grasp['score']:.3f}，"
                       f"预测夹宽 {grasp['predicted_width_m']:.3f} m")
    if item.get("completed_waypoints") is not None:
        details.append(f"完成路点 {item['completed_waypoints']}/{item['planned_waypoints']}")
    if withdrawal := item.get("withdrawal_summary"):
        reached = "到位" if withdrawal["goal_reached"] else "未到位"
        details.append(f"{reached}，实测路长 {withdrawal['measured_path_length_m']:.3f} m，"
                       f"仿真用时 {withdrawal['sim_duration_s']:.3f} s，{item['samples']} 个采样点")
    for path in item.get("artifacts", []):
        details.append(f"[记录]({path})")
    if item.get("subtasks"):
        details.extend(f"`{key}` {'通过' if result else '失败'}" for key, result in item["subtasks"].items())
    return " · ".join(details).replace("|", "\\|") or "—"


def write_stage_report(run_dir):
    config = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    episodes = _json_lines(run_dir / "episodes.jsonl")
    grouped = {}
    for event in _json_lines(run_dir / "tool_events.jsonl"):
        grouped.setdefault((event["task"], event["seed"]), []).append(event)
    methods = dict(config["config"].get("methods", {}))
    # Existing run artifacts can still be summarized. These fields are never parsed as launch options.
    methods.setdefault("segmentation", methods.get("segment"))
    methods.setdefault("grasp_pose", methods.get("grasp"))
    air_vla = config.get("benchmark") == "air-vla" or "air_vla" in config
    results = [_per_episode(run_dir, e, grouped.get((e["task"], e["seed"]), []), methods, air_vla=air_vla)
               for e in episodes]
    benchmark = "AIR-VLA" if air_vla else "AM-Bench"
    lines = [f"# {benchmark} 分阶段评测", "",
             "五个主阶段用于汇总工具执行证据。检测框、掩码和抓姿产出记录工具输出。"
             "目标身份、分割质量和抓姿质量需参照标注或执行结果。整任务结果采用基准判分。", "",
             "建图与搜索目前记录取放流程中定位失败触发的局部换视角。视角到位和获得三维候选分别记录。"
             "候选是否对应正确目标需要独立核验。", "",
             "| 主阶段 | 指标 | 产出或完成 | 失败 | 未到达 | 流程未启用 | 证据不足 | 耗时 P50（秒） |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    resources = config.get("resources")
    if resources:
        cameras = "、".join(resources["rgb_cameras"]) if resources["rgb_cameras"] else "由检查点决定"
        source = {"sensor": "仿真传感器", "estimated": "RGB 估计", "none": "无"}[resources["depth_source"]]
        lines[2:2] = [f"策略相机 **{cameras}**，深度来源 **{source}**。权重和工具资源见 `manifest.json`。", ""]
    summaries = []
    ordered_stages = ["planning", *(stage for group in PHASES.values() for stage in group), "official"]
    for stage in ordered_stages:
        label = LABELS[stage]
        records = [r for episode in results for r in episode["stages"] if r["stage"] == stage]
        if not records:
            continue
        counts = Counter(r["state"] for r in records)
        durations = [r["wall_s"] for r in records if r.get("wall_s") is not None]
        p50 = median(durations) if durations else None
        cells = " | ".join(str(counts[state]) for state in STATUS)
        lines.append(f"| {PHASE_LABELS.get(stage, '—')} | {label} | {cells} | {f'{p50:.3f}' if p50 is not None else '—'} |")
        summaries.append({"stage": stage, "phase": PHASE_LABELS.get(stage), "counts": {state: counts[state] for state in STATUS}, "wall_p50_s": p50})
    if not results:
        lines.extend(("", "当前目录还没有已运行回合。"))
    for episode in results:
        trial = "repeat" if episode.get("seed_semantics") == "replicate_id_fixed_scene" else "seed"
        lines.extend(("", f"## {episode['task']} · {trial} {episode['seed']}", "",
                      "| 阶段 | 状态 | 证据 |", "| --- | --- | --- |"))
        for item in episode["stages"]:
            lines.append(f"| {LABELS[item['stage']]} | {STATUS[item['state']]} | {_details(item)} |")
    markdown = run_dir / "stage_dashboard.md"
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "stage_results.json").write_text(
        json.dumps({"stages": summaries, "episodes": results}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return markdown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(write_stage_report(args.run_dir.resolve()))


if __name__ == "__main__":
    main()
