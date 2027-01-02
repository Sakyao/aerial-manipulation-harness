"""Regression checks on the tested code path, excluding scene setup and post-flight judges."""
import ast
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]/"src"/"ambench_harness"
PUBLIC = (
    "visual_harness", "visual_roles", "coupling_policy", "coupling_geometry", "coupling_motion",
    "horizontal_policy", "mission_policy", "tabletop_policy", "slide_tool", "point_object",
    "point_region", "surface_region", "cloud_grasp", "cloud_strips", "grasp_safety",
    "insertion", "mpc", "arc_native", "arc_nmpc", "wrist_geometry", "click_segment",
    "agent_tools", "arc_planning", "view_tools", "side_motion", "ros_control", "ros_wire",
    "ros_solver", "allocation", "fast_control", "flight", "stages/__init__",
    "stages/search", "stages/perception", "stages/navigation", "stages/operation", "stages/recovery",
)
FORBIDDEN = {
    "job", "job_id", "seed", "case", "task_id", "instance_id", "actor_poses", "actors",
    "nominal_pick", "order_for", "make_case", "station", "lamp_station_offset", "ground_truth",
    "old_lamp", "new_lamp", "inspection_lanes", "station_jitter", "episode_id", "oracle",
    "withdrawal_direction", "assembly_axis", "side_plan", "side_reach", "expert_view", "side_score",
} | {group+str(i) for group in "KAI" for i in range(1,4)}


def check(tree):
    identifiers = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.alias):
            identifiers.update(node.name.split("."))
        if isinstance(node, ast.ImportFrom) and node.module:
            identifiers.update(node.module.split("."))
        if isinstance(node, ast.Name):
            identifiers.add(node.id)
        if isinstance(node, ast.arg):
            identifiers.add(node.arg)
        if isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            identifiers.add(node.value)
            assert not re.search(r"\b[KAI][123]\b", node.value)
    assert not identifiers & FORBIDDEN


@pytest.mark.parametrize("name", PUBLIC)
def test_no_task_identifiers_or_expert_calls_in_decision_code(name):
    check(ast.parse((ROOT/"x650"/(name+".py")).read_text()))


@pytest.mark.parametrize("name", ["harness", "observation"])
def test_generic_agent_has_no_task_shortcuts(name):
    check(ast.parse((ROOT/"agent"/(name+".py")).read_text()))


def test_ros_messages_and_native_arc_adapter_exclude_scenario_identifiers():
    integrations = ROOT.parents[1]/"integrations"
    for name in ("lockstep", "planning"):
        check(ast.parse((integrations/"arc_x650"/"arc_x650"/(name+".py")).read_text()))
    source = (integrations/"arc_x650_planning"/"src"/"arc_local.cpp").read_text()
    assert not set(re.findall(r"\b\w+\b", source)) & FORBIDDEN


def test_query_policy_and_candidate_path_are_separate_from_expert_adapter():
    check(ast.parse((ROOT/"tools"/"backends"/"geometry_search.py").read_text()))
    adapter = ast.parse((ROOT/"x650"/"cloud_execution.py").read_text())
    functions = {"Pickup", "TopPolicy", "_select", "top", "side_pickup", "side"}
    found = {n.name:n for n in adapter.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
             and n.name in functions}
    assert set(found) == functions
    for block in found.values():
        check(block)
