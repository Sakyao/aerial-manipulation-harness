"""Regression checks on the tested code path, excluding scene setup and post-flight judges."""
import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]/"src"/"ambench_harness"
PUBLIC = (
    "visual_harness", "visual_roles", "coupling_policy", "coupling_geometry", "coupling_motion",
    "horizontal_policy", "mission_policy", "tabletop_policy", "slide_tool", "point_object",
    "point_region", "surface_region", "cloud_grasp", "cloud_strips", "grasp_safety",
    "insertion", "mpc", "arc_native", "arc_nmpc", "wrist_geometry", "click_segment",
)
FORBIDDEN = {
    "job", "job_id", "seed", "case", "task_id", "instance_id", "actor_poses", "actors",
    "nominal_pick", "order_for", "make_case", "station", "lamp_station_offset", "ground_truth",
    "old_lamp", "new_lamp", "inspection_lanes", "station_jitter", "episode_id", "oracle",
    "withdrawal_direction", "assembly_axis",
} | {group+str(i) for group in "KAI" for i in range(1,4)}


def check(tree):
    identifiers = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.add(node.id)
        if isinstance(node, ast.arg):
            identifiers.add(node.arg)
        if isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            identifiers.add(node.value)
    assert not identifiers & FORBIDDEN


@pytest.mark.parametrize("name", PUBLIC)
def test_no_task_identifiers_or_expert_calls_in_decision_code(name):
    check(ast.parse((ROOT/"x650"/(name+".py")).read_text()))


def test_query_policy_and_candidate_path_are_separate_from_expert_adapter():
    check(ast.parse((ROOT/"tools"/"backends"/"geometry_search.py").read_text()))
    adapter = ast.parse((ROOT/"x650"/"cloud_execution.py").read_text())
    functions = {"Pickup", "TopPolicy", "_select", "top", "side_pickup", "side"}
    found = {n.name:n for n in adapter.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
             and n.name in functions}
    assert set(found) == functions
    for block in found.values():
        check(block)
