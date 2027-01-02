"""Synthetic interface checks. They are not simulator outcomes."""
import ast
from pathlib import Path

import numpy as np
import pytest

from ambench_harness.agent import harness
from ambench_harness.x650 import (agent_tools as tools, side_plan, visual_harness as visual,
                                   tabletop_wire as wire, tabletop_policy, mission_policy, coupling_policy)
from ambench_harness.x650.model import X650Model
from ambench_harness.x650 import stages
from ambench_harness.x650.evaluation import plan
from scripts import x650_eval, x650_visual_harness as runner


def frame(vertical=False):
    model = X650Model("tilt")
    arm = tabletop_policy.ARM if vertical else side_plan.posture(model)[1]
    return dict(rgb=np.zeros((384, 384, 3), np.uint8), depth=np.ones((384, 384), np.float32),
                K=np.diag([300., 300., 1.]), camera_to_world=model.fk(arm=arm)["wrist_camera_optical_link"])


def router(answers, skill="front_transfer"):
    replies = iter(answers)
    return tools.Router(skill, "Move the object.", lambda *args: next(replies))


def test_catalog_open_and_executable():
    available = tools.REGISTRY.catalog()
    assert tuple(available) == tuple(plan.PHASES)
    assert all(available.values())
    assert set(available["operation"]["grasp_pose"]) == set(tools.GRASP_METHODS)
    assert "geometry" not in tools.REGISTRY.skills
    assert not tools.REGISTRY.available("front_transfer", "grasp_pose", {"depth"})
    with pytest.raises(ValueError):
        tools.REGISTRY.available("overhead_transfer", "segment", {"depth", "rgb"})
    with pytest.raises(ValueError):
        harness.Registry([*tools.REGISTRY.tools.values()]*2, list(tools.REGISTRY.skills.values()))
    assert callable(tools.REGISTRY.tools["next_view"].backends[0].run)


def test_callback_bound_to_only_selected_backend():
    ran = []
    definitions = [harness.Backend(key, key, lambda value, k=key: ran.append((k, value))) for key in ("left", "right")]
    registry = harness.Registry([harness.Tool("search", "view", tuple(definitions))],
                                [harness.Skill("find", ("view",))])
    h = harness.Harness(registry, "find", "Locate.", lambda *args: "B", budget=1)
    h.dispatch("view", frame()["rgb"], channels=set(), value=1)
    with pytest.raises(harness.Declined, match="budget"):
        h.dispatch("view", frame()["rgb"], channels=set(), value=2)
    assert ran == [("right", 1)]


@pytest.mark.parametrize("code,expected", [("A", "stable"), ("B", "cloud"), ("C", "midpoint")])
def test_method_reaches_isolated_geometry(monkeypatch, code, expected):
    monkeypatch.setattr(stages.perception, "measure_region", lambda *a: dict(pixels=100, extent_mm=[1,2,3]))
    policy = router(["B", code])
    packet = dict(frame(), tcp=np.ones(3))
    def contact(model, f, tcp, loc, receiver, raw, mode, segmentation, *, method):
        assert mode == "depth" and method == expected
        raise tabletop_policy.Abstain("checked_refusal")
    monkeypatch.setattr(mission_policy.h, "deliver", contact)
    loc = dict(item=[0, 0, 0], receiver=[1, 1, 1], color=[0, 1, 1], motion="pull", pixels=[[0,0], [1,1]])
    action, arrays = policy.invoke(lambda q, p: mission_policy.evaluate(None, q, p),
        dict(kind="contact", location=loc, raw="[300,300]", receiver={}, mode="surface", segmentation=None), packet)
    assert not arrays and action == {"skill":"stop", "reason":"checked_refusal"}
    assert [e["backend"] for e in policy.trace] == ["depth", list(tools.GRASP_METHODS)[ord(code)-65]]


def test_guided_and_overhead_dispatch(monkeypatch):
    monkeypatch.setattr(stages.perception, "measure_region", lambda *a: dict(pixels=100, extent_mm=[1,2,3]))
    def deliver(*args, method):
        assert method == "cloud"
        return dict(skill="stop", reason="selected"), {}
    monkeypatch.setattr(coupling_policy.motion, "deliver", deliver)
    loc = dict(item=[0,0,0], receiver=[1,1,1], motion="lift", color=[0,0,0], delivery="insert",
               pixels=[[0,0], [1,1]])
    request = dict(kind="contact", raw="[]", location=loc, site={}, mode="surface", segmentation=None)
    result = router(["A","B"], "guided_transfer").invoke(
        lambda q, p: coupling_policy.evaluate(None, q, p), request, dict(frame(),tcp=np.zeros(3)))
    assert result[0]["reason"] == "selected"

    def acquire(*args, method):
        assert method == "midpoint"
        raise tabletop_policy.Abstain("selected")
    monkeypatch.setattr(tabletop_policy, "acquire", acquire)
    result = router(["C"], "overhead_transfer").invoke(lambda q, p: wire.evaluate(None, q, p),
        dict(kind="acquire", localization=dict.fromkeys(wire.LOC)), dict(frame(True), base=np.zeros(3)))
    assert result[0]["reason"] == "selected"


@pytest.mark.parametrize("bad", ["X", "A B", "", "D", "retry", "A\nX"])
def test_forbidden_choice_never_calls_a_tool(bad):
    h = router([bad])
    for _ in range(2):
        action, data = h.invoke(pytest.fail, {"kind":"contact"}, frame())
        assert action["skill"] == "stop" and not data
    assert len(h.trace) == 1


def test_feedback_requires_explicit_new_command_and_remaining_budget():
    for answer, distance, issued, expected in (("B", .20, 1, "replan"), ("A", .20, 1, "inspect"),
                                               ("B", .01, 1, "stop"), ("B", .20, 2, "stop")):
        h = router(["A", answer], "overhead_transfer")
        h.localize(frame()["rgb"], lambda: None, pytest.fail)
        request = dict(kind="feedback", goal=[distance,0,0], response="feedback", issued=issued, remaining=20.)
        action, data = h.invoke(lambda q, p: wire.evaluate(None, q, p), request, dict(base=np.zeros(3)))
        assert action["skill"] == expected and bool(data) == (expected == "replan")


def test_navigation_changes_reference_but_not_goal(monkeypatch):
    monkeypatch.setattr(tabletop_policy, "locate", lambda *args: {})
    monkeypatch.setattr(tabletop_policy, "approach", lambda *args: np.array([.3, .2, .1]))
    a, b = [router([code], "overhead_transfer").invoke(
        lambda q, p: wire.evaluate(None, q, p), dict(kind="survey", mode="vlm", reply="[]"),
        dict(frame(True), base=np.zeros(3))) for code in ("A", "B")]
    assert a[0] == b[0] and len(b[1]["commands"]) > len(a[1]["commands"])


@pytest.mark.parametrize("attack", [{"grasp_pose":"hidden"}, {"approach":"nominal"},
                                     {"grasp_pose":"geometry", "skip_safety":True}, {}])
def test_reject_extraneous_fields(attack):
    with pytest.raises(ValueError):
        tools.unpack(dict(kind="contact", tools=attack), contact={"contact"})


def test_dynamic_front_replays_selection_or_stops():
    for letter in ("A", "B"):
        calls = []
        def ask(label, text, rgb):
            calls.append(label)
            return letter if label == "selection" else "X"
        events, ticks, starts = visual.front(X650Model("tilt"), "Transfer.", lambda *a: dict(frame(),tcp=np.ones(3)),
            ask, pytest.fail, pytest.fail, pytest.fail, open_tool=pytest.fail, guide_tool=pytest.fail,
            grounding="dynamic")
        assert not ticks and not starts and calls == ["selection", "tool_1"]
        assert events[-1]["action"]["reason"] == "tool_declined"
        assert visual.count_requests(events) == 2


def test_missing_region_never_spends_a_grasp_call():
    h = router(["B"])
    action, arrays = h.invoke(pytest.fail, dict(kind="contact", raw="NOT_VISIBLE"),
                              dict(frame(), tcp=np.ones(3)))
    assert action["reason"] == "missing_selected_surface" and not arrays
    assert [r["tool"] for r in h.trace] == ["segment"]


def test_no_replan_backend_in_single_arm():
    policy = router(["A", "B"], "overhead_transfer")
    policy.localize(frame()["rgb"], lambda: None, pytest.fail)
    request = dict(kind="feedback", goal=[.2,0,0], response="single", issued=1, remaining=12.)
    response, _ = policy.invoke(pytest.fail, request, dict(base=np.zeros(3)))
    assert response["skill"] == "stop"
    assert policy.trace[-1]["available"] == ["inspect"]


def test_dynamic_view_drives_the_physical_route_before_any_point():
    from ambench_harness.x650 import horizontal_trial
    m = X650Model("tilt")
    start = side_plan.posture(m)[0]
    views, motions = [], []
    def sense(name, tick):
        p = frame()
        offset = (motions[-1].tcp[-1]-start) if motions else np.zeros(3)
        p["camera_to_world"][:3,3] += offset
        views.append((name,tick))
        return dict(p, tcp=start+offset)
    replies = iter(["A","B","X"])
    events,ticks,contacts = visual.front(m, "Move an item.", sense, lambda *a: next(replies),
        lambda tick,path,*a: motions.append(path),horizontal_trial.route, pytest.fail,
        open_tool=pytest.fail, guide_tool=pytest.fail, grounding="dynamic")
    assert ticks and len(motions) == 1 and not contacts
    assert views == [("overview",0),("inventory",ticks)]
    assert events[0]["action"]["skill"] == "change_view" and events[-1]["action"]["reason"] == "tool_declined"
    assert np.linalg.norm(motions[0].tcp[-1]-start) == pytest.approx(.24)
    assert visual.count_requests(events) == 3


def test_budget_and_single_entry(capsys):
    assert x650_eval.main("plan --suite autonomy --policy dynamic --seed 5 6 7".split()) == 0
    assert "dynamic-002" in capsys.readouterr().out
    assert visual.budget("dynamic") == plan.CALLS["dynamic"]
    assert "harness.py" in runner._sources() and "agent_tools.py" in runner._sources()
    for group in plan.matrix("autonomy", None, list(range(10)), grounding=["joint","roles","dynamic"]):
        assert group["count"] * plan.CALLS[group["methods"][0]] <= 512


def test_stage_contracts_and_fingerprints_are_shared_by_skills_and_evaluator():
    sources = runner._sources()
    assert tuple(stages.STAGES) == harness.PHASES
    assert "stages/__init__.py" in sources
    for name, interface in stages.STAGES.items():
        assert f"stages/{name}.py" in sources
        measured = plan.PHASES[name]
        assert (measured.title, measured.public_input, measured.output) == (
            interface.title, interface.public_input, interface.output)
        assert tuple(tool.name for tool in interface.tools) == tuple(tools.REGISTRY.catalog()[name])
    with pytest.raises(ValueError, match="Misplaced"):
        harness.Stage("recovery", "Verify", "odometry", "decision", stages.operation.STAGE.tools)


def test_no_benchmark_access_in_decision_catalog():
    for module in (harness, tools, visual, *stages.MODULES):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) is str:
                assert not any(job in node.value for job in plan.JOBS)
                assert node.value not in ("job", "seed", "expert", "truth", "score", "case", "actor")
            if isinstance(node, ast.ImportFrom):
                assert not {name.name for name in node.names} & {"workcell", "mission_score", "benchmark", "shelf"}
