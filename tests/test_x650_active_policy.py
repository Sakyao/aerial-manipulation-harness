"""Public interactions. These tests never create an Isaac scene."""
import numpy as np
import pytest

from ambench_harness.x650 import (agent_tools, tabletop_trial as trial,
                                  tabletop_policy as skills, tabletop_wire as wire)
from ambench_harness.x650.evaluation import plan
from ambench_harness.x650.model import X650Model
from scripts import x650_eval, x650_visual_harness as visual, x650_tabletop as tabletop


def overhead():
    y,x = np.indices((384,384))
    height = np.zeros_like(x, float)
    height[np.hypot(x-302,y-192) < 8] = .056
    edge = np.maximum(abs(x-82),abs(y-192))
    height[edge <= 32],height[edge <= 29] = .027,.012
    t = np.diag([1.,-1.,-1.,1.])
    t[:3,3] = [.45,-.85,2.4]
    return dict(rgb=np.zeros((384,384,3), np.uint8), depth=1.4-height,
                K=np.array([[300.,0,192.],[0,300.,192.],[0,0,1.]]), camera_to_world=t)


@pytest.mark.parametrize("response,condition,issued", [
    ("single","nominal",1), ("single","interrupted",1), ("feedback","nominal",1), ("feedback","interrupted",2)])
def test_dynamic_recovery_uses_only_live_residual(tmp_path, monkeypatch, response, condition, issued):
    position = np.array([0.,0.,2.])
    calls, moves, prompts = [], [], []
    def question(text, rgb):
        prompts.append(text)
        return dict(raw="B" if "request one new transit" in text else "A",
                    prompt=text, rgb_sha256=visual._image(text,rgb))
    monkeypatch.setattr(visual, "question", question)
    # This synthetic optical axis is exactly vertical, unlike the tilted wrist.
    monkeypatch.setattr(visual.agent, "posture", lambda *a: "overhead")
    model = X650Model("tilt")
    select = visual.selection(tmp_path, "Deliver the object.", True, "dynamic")
    def invoke(header, arrays):
        assert "condition" not in header
        calls.append(header["kind"])
        return wire.evaluate(model, header, arrays)
    def act(commands, phase):
        nonlocal position
        moves.append(commands)
        position = commands[-1,:3]
    monkeypatch.setattr(skills,"track",lambda *a: skills.require(False, "no_segment"))
    events, _, _ = trial._protocol(("dynamic",response,condition), lambda *args:overhead(),
        lambda:position, act, invoke, lambda rgb:"[789,500,214,500]", selector=select)
    assert len(moves) == issued and calls == ["survey"]+["feedback"]*issued
    assert events[-1]["action"]["reason"] == "no_segment"
    assert all("interrupted" not in prompt and "seed" not in prompt for prompt in prompts)
    assert sum(e["backend"] == "replan" for e in select.router.trace) == issued-1


def test_arc_is_available_only_when_registered_and_selected(monkeypatch):
    calls = []
    def act(request, packet):
        calls.append(request)
        return {"skill":"stop","reason":"closed"},{}
    for enabled in (False, True):
        router = agent_tools.Router("overhead_transfer","Carry it.",lambda *a:"C",arc=enabled)
        router.invoke(act, dict(kind="survey",mode="vlm",reply="[]"), dict(overhead(),base=np.zeros(3)))
        assert ("arc_astar" in router.trace[0]["available"]) == enabled
    assert len(calls) == 1 and calls[0]["tools"] == {"approach":"arc_astar"}


def test_numerical_and_sensor_regions_must_match(monkeypatch):
    h = agent_tools.Router("overhead_transfer","Deliver.",lambda *a:"A")
    monkeypatch.setattr(agent_tools.perception,"measure_region",lambda *a:dict(mask_sha256="wrong", pixels=10, extent_mm=[1]*3))
    with pytest.raises(ValueError,match="different sensor region"):
        h.invoke(lambda *a: (dict(skill="pick_place"),dict(mask=np.ones((1,1),bool))),
                 dict(kind="acquire"), overhead())


def test_model_budget_covers_all_arms():
    args = x650_eval.parser().parse_args(("plan --suite recovery --seed 1 2 3 4 5 6 "
                                        "--recovery-modes dynamic vlm depth").split())
    steps = plan.matrix(**plan.selection(args))
    assert len(steps) == 3
    for step in steps:
        cells = tabletop._axes(step["modes"],plan.RESPONSES,plan.CONDITIONS,step["jobs"],step["seeds"])
        limit, budget = tabletop._budget(cells)
        assert limit == agent_tools.MAX_CALLS and 0 < budget <= 512
        assert step["transport"] == "ros2" and plan.needs_vlm(step)
        assert step["count"] == len(cells)


def test_invalid_open_motion_cannot_reach_the_plant():
    start = np.array([0.,0.,2.])
    commands = skills.navigate(start, start+[.2,0.,0.])
    commands[0,7] = 0.
    with pytest.raises(ValueError, match="navigation request"):
        skills.check_approach(X650Model("tilt"), overhead(), start, commands)
