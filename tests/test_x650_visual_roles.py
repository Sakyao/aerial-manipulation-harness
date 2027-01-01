"""Synthetic protocol and evidence checks. No simulator outcome labels."""
import json
from hashlib import sha256

import numpy as np
import pytest

from ambench_harness.x650 import visual_harness as agent, visual_roles as roles
from ambench_harness.x650 import tabletop_trial as top
from ambench_harness.x650.model import X650Model
from scripts import x650_visual_harness as cli


def resolve(stage, replies):
    image = np.zeros((384,384,3),np.uint8)
    labels = []
    def ask(label, prompt, rgb):
        assert rgb is image and label not in labels and "Public order" in prompt
        labels.append(label)
        return replies[len(labels)-1]
    result = roles.bind("Public order",stage,image,ask)
    assert result["calls"] == labels
    return result


@pytest.mark.parametrize("stage,answers,expected",[
    ("inventory", ["S","[201,333]","left"], ["slide",201,333,"left"]),
    ("after_slide", ["L","100,220","[980,990]"], [100,220,980,990,"lift"]),
    ("inventory", ["P","[[123,11],[130,202],[330,222]]","95,66"], [123,11,130,202,330,222,95,66,"pull"]),
    ("overview_wrist", ["D","22,88","[100,900]"], [22,88,100,900,"pull","lower"]),
    ("overview_wrist", ["I","22,88","[100,900]"], [22,88,100,900,"lift","insert"]),
    ("overview_wrist", ["R","22,88","[100,900]","600,810"],
     [22,88,100,900,"pull","lower",600,810,22,88,"lift","insert"]),
    ("overhead", ["[1,2]","[[300,400]]"], [1,2,300,400]),
])
def test_roles_are_compiled_from_public_answers(stage,answers,expected):
    result=resolve(stage, answers)
    assert json.loads(result["resolved"])==expected
    assert result["reason"] is None and len(result["calls"])==len(answers)


@pytest.mark.parametrize("stage,answers",[
    ("inventory", ["S","[]"]), ("inventory", ["S","12,13","either"]),
    ("inventory", ["P","[[1,2],[1,2]]"]), ("after_slide", ["S"]),
    ("overview_wrist", ["L"]), ("overview_wrist", ["R","22,88","[]"]),
    ("overview_wrist", ["R","[]"]), ("overview_wrist", ["I","[1,true]"]),
    ("overhead", ["1,2","[4,8,4,8]"]), ("overhead", ["[1001,0]"]),
    ("overhead", ["[100,230] and an explanation"]), ("inventory", ["X"]),
])
def test_no_silent_retry_or_partial_order(stage,answers):
    result=resolve(stage,answers)
    assert result["resolved"]=="[]" and result["reason"] and len(result["calls"])==len(answers)


def test_overhead_role_evidence_replays_and_is_bound_to_rgb(tmp_path,monkeypatch):
    model=X650Model("tilt")
    frame=dict(rgb=np.zeros((384,384,3),np.uint8),depth=np.ones((384,384),np.float32),
               K=np.diag([320.,320.,1.]),camera_to_world=model.fk(arm=top.skills.ARM)["wrist_camera_optical_link"])
    answers=iter(["A","331,512","186,450"])
    def answer(prompt,rgb):
        return dict(prompt=prompt,raw=next(answers),rgb_sha256=sha256(rgb.tobytes()).hexdigest())
    monkeypatch.setattr(cli,"question",answer)
    first=cli.selection(tmp_path,"Move one item",True,"roles")(frame)
    replay=cli.selection(tmp_path,"Move one item",False,"roles")
    assert first==replay(frame) and first["resolution"]["resolved"]=="[331,512,186,450]"
    def stop(q,packet):
        assert q["reply"]==first["resolution"]["resolved"]
        return dict(skill="stop",reason="test_refusal"),{}
    events,_,_=top._protocol(cli.TOP,lambda *args:frame,lambda:np.zeros(3),
                             pytest.fail,stop,pytest.fail,selector=replay)
    assert events[0]["selection"]==first
    frame["rgb"][10,20,:]=1
    with pytest.raises(ValueError,match="Mismatched"):
        replay(frame)


def test_front_evidence_counts_real_calls_even_on_refusal():
    model=X650Model("tilt")
    from ambench_harness.x650 import side_plan
    frame=dict(rgb=np.zeros((384,384,3),np.uint8),depth=np.ones((384,384),np.float32),
               K=np.diag([320.,320.,1.]),tcp=np.zeros(3),
               camera_to_world=model.fk(arm=side_plan.posture(model)[1])["wrist_camera_optical_link"])
    answers=iter(["B","R","11,12","[]"])
    def stop(q,packet):
        assert q==dict(kind="survey",raw="[]")
        return dict(skill="stop",reason="no_visible_work"),{}
    events,ticks,starts=agent.front(model,"Public order",lambda *args:frame,lambda *args:next(answers),
        pytest.fail,pytest.fail,pytest.fail,open_tool=pytest.fail,guide_tool=stop,grounding="roles")
    assert not ticks and not starts and "raw" not in events[0]
    assert events[0]["resolution"]["reason"]=="empty_role" and agent.count_requests(events)==4
    assert len(cli.cells(cli.JOBS, list(range(5)),"roles"))==45
    with pytest.raises(ValueError):
        cli.cells(cli.JOBS,list(range(6)),"roles")
