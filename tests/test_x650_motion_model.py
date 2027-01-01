"""Test the two live model adapters, including a real child client, without model weights."""
import base64
from copy import deepcopy
from io import BytesIO
import json
import os
import sys

import numpy as np
from PIL import Image
import pytest

from ambench_harness.recovery import motion_language as agent
from ambench_harness.x650 import recovery_decision as trial
from scripts import x650_motion_model as main


def camera():
    frame=BytesIO()
    Image.fromarray(np.full((384,384,3),135,dtype=np.uint8)).save(frame,format="PNG")
    return dict(rgb_png=base64.b64encode(frame.getvalue()).decode(),
                depth_mm_png="private-input-not-forwarded",K=np.eye(3).tolist(),camera_to_world=np.eye(4).tolist())


def public():
    row=dict(ago_s=0.,tcp_xyz_xyzw=[.20,.12,.3,0,0,0,1],finger_travel_m=[.02,.02])
    recent=[dict(skill="continue",diagnosis="normal",valid=True,tcp_m=[x,.12,.3])
            for x in (.08,.12,.16,.20)]
    return dict(instruction="Move to the commanded point.",next_skill="translate",
                skills=list(trial.SKILLS),command_delta_m=[.2,0.,0.],budget_s=8.,period_s=.5,
                history=[row],previous=recent,wrist=camera())


def fake(prompt,rgb):
    assert rgb.shape==(384,384,3) and rgb.dtype==np.uint8 and (rgb==135).all()
    return dict(raw="R" if "Motion tool" in prompt else "C",checkpoint="weights",
                config_sha256="abc",inference_s=.2,max_tokens=56,decoding="greedy",dtype="bfloat16")


def test_same_camera_measurements_and_no_privileged_fields():
    packet=public()
    before=deepcopy(packet)
    raw,pixels=agent.question(packet,"direct")
    transformed,other=agent.question(packet,"tools")
    assert "Motion tool" not in raw and "Motion tool" in transformed
    assert "private-input" not in raw+transformed and "Move to the commanded point." in raw
    assert "previous_positive_stride_mm" in transformed
    assert packet==before and len(transformed)<1600
    np.testing.assert_array_equal(pixels,other)
    for n in range(4):
        packet["previous"]=before["previous"][:n]
        assert agent.question(packet,"tools")[0]


def test_motion_summary_and_repeated_pause():
    p=public()
    a=agent.measurements(p)
    cmds=["continue"]*4
    expected=dict(remaining_mm=200.,recent_progress_mm=[40.,40.,0.],previous_positive_stride_mm=40.)
    assert agent.tool(a,cmds)==expected
    R=np.linalg.qr(np.random.default_rng(9).normal(size=(3,3)))[0]
    assert agent.tool(a@R,cmds)==expected
    shift=np.array([.16,-2.9,10.])
    for r in p["previous"]:
        r["tcp_m"]=(r["tcp_m"]+shift).tolist()
    p["history"][-1]["tcp_xyz_xyzw"][:3]=(p["history"][-1]["tcp_xyz_xyzw"][:3]+shift).tolist()
    np.testing.assert_allclose(agent.measurements(p),a,atol=1e-12)


@pytest.mark.parametrize("where,key", [("packet","seed"),("packet","judge"),("packet","fault"),
    ("previous","score"),("history","door_pose"),("wrist","mask"),("wrist","success")])
def test_private_fields_cannot_reach_model(where,key):
    p=public()
    t=p if where=="packet" else p[where] if where=="wrist" else p[where][0]
    t[key]=True
    with pytest.raises(ValueError):
        main.record("tools",p,lambda *_: pytest.fail("unexpected model access"))


@pytest.mark.parametrize("bad", ["","R or C","C R","R","r","REPLAN","R\nC"])
def test_no_alternative_reply_or_silent_correction(bad):
    r=trial._action(agent.decode(bad))
    assert r["valid"] is (bad=="R")
    assert r["skill"]==("replan" if r["valid"] else "continue")
    assert trial._action(agent.decode(" S "))["skill"]=="stop"


def test_two_distinct_competitors_with_identical_schedule():
    policy=main.plan([20,21],"f"*64,"model","digest")
    a,b=(policy["adapters"][m] for m in agent.MODES)
    opts=trial._manifest(policy["seeds"],"f"*64,a,b)
    assert len(opts["cells"])==16
    assert {r["policy"] for r in opts["cells"]}==set(trial.EXTERNAL+trial.POLICIES)
    assert opts["comparison"]==b and opts["script"]==a
    assert len(trial._manifest([20],"a"*64,None)["cells"])==4
    for first,other in ((a,a),(None,b)):
        with pytest.raises(ValueError):
            trial._manifest([20],"a"*64,first,other)
    for seeds in ([],[1]*2,[1,2,3,4,5],[-1]):
        with pytest.raises(ValueError):
            main.plan(seeds,"f"*64,"model","digest")


def test_isolated_clients_and_multiplicity(tmp_path):
    root=tmp_path/"study"
    root.mkdir()
    packet=public()
    plan=main.plan([901],"f"*64,"weights","abc")
    rows=[]
    original=os.environ.get(main.CHANNEL)
    with main.broker(root,fake,8,parent="/tmp") as service:
        for policy,mode in main.ARMS.items():
            script=root/(mode+".py")
            script.write_text(main.adapter(mode))
            assert main.digest(script)==plan["adapters"][mode]
            q=root/mode
            q.mkdir()
            for i in range(2):
                response=trial.io._external(script,packet)
                assert response==agent.decode("C" if mode=="direct" else "R")
                main.save(q/f"input_{i:02d}.json",packet)
                main.save(q/f"answer_{i:02d}.json",dict(response=response))
            rows.append(dict(policy=policy,questions=2,relative=mode))
        assert service.count==4
    assert os.environ.get(main.CHANNEL)==original
    assert main.inventory(root,plan,rows)["model_calls"]==4
    with pytest.raises(ValueError,match="Unmatched"):
        main.inventory(root,plan,rows[1:])
    path=root/"reply-0001.json"
    item=main.read(path)
    item["request"]["prompt"]="changed"
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError,match="Unmatched"):
        main.inventory(root,plan,rows)


def test_open_loop_metadata_changes_are_detected(tmp_path):
    packet=public()
    plan=main.plan([901],"f"*64,"weights","abc")
    reply=main.record("tools",packet,fake)
    reply["prediction"]["raw"]="C"
    main.save(tmp_path/"reply-0000.json",reply)
    with pytest.raises(ValueError,match="generation"):
        main.inventory(tmp_path,plan,[])


def test_regular_and_model_aware_workers_get_both_scripts(tmp_path,monkeypatch):
    cmd=main.command(type('Args',(),dict(output=tmp_path,arc_solver=tmp_path/"arc"))(),
                     ["matched","K3",12],tmp_path/"kit")
    assert cmd[0]==sys.executable
    monkeypatch.setattr(trial,"_run",lambda args,options:dict(summary=dict(
        first=args.policy.name, second=args.comparison_policy.name)))
    trial.main(cmd[4:])


def test_relative_progress_is_unit_and_direction_invariant():
    p=public()
    v=agent.measurements(p)
    skills=[x["skill"] for x in p["previous"]]
    expected=dict(remaining=5.,latest=0.,preceding=1.)
    assert agent.stride_evidence(v,skills)==expected
    for i in range(20):
        rng=np.random.default_rng(i)
        R=np.linalg.qr(rng.normal(size=(3,3)))[0]
        assert agent.stride_evidence((v@R)*rng.uniform(.01,80.),skills)==expected
    for n in (0,1):
        assert set(agent.stride_evidence(v[:n+1],skills[:n]).values())=={None}
    assert set(agent.stride_evidence(v,["observe"]*4).values())=={None}
    assert agent.stride_evidence(np.array([[10,0,0],[8,0,0],[3,0,0],[2,0,0]],float),
            ["continue","observe","continue"])==dict(remaining=1.,latest=.5,preceding=2.5)
    for array,bad in ((v,skills[:-1]),(v,skills[:-1]+["force"]),(v+np.nan,skills)):
        with pytest.raises(ValueError):
            agent.stride_evidence(array,bad)


def test_strictly_matched_history_numeric_and_relationships():
    p=public()
    original=deepcopy(p)
    a,pixels=agent.question(p,"ratios")
    b,other=agent.question(p,"relations")
    note=' Comparisons: {"range":"far","latest":"low","preceding":"advancing"}'
    assert note in b and a==b.replace(note,"")
    assert "5.0" in a and "private-input" not in a+b and "tcp_xyz_xyzw" not in a+b
    np.testing.assert_array_equal(pixels,other)
    assert p==original
    p["previous"]=[]
    assert agent.question(p,"ratios")[0]==agent.question(p,"relations")[0]
    for mode in agent.COMPARISONS["stride"]:
        with pytest.raises(ValueError):
            main.record(mode,dict(p,interruption=True),lambda *_:pytest.fail("unexpected call"))
        for letter,(_,action) in agent.CHOICES.items():
            record=main.record(mode,p,lambda *_:dict(raw=letter))
            assert record["response"]["skill"]==action
        assert main.record(mode,p,lambda *_:dict(raw="AB"))["response"]=="invalid_choice"


def test_phase_differences_never_expose_a_diagnosis_or_override_a_reply():
    p=public()
    p["previous"].append(dict(p["previous"][-1],skill="observe",diagnosis="uncertain"))
    text=agent.question(p,"relations")[0]
    extra=json.loads(text.split(" Comparisons: ")[-1].split(". Reply")[0])
    assert extra==dict(range="far",latest="low",preceding="low")
    assert main.record("relations",p,lambda *_:dict(raw="C"))["response"]["skill"]=="continue"
    p["command_delta_m"]=[.01,0,0]
    assert '"range":"near"' in agent.question(p,"relations")[0]
    assert main.record("relations",p,lambda *_:dict(raw="R"))["response"]["skill"]=="replan"


def test_experiment_plan_ties_two_new_adapters_to_exact_evidence(tmp_path):
    registered=main.plan([11,12,13,14],"a"*64,"weights","abc","stride")
    assert registered["model_budget"]==416
    assert registered["arms"]=={"external":"ratios","comparison":"relations"}
    assert set(registered["adapters"])==set(agent.COMPARISONS["stride"])
    assert len(set(registered["adapters"].values()))==2
    with pytest.raises(ValueError):
        main.plan([11],"a"*64,"weights","abc","other")
    args=type("A",(),dict(output=tmp_path,arc_solver=tmp_path/"build",comparison="stride"))()
    cmd=main.command(args,registered["cells"][0],tmp_path/"kit")
    assert cmd[-4:]==["--policy",str(tmp_path/"ratios.py"),"--comparison-policy",str(tmp_path/"relations.py")]
    rows=[]
    for i,(policy,mode) in enumerate(registered["arms"].items()):
        d=tmp_path/mode
        d.mkdir()
        item=main.record(mode,public(),fake)
        main.save(tmp_path/f"reply-{i:04d}.json",item)
        main.save(d/"input_00.json",public())
        main.save(d/"answer_00.json",dict(response=item["response"]))
        rows.append(dict(policy=policy,questions=1,relative=mode))
    assert main.inventory(tmp_path,registered,rows)["model_calls"]==2
    with pytest.raises(ValueError,match="Unmatched"):
        main.inventory(tmp_path,dict(registered,arms=main.ARMS),rows)


def _png(frame,level=1,info=None):
    blob=BytesIO()
    Image.fromarray(frame).save(blob,"PNG",compress_level=level,pnginfo=info)
    return base64.b64encode(blob.getvalue()).decode()


@pytest.mark.parametrize("key,shape,typ", [
    ("rgb_png",(384,384,3),np.uint8),("depth_mm_png",(384,384),np.uint16)])
def test_portable_packet_comparison_preserves_strict_image_and_metadata_checks(key,shape,typ):
    from PIL.PngImagePlugin import PngInfo
    frame=np.full(shape,13,dtype=typ)
    p=public()
    p["wrist"][key]=_png(frame,1)
    q=deepcopy(p)
    q["wrist"][key]=_png(frame,9)
    before=deepcopy(q)
    assert p!=q and trial.io._same_observation(p,q)
    assert q==before
    assert not trial.io._same_observation(p,dict(q,extra=False))
    assert not trial.io._same_observation(p,dict(q,period_s=.53))
    assert not trial.io._same_observation(p,dict(q,wrist=dict(q["wrist"],K=[])))
    frame[0,0]=14
    q["wrist"][key]=_png(frame)
    assert not trial.io._same_observation(p,q)
    frame[0,0]=13
    info=PngInfo()
    info.add_text("unexpected","metadata")
    for bad in (_png(frame,1,info),_png(frame[1:]),"not_base64",
                base64.b64encode(base64.b64decode(p["wrist"][key])+b"tail").decode()):
        q["wrist"][key]=bad
        with pytest.raises(ValueError):
            trial.io._same_observation(p,q)
