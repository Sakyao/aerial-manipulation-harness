"""Both free items in the same room. Only the work order selects the judge."""
import json

import numpy as np
import pytest

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import tabletop_choice as c, tabletop_policy as policy, tabletop_trial as trial
from ambench_harness.x650.l1 import save_json
from scripts import x650_tabletop as run


def world(job,seed=2301,n=12):
    case=c.make_case(seed,job)
    case.update(base_init_m=list(trial.INITIAL),arm_init_deg=np.rad2deg(policy.ARM).tolist(),
                finger_init_m=policy.OPEN)
    xy={name:[*case["layout"][name.split("/")[-1]][:2],.95] for name in c.OBJECTS}
    report=dict(objects=xy,family="indoor",seed=seed,anchors={k:[0.,0.,0.] for k in xy},
                rotations={k:[1.,0.,0.,0.] for k in xy})
    pair=np.array([[*xy[k],0.,0.,0.,1.] for k in [case["target"],c.other(case)]])
    poses=np.tile(pair[None],(n+1,1,1))
    trace=np.zeros((n,17))
    trace[:,1:8]=poses[:-1,0]
    events=[dict(action=dict(skill="approach",localization=dict(source_xy=pair[0,:2].tolist())))]
    return case,report,events,trace,poses


def test_same_geometry_different_language():
    signs=[]
    for seed in range(2301,2311):
        a=c.make_case(seed,"A1")
        b=c.make_case(seed,"K1")
        for key in ("scene","layout","family","zone","destination","receiver"):
            assert a[key]==b[key]
        assert a["instruction"]!=b["instruction"] and c.other(a)==b["target"]
        p,q=np.array(list(a["layout"].values()))[:,:2]
        assert np.linalg.norm(p-q)>.19
        signs.append(p[0]>q[0])
    assert sum(signs)==5


@pytest.mark.parametrize("job",trial.JOBS)
def test_guarded_article_and_target_are_different(job):
    case,report,events,trace,poses=world(job)
    verdict=dict(success=True,outcome="delivery_success")
    result=c.audit(case,report,events,trace,poses,verdict)
    assert result["success"] and result["choice"]["selected"]=="target"
    poses[4,1,1]+=.011
    result=c.audit(case,report,events,trace,poses,verdict)
    assert result["outcome"]=="other_article_moved" and not result["success"]
    assert not result["choice"]["protected"] and result["choice"]["other_final_m"]==0.
    assert verdict["success"] and result["choice"]["target_delivered"]


def test_selection_is_never_a_substitute_for_placement():
    case,report,events,trace,poses=world("A1")
    verdict=dict(success=False,outcome="extraction_not_held")
    result=c.audit(case,report,events,trace,poses,verdict)
    assert not result["success"] and result["choice"]["selected"]=="target"
    events[0]["action"]["localization"]["source_xy"]=poses[0,1,:2].tolist()
    other=c.audit(case,report,events,trace,poses,verdict)
    assert not other["success"] and other["choice"]["selected"]=="other"
    with pytest.raises(ValueError,match="object trace"):
        c.audit(case,report,events,trace,poses[:-1],verdict)
    poses[5,0,1]+=.03
    with pytest.raises(ValueError,match="article trace"):
        c.audit(case,report,events,trace,poses,verdict)


def test_abstention_is_kept_even_without_actions():
    case,report,_,trace,poses=world("K1",n=0)
    events=[dict(action=dict(skill="stop",reason="ambiguous_pickup"))]
    result=c.audit(case,report,events,trace,poses,dict(success=False,outcome="no_grasp"))
    assert result["choice"]["selected"]=="absent" and result["choice"]["protected"]
    assert result["success"] is False


def test_pair_monitor_distinguishes_rendered_rgb_and_depth(tmp_path):
    for job in trial.JOBS:
        out=tmp_path/job
        out.mkdir()
        case,report,_,_,poses=world(job)
        name=case["scene"]
        (out/(name+".usda")).write_text("#usda 1.0\n")
        report["layer_sha256"]=digest(out/(name+".usda"))
        save_json(out/"case.json",case)
        save_json(out/(name+".json"),report)
        np.save(out/"articles.npy",poses)
        np.savez(out/"survey.npz",rgb=np.full((16,16,3),int(job=="K1"),dtype=np.uint8),
                 depth=np.ones((16,16)),K=np.eye(3),camera_to_world=np.eye(4))
    pair=c.compare(tmp_path/"K1",tmp_path/"A1")
    assert not pair["rgb_equal"] and pair["rgb_mae"]==1.
    assert pair["layer_equal"] and pair["depth_equal"] and pair["max_initial_shift_m"]==0.
    with pytest.raises(ValueError,match="Unpaired"):
        c.compare(tmp_path/"A1",tmp_path/"A1")
    save_json(out/"case.json",dict(case,instruction="Choose another item"))
    with pytest.raises(ValueError,match="instruction"):
        c.compare(tmp_path/"K1",tmp_path/"A1")


def test_both_instructions_required_in_paired_schedule(tmp_path,capsys):
    out=tmp_path/"run"
    args=["run","--paired-language","--seed","2301","2302","--output",str(out),
          "--kit-roots",str(tmp_path/"kit"),"--arc-solver",str(tmp_path),"--gpu","0","--dry-run"]
    assert run.main(args)==0 and not out.exists()
    plan=json.loads(capsys.readouterr().out)
    assert plan["protocol"]==c.PROTOCOL and len(plan["cells"])==4
    with pytest.raises(SystemExit):
        run.main(args+["--jobs","A1"])

def test_public_reply_can_disambiguate_but_unconditioned_choice_is_fixed():
    from scripts.diagnostics import x650_tabletop_language as lang
    y,x=np.indices((384,384))
    z=np.zeros((384,384))
    for y0 in (150,230):
        z[np.hypot(x-298,y-y0)<8]=.05
    border=np.maximum(abs(x-85),abs(y-192))
    z[border<=32]=.027
    z[border<=29]=.012
    pose=np.diag([1.,-1.,-1.,1.])
    pose[:3,3]=[.41,-.83,2.42]
    sensor=dict(rgb=np.zeros((384,384,3),np.uint8),depth=1.4-z,camera_to_world=pose,
                K=np.array([[300.,0.,192.],[0.,300.,192.],[0.,0.,1.]]))
    a=lang.diagnose(sensor,"[778,392,222,501]")
    b=lang.diagnose(sensor,"[778,601,222,501]")
    assert a["sources"]==b["sources"]==2 and a["receivers"]==b["receivers"]==1
    assert a["selected"]!=b["selected"] and a["nearest"]==b["nearest"]
    centers=np.array([a["selected"]+[1.05],b["selected"]+[1.05]])
    assert lang.attribute(a["selected"],centers)=="K1" and lang.attribute(b["selected"],centers)=="A1"
    assert lang.attribute([2.,3.],centers)=="unmatched"
    assert lang.attribute(None,centers)=="absent"
    assert lang.diagnose(sensor,"[]")["selected"] is None


def test_frozen_language_pairs_are_bound_to_one_exposure_and_two_prompts(tmp_path):
    from scripts.diagnostics import x650_tabletop_language as lang
    case,scene,_,_,poses=world("K1")
    p=tmp_path/lang.ARM/"K1-2301"
    p.mkdir(parents=True)
    usda=p/(case["scene"]+".usda")
    usda.write_text("#usda 1.0\n")
    scene.update(layer_sha256=digest(usda))
    save_json(p/"case.json",case)
    save_json(p/(case["scene"]+".json"),scene)
    np.save(p/"articles.npy",poses)
    np.savez(p/"survey.npz",rgb=np.zeros((32,32,3),np.uint8),depth=np.ones((32,32)),
             K=np.eye(3),camera_to_world=np.eye(4))
    cells=[[lang.ARM,j,2301] for j in trial.JOBS]
    plan=dict(protocol=c.PROTOCOL,model="fake",model_config_sha256="test",seeds=[2301],
              cells=cells,sources=run._sources())
    save_json(tmp_path/"plan.json",plan)
    save_json(tmp_path/"summary.json",dict(protocol=c.PROTOCOL,verified=2,rows=cells))
    save_json(p/"exit.json",dict(plan_sha256=digest(tmp_path/"plan.json"),returncode=0,files=run._files(p)))
    pair=list(lang.exposures(tmp_path))
    assert len(pair)==2
    q1,q2=[item[0] for item in pair]
    assert q1["rgb_sha256"]==q2["rgb_sha256"] and q1["prompt"]!=q2["prompt"]
    answer=dict(checkpoint="fake",config_sha256="test",decoding="greedy",raw="[]",inference_s=.13,dtype="bfloat16",max_tokens=56)
    records=[dict(question=q,answer=answer) for q in (q1,q2)]
    save_json(tmp_path/"responses.json",dict(**lang.header(tmp_path),rows=records))
    report=lang.score(tmp_path,tmp_path)
    assert report["totals"]["requests"]==2 and report["totals"]["both_correct"]==0
    records[1]["question"]=q1
    save_json(tmp_path/"responses.json",dict(**lang.header(tmp_path),rows=records))
    with pytest.raises(ValueError,match="input"):
        lang.score(tmp_path,tmp_path)
    (p/"survey.npz").write_bytes(b"changed")
    with pytest.raises(ValueError,match="evidence"):
        list(lang.exposures(tmp_path))
