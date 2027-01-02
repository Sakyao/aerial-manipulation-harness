"""Join only matched opportunities. A multi-target order contributes one order outcome."""
import numpy as np
import pytest

from scripts.diagnostics import x650_stage_transfer as study


def cases():
    targets=["first","second","third"]
    digests=["a"*64,"b"*64,"c"*64]
    method=study.stage.METHODS["stable"]
    plan=dict(mode="run",methods=["stable"],identities={"stable":method},jobs=["job"],seeds=[1],
              planned=3,targets={"job-1":targets},hashes={"job-1":digests})
    slots=[dict(method="stable",job="job",seed=1,index=i+1,name=targets[i],status="scored",observed=True,
                mismatch=None,grasped=v,sha256=digests[i]) for i,v in enumerate([False,True,True])]
    report=dict(mode="run",ready=True,planned_per_method=3,issues=[],slots=list(reversed(slots)))
    protocol=dict(selector="stable",observation_policy=method,viewpoint_mode="single",retries=0,controller="arc_nmpc")
    record=dict(job="job",seed=1,targets=3,status="verified",entered=2,grasped=1,failed_stage="grasp",
                failed_cycle=2,outcome="second_lost",spans=[dict(target=q,views=1) for q in targets[:2]],
                stages=[["grasp",True],["transport",True],["grasp",False]],success=False)
    return plan,report,dict(protocol=protocol,records=[record])


def test_not_entered_is_not_failure_or_censored():
    invoked=[]
    rows=study.join(*cases(),lambda s:invoked.append(s["index"]) or {})
    assert invoked==[1,2] and [r["continuous"] for r in rows]==[True,False,None]
    assert [r["relation"] for r in rows]==["continuous_only","isolated_only","never_entered"]
    total=study.summarize(rows,["job"])[-1]
    assert total["orders"]==1 and not total["success"]
    assert total["missed_opportunities"]==total["isolated_on_missed"]==1
    assert total["isolated"]==2 and total["continuous"]==total["isolated_on_entered"]==1
    assert total["entered"]==2 and total["planned"]==3
    assert study.event(False,False)=="both_failed" and study.event(True,True)=="both_held"


@pytest.mark.parametrize("change",["method","repeat","count","other","selector","mismatch","name",
    "sha","skipped","hole","preparation","view","whole","retry","protocol","seed","empty","status"])
def test_refuse_unmatched_or_incomplete_comparisons(change):
    plan,report,arm=cases()
    order,slot=arm["records"][0],report["slots"][0]
    if change=="method":
        plan["methods"]=["pointed"]
    if change=="repeat":
        report["slots"][1]=slot
    if change=="count":
        order["grasped"]=2
    if change=="other":
        order["spans"][1]["target"]="wrong"
    if change=="selector":
        arm["protocol"]["selector"]="midpoint"
    if change=="mismatch":
        slot["mismatch"]="changed depth"
    if change=="name":
        slot["name"]="changed"
    if change=="sha":
        slot["sha256"]="e"*64
    if change=="skipped":
        slot["grasped"]=None
    if change=="hole":
        report["slots"].pop()
    if change=="preparation":
        plan["mode"]="prepare"
    if change=="view":
        order["spans"][1]["views"]=2
    if change=="whole":
        order["success"]=True
    if change=="retry":
        arm["protocol"]["retries"]=1
    if change=="protocol":
        arm["protocol"]["observation_policy"]="other"
    if change=="seed":
        order["seed"]=2
    if change=="empty":
        arm["records"]=[]
    if change=="status":
        order["status"]="unknown"
    with pytest.raises(ValueError):
        study.join(plan,report,arm)


def test_measure_actual_observation_differences():
    mask=np.zeros((7,8),bool)
    mask[1:3,1:3]=True
    a=dict(depth=np.ones((7,8)),K=np.eye(3),camera_to_world=np.eye(4),mask=mask,rgb=np.ones((7,8,3),np.uint8))
    equal=study.exposure(a,dict(a,rgb=np.zeros_like(a["rgb"])))
    assert equal["same_geometry"] and not equal["same_rgb"] and equal["rgb_mae"]==1
    pose=np.eye(4)
    pose[0,3]=-.014
    pose[:2,:2]=[[0,-1],[1,0]]
    b=dict(a,mask=np.roll(mask,3,axis=1),camera_to_world=pose)
    diff=study.exposure(a,b)
    assert not diff["same_geometry"] and diff["same_rgb"]
    assert diff["mask_overlap"]==0 and diff["centroid_px"]==3
    assert diff["camera_mm"]==pytest.approx(14) and diff["angle_deg"]==pytest.approx(90)
    with pytest.raises(ValueError):
        study.exposure(a,dict(b,K=np.eye(3)*2))
