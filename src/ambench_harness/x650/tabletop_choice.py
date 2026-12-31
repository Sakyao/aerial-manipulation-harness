"""Paired language stress test, separate from the nine work orders.

This module belongs to the environment and retrospective judge. Both requests
use the same two free objects and the same camera reset for a given seed.
These labels, object states and audits never enter an observation packet.
"""
import json
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation

from . import check_l1, workcell

PROTOCOL="x650-tabletop-paired-language"
OBJECTS=("/World/meat_can","/World/lemon")
MAX_DISPLACEMENT=.010


def make_case(seed,job):
    if type(seed) is not int or seed<0 or job not in ("K1","A1"):
        raise ValueError("Expected one paired-table request")
    case=workcell.make_case(seed,job)
    rng=random.Random(f"shared-table-{seed}")
    # Two support positions in view, with independent yaw and position jitter.
    # Consecutive odd/even seeds counterbalance which article is farther away.
    xs=[-.54,-.305]
    if seed%2:
        xs.reverse()
    layout={name.split("/")[-1]:[x+rng.uniform(-.019,.019),rng.uniform(-.485,-.375),
                                  .92,rng.uniform(-175.,175.)]
            for name,x in zip(OBJECTS,xs,strict=True)}
    case.update(scene=f"shared_table_{seed}",family="indoor",zone="breakfast",
                id=f"choice-{case['task']}-{seed}",layout=layout,experiment=PROTOCOL)
    return case


def other(case):
    if case.get("experiment")!=PROTOCOL or case["target"] not in OBJECTS:
        raise ValueError("Unexpected shared table")
    name,=[name for name in OBJECTS if name!=case["target"]]
    return name


def add_scene(cfg,sim_utils,case,out,*,prepared):
    from isaaclab.assets import RigidObjectCfg
    report=workcell.add_scene(cfg,sim_utils,case,out,prepared=prepared)
    name=other(case)
    if set(report["objects"])!=set(OBJECTS):
        raise ValueError("Missing independent movable article")
    pos=workcell.root_position(report,name).tolist()
    quat=np.roll(report["rotations"][name],-1).tolist()
    cfg.bystander=RigidObjectCfg(prim_path=name,spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pos),rot=tuple(quat)))
    return report


def record(plant):
    """Private measurement taken beside, never inside, policy decisions."""
    from .isaac_plant import _read
    other=plant.scene["bystander"].data
    return np.stack([plant.stock_pose(),np.r_[_read(other.root_link_pos_w),_read(other.root_link_quat_w)]])


def centers(case,scene,poses):
    result=[]
    for part,name in enumerate((case["target"],other(case))):
        pose=poses[:,part]
        orientation=Rotation.from_quat(pose[:,3:])
        result.append(pose[:,:3]+orientation.apply(scene["anchors"][name]))
    return np.stack(result,axis=1)


def audit(case,scene,events,measured,poses,score):
    """Count a missing action and a disturbed non-target as failures.

    Object identity is assigned only after the unmodified transfer judge
    has finished. The planar association is a diagnostic, never a reward.
    """
    n=len(measured)
    if (poses.shape!=(n+1,2,7) or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:,:,3:],axis=2),1.,atol=1.e-4,rtol=0.)
            or set(scene["objects"])!=set(OBJECTS) or scene["seed"]!=case["seed"]):
        raise ValueError("Missing, nonphysical or unsynchronized object trace")
    if n:
        check_l1._timeline("command-independent article trace",poses[:-1,0],measured[:,1:8])
    pts=centers(case,scene,poses)
    names=[case["target"],other(case)]
    expected=np.array([scene["objects"][name] for name in names])
    if np.max(np.linalg.norm(pts[0]-expected,axis=1))>.02:
        raise ValueError("Initial objects do not match the composed scene")
    delta=np.linalg.norm(pts[:,1]-pts[0,1],axis=1)
    peak=float(np.max(delta))
    selected="absent"
    errors=None
    first=events[0]["action"]
    if first["skill"]=="approach":
        source=np.asarray(first["localization"]["source_xy"])
        if source.shape!=(2,) or not np.isfinite(source).all():
            raise ValueError("Invalid source point")
        distances=np.linalg.norm(pts[0,:,:2]-source,axis=1)
        errors=distances.tolist()
        selected=("target" if distances[0]<distances[1] else "other") if min(distances)<.08 else "unmatched"
    evidence=dict(selected=selected,error_m=errors,other_peak_m=peak,other_final_m=float(delta[-1]),
                  protected=peak<=MAX_DISPLACEMENT,transfer_outcome=score["outcome"],
                  target_delivered=score["success"])
    if peak>MAX_DISPLACEMENT:
        return dict(score,choice=evidence,success=False,outcome="other_article_moved")
    return dict(score,choice=evidence)


def verify_case(folder,case,scene):
    expected=make_case(case["seed"],case["job"])
    from . import tabletop_policy
    expected.update(arm_init_deg=np.rad2deg(tabletop_policy.ARM),finger_init_m=tabletop_policy.OPEN)
    check_l1._match("paired table",case,expected)
    if set(case["layout"])!=set(expected["layout"]) or scene["family"]!="indoor":
        raise ValueError("Unexpected shared layout")
    from ..unified.stages import digest
    if digest(folder/(case["scene"]+".usda"))!=scene["layer_sha256"]:
        raise ValueError("Changed scene layer")


def compare(folder_a,folder_b):
    """Show actual agreement of the two resets, not an assumption from seed."""
    records=[]
    for folder in map(Path,(folder_a,folder_b)):
        case=json.loads((folder/"case.json").read_bytes())
        scene=json.loads((folder/(case["scene"]+".json")).read_bytes())
        verify_case(folder,case,scene)
        with np.load(folder/"survey.npz",allow_pickle=False) as data:
            frame=dict(data)
        poses=np.load(folder/"articles.npy",allow_pickle=False)
        first=centers(case,scene,poses[:1])[0]
        if case["target"]!=OBJECTS[0]:
            first=first[::-1]
        records.append((case,scene,frame,first))
    (a,b,x,u),(c,d,y,v)=records
    if (a["seed"]!=c["seed"] or a["target"]==c["target"] or a["layout"]!=c["layout"]
            or b["objects"]!=d["objects"] or b["rotations"]!=d["rotations"]):
        raise ValueError("Unpaired work orders or geometry")
    flags={k+"_equal":np.array_equal(x[k],y[k],equal_nan=True)
           for k in ("depth","rgb","camera_to_world","K")}
    return dict(seed=a["seed"],**flags,layer_equal=b["layer_sha256"]==d["layer_sha256"],
                rgb_mae=float(np.abs(x["rgb"].astype(float)-y["rgb"]).mean()),
                max_initial_shift_m=float(np.max(np.linalg.norm(u-v,axis=1))))
