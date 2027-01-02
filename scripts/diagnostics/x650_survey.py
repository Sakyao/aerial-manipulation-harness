"""Survey preflight only. No grasp action, score or failure recovery is run."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ambench_harness.unified.stages import digest
from ambench_harness.x650 import high_lamp, high_layout, side_survey as survey, side_trial, rgbd, shelf, tabletop_policy
from ambench_harness.x650.grasp_stage_audit import read
from ambench_harness.x650.model import X650Model


def verify(root, *, industrial_layout="fixed"):
    result=read(root/"result.json")
    with shelf.work_orders():
        expected=side_trial.make_case(result["job"],result["seed"],industrial_layout=industrial_layout)
    if result["job"] in high_lamp.ORDERS:
        high_lamp.evidence(root,result["job"],result["seed"],layout=industrial_layout)
    actual=read(root/"case.json")
    if any(actual.get(k)!=v for k,v in expected.items() if k in ("job","seed","target","task","version","destination","targets")):
        raise ValueError("Different work order or fixture")
    model=X650Model("tilt")
    initial=survey.initial(model,expected,None)
    if (not np.array_equal(initial,result["desired"]) or result["sha256"]!=digest(root/"survey.npz")
            or result["kind"]!="survey_only" or "success" in result or result["protocol"]!=survey.PROFILE
            or result["controller"]!="arc_nmpc" or result["engine"]!="isaac_lab_physx"
            or result["outcome"]!="survey_recorded" or result["ticks"]!=result["hz"] or result["hz"]!=survey.HZ):
        raise ValueError("Wrong reset or survey evidence")
    state=(np.array(result["base"]),Rotation.from_quat(result["quaternion"]).as_matrix(),
           None,None,np.array(result["arm"]),None,None)
    with np.load(root/"survey.npz",allow_pickle=False) as raw:
        frame=tabletop_policy.public_frame(dict(raw))
    if (np.linalg.norm(state[0]-initial)>.025 or
            not np.allclose(frame["camera_to_world"],rgbd.wrist_pose(model,state),atol=1.e-6,rtol=0.)
            or not np.allclose(frame["K"],rgbd.wrist_intrinsics(),atol=1.e-3,rtol=0.)):
        raise ValueError("Survey pose or intrinsics mismatch")
    return dict(job=result["job"],seed=result["seed"],sha256=result["sha256"])


def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if args[:1]==["verify"]:
        cli=argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--input",type=Path,required=True)
        cli.add_argument("--industrial-layout",choices=high_layout.PROFILES,default="fixed")
        params=cli.parse_args(args[1:])
        print(verify(params.input,industrial_layout=params.industrial_layout))
        return
    if "--arc-native" not in args or "--fast-control" not in args:
        raise ValueError("Use native ARC")
    with shelf.work_orders():
        return side_trial.main(args,trial=survey.preflight,station=survey.initial,sensor_setup=survey.camera_setup)


if __name__=="__main__":
    main()
