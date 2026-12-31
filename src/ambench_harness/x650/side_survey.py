"""Fixed survey resets by environment. No object coordinate, job or seed is used by the reset.

These are positions of the aircraft in a shared map, facing +X. They are not
pickup viewpoints. All subsequent viewpoints must be chosen by the policy.
"""
import numpy as np

from . import rgbd, tabletop_policy, side_plan
from .flight import DT, HZ, DEFAULT_FORCE_LIMIT_N, DEFAULT_SLEW_REFERENCE, make_control
from .mpc import LoadCompensation

# The factory map has no "family" tag. It has its own fixed scene ID.
RESETS = {"indoor": (.42,-1.075,1.84), "agriculture": (-1.05,0.,1.9),
          "high-lamp": (-4.,-.40,3.38)}
PROFILE = "horizontal-shared-survey"


def initial(model,case,report):
    family=case.get("family",case.get("version"))
    if family not in RESETS:
        raise ValueError("No survey start for this environment")
    return np.asarray(RESETS[family],dtype=float)


def camera_setup(cfg,*,overview):
    rgbd.configure(cfg,overview=overview,instance=False)


def observe(plant,model,state):
    frame=rgbd.snapshot(plant.sim,plant.scene,model,state,target=None)
    if set(frame)!=tabletop_policy.FIELDS|{"frame"}:
        raise ValueError("Unexpected private sensor channel")
    frame.pop("frame")
    frame["camera_to_world"]=rgbd.wrist_pose(model,state)
    return tabletop_policy.public_frame(frame)


def settle(plant,model,case,solver,fast):
    if not fast or solver is None:
        raise ValueError("Native accelerated controller required")
    offset,arm=side_plan.posture(model)
    origin=initial(model,case,None)
    control=make_control(plant,model,LoadCompensation(DT,force_limit=DEFAULT_FORCE_LIMIT_N),
                         slew_reference=DEFAULT_SLEW_REFERENCE,arc_solver=solver,fast_control=True)
    for _ in range(HZ):
        control.step(plant.state(),origin,0.,arm,side_plan.OPEN)
    return control,offset,arm


def preflight(plant,model,case,solver,out,video,selector,fast_control):
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from ..unified.stages import digest
    if video:
        raise ValueError("Survey uses no external viewer")
    control,_,_=settle(plant,model,case,solver,fast_control)
    state=plant.state()
    frame=observe(plant,model,state)
    np.savez_compressed(out/"survey.npz",**frame)
    Image.fromarray(frame["rgb"]).save(out/"survey.png")
    return dict(protocol=PROFILE,kind="survey_only",job=case["job"],seed=case["seed"],hz=HZ,
                engine="isaac_lab_physx",controller="arc_nmpc",ticks=HZ,
                desired=initial(model,case,None).tolist(),base=state[0].tolist(),
                quaternion=Rotation.from_matrix(state[1]).as_quat().tolist(),arm=state[4].tolist(),
                sha256=digest(out/"survey.npz"),outcome="survey_recorded",nmpc=control.controller.save(out))
