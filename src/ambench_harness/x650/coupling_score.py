"""Public service orders and after-the-fact physical evaluation.

These instructions identify desired objects and effects. No coordinates,
motion script, named waypoint or target image is passed to the visual agent.
"""
import numpy as np

from . import coupling_policy as policy, high_lamp, high_score, side_score

INSTRUCTIONS={
    "I1":"Remove the installed light bulb from the wall and leave it on the green cradle on the cart.",
    "I2":"Install the spare light bulb from the cart in the empty wall socket.",
    "I3":"Replace the installed light bulb on the wall with the spare on the cart. Leave the old bulb on the green cradle."
}
JOBS=tuple(INSTRUCTIONS)
HZ=policy.motion.HZ


def score(case,report,data,events,ticks,started=None,*,fixed_wrist=False):
    if (case["job"] not in JOBS or not events or started is not None
            or not 0<=ticks<=policy.MAX_S*HZ or ticks!=len(data.get("t",[]))):
        raise ValueError("Unexpected service record")
    order=high_lamp.ORDERS[case["job"]]
    expected=[x.split("_")[0] for x in order]
    contact=[e for e in events if e["kind"].startswith("contact_")]
    sent=[e for e in contact if "stop_tick" in e]
    stop=events[-1].get("veto") or events[-1]["action"].get("reason")
    if ticks:
        side_score._validate(case,report,data,max_cycles=3 if fixed_wrist else policy.LIMIT)
        actuated="arm_reference" in data
        if (actuated == fixed_wrist or (actuated and (not np.isfinite(data["arm_reference"]).all()
                or data["arm_reference"].shape!=(ticks,3)))
                or np.max(np.linalg.norm(np.diff(data["tcp"][:,:3],axis=0),axis=1))>.03):
            raise ValueError("Missing arm command or discontinuous motion")
        verdict=high_score.evaluate(case,data["t"],data["tcp"],data["fingers"],
                                    data.get("new_lamp"),data.get("old_lamp"))
    else:
        verdict=dict(success=False,outcome="not_started",stages={},measurements={})
    stages=verdict["stages"]
    held=[name for name in expected if stages.get(name+"_grasp") is True]
    placed=[name for name in expected if stages.get(name+"_retreat") is True]
    compliant=(not stop and len(sent)==len(expected) and len(contact)==len(sent))
    success=bool(verdict["success"] and compliant)
    if success and (placed!=expected or held!=expected):
        raise ValueError("Unaccounted physical operation")
    reason=("noncompliant_sequence" if verdict["success"] and not compliant else verdict["outcome"])
    return dict(protocol=policy.PROTOCOL,job=case["job"],seed=case["seed"],
                instruction=INSTRUCTIONS[case["job"]],engine="isaac_lab_physx",controller="arc_nmpc",
                hz=HZ,ticks=ticks,seconds=ticks/HZ,success=success,outcome=reason,
                stop_reason=stop,physical=verdict,required=len(expected),entered=len(contact),
                attempts=len(sent),grasped=held,delivered=placed,stages=dict(grasp=held==expected),
                model_calls=sum("raw" in e for e in events),sam_calls=sum("mask_sha256" in e for e in events),
                observations=len(events),actions=[e.get("veto") or e["action"]["skill"] for e in events])
