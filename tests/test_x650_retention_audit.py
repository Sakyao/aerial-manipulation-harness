"""Synthetic kinematics. These are not physics results."""
import numpy as np
import pytest

from ambench_harness.x650 import high_score
from scripts.diagnostics import x650_retention_audit as audit


def signals(offset=.006):
    n=320
    t=np.arange(n)/120
    body=np.tile(np.array([1.,.25,1.,0.,0.,0.,1.]),(n,1))
    body[:,2]+=np.clip((t-.65)*.12,0.,.14)
    tool=body.copy()
    tool[:,3:]=high_score.tool_rotation.as_quat()
    tool[:,:3]-=high_score.tool_rotation.apply([.003,0.,offset])
    fingers=np.full((n,2),.0193)
    fingers[:40]=.031
    return dict(t=t,tcp=tool,body=body,fingers=fingers,opening=.0014,source=body[0,:3].copy(),
                axis=[0.,0.,1.],width=.04)


def test_outside_pose_is_distinct_from_no_extraction():
    nominal=audit.trace(**signals())
    assert nominal["co_motion"] and nominal["diagnosis"]=="within_axial_limit"
    offset=audit.trace(**signals(.018))
    assert offset["co_motion"] and offset["diagnosis"]=="axial_offset_outside_pose"
    assert np.isclose(offset["offset_at_closure_mm"],18.) and offset["scored_pose_candidate_s"] is None
    assert offset["peak_drift_mm"]<1.e-6


@pytest.mark.parametrize("failure",["open","drop","late","drift","wrong_axis","never_open","reclose","too_short"])
def test_co_motion_has_a_strict_first_interval(failure):
    data=signals()
    if failure=="open":
        data["fingers"][:]=.031
    if failure=="drop":
        data["body"][145:,2]=.15
    if failure=="late":
        data["fingers"][:210]=.031
    if failure=="drift":
        data["tcp"][140:,0]+=.025
    if failure=="wrong_axis":
        data["axis"]=[1.,0.,0.]
    if failure=="never_open":
        data["fingers"][:]=.0193
    if failure=="reclose":
        data["fingers"][65:69]=.031
    if failure=="too_short":
        data["body"][200:,2]=1.04
    assert not audit.trace(**data)["co_motion"]


def test_rejects_time_discontinuity():
    d=signals()
    d["t"][1]=1.5
    with pytest.raises(ValueError,match="series"):
        audit.trace(**d)


def test_cannot_substitute_unknown_or_duplicate_rows():
    with pytest.raises(ValueError):
        audit.audit(None,"mask",[1,1])
    with pytest.raises(ValueError):
        audit.audit(None,"other",[1])
