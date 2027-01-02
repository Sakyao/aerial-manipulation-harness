"""Offline checks of the measurement script, independent of any server runs."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import side_score,side_stages
from scripts.diagnostics import x650_side_diagnostics as diag
from test_x650_side_stages import lamp_exchange


def test_inertia_bound_and_cylinder_are_in_si_units():
    theta = np.arange(16)*np.pi/8
    ring = np.c_[.020*np.cos(theta),.020*np.sin(theta),np.full(len(theta),.032)]
    result = diag._can_properties(np.vstack((ring,-ring)),.005,np.full(3,.01),np.zeros(3))
    assert np.allclose(result["dimensions_mm"],[40.,40.,64.])
    assert result["central_inertia_upper_bound_kg_m2"] == pytest.approx(.005*(.020**2+.032**2))
    assert min(result["authored_over_bound"]) > 1000
    assert result["uniform_cylinder_estimate_kg_m2"] == pytest.approx([2.206666667e-6]*2+[1.e-6])
    assert not result["runtime_inertia_verified"]


def test_motion_window_includes_interior_peak_and_both_endpoints():
    positions = np.zeros((62,3))
    positions[0] = 1.
    positions[1,0] = .002
    angles = np.zeros(len(positions))
    angles[45] = .05
    r=Rotation.from_euler("x",angles[:,None])
    stats = diag._tail(positions,r,61)
    assert stats["peak_translation_mm"] == pytest.approx(2.)
    assert stats["peak_rotation_rad"] == pytest.approx(.05)
    assert not stats["within_motion_limits"]
    assert diag._tail(positions,r,59) is None


def _kitchen(rock):
    case = dict(job="K2",destination=[2.455,-.78,.932])
    name = "/World/cabinet_can"
    scene = dict(anchors={name:[0.,0.,0.]}, rotations={name:[1.,0.,0.,0.]},sizes={name:[.04,.04,.064]})
    phase = np.repeat(["carry","lower","open","retreat"],[12,10,126,126])
    n=len(phase)
    opened = np.isin(phase,["open","retreat"])
    angles = np.zeros(n)
    if rock:
        angles[132:] = .06
    point = np.tile(case["destination"],(n,1))
    point[:,2] += np.where(phase=="carry",.13,.032)
    tcp = point-[.018,0.,0.]
    tcp[phase=="retreat",0] -= .25
    fingers = np.repeat(np.where(opened,.031,.019)[:,None],2,axis=1)
    data = dict(phase=phase,tcp=np.c_[tcp,Rotation.identity(n).as_quat()],fingers=fingers,
                cabinet_can=np.c_[point,Rotation.from_euler("x",angles[:,None]).as_quat()])
    trial = dict(stages=dict(grasp=True),eligible_starts=dict(transport=True,retreat=not rock),
                 max_extraction_m=.14, continuous_hold_s=.8,outcome="fixture",
                 dropped_in_transit=False,disturbed_on_retreat=False)
    item = dict(stages=dict(transport=dict(start_tick=0)), target=name, stop_exclusive=n,
                evidence=dict(transfer=trial))
    return diag._transfer(case,scene,data,item)


def test_temporary_place_confirmation_can_be_revoked_without_missing_the_tray():
    result=_kitchen(True)
    assert result["open"]["min_edge_margin_mm"] > 0 and result["open"]["unsupported_ticks"]==0
    assert result["events_ticks"]["place_confirmations"]==[82]
    assert result["place_resets"][0]["was_confirmed"]
    assert result["place_resets"][0]["rotation_rad"]==pytest.approx(.06)
    assert result["place_resets"][0]["translation_mm"]==0.
    assert result["retreat_check_only"] and not result["placed_at_retreat"]
    assert not result["open"]["last_half_second"]["within_motion_limits"]
    assert _kitchen(False)["placed_at_retreat"]
    json.dumps(result,allow_nan=False)


def test_lamp_recycle_and_install_do_not_share_an_extraction_axis(tmp_path):
    case,data,records=lamp_exchange(tmp_path)
    score=side_score.score(case,case,data)
    items=side_stages._manifest(tmp_path,case,case,data,score,records)
    old,new=[diag._lamp(case,data,item) for item in items]
    assert old["axis"]=="-X" and new["axis"]=="+Z"
    assert not old["final_inserted"] and new["final_inserted"]
    assert new["final_depth_mm"]==pytest.approx(14.8)
    assert new["final_channel_clearance_mm"]==pytest.approx(5.)
    assert old["peak_extraction_in_pick_mm"]==pytest.approx(140.)
    assert new["peak_extraction_in_pick_mm"]==pytest.approx(140.)
