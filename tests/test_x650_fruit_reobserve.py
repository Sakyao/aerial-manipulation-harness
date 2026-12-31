"""Synthetic camera rays and protocol boundaries. No saved trials are needed."""
import numpy as np
import pytest

from ambench_harness.x650 import fruit_reobserve as exp
from scripts import x650_benchmark as batch
from test_x650_side_yaw import MODEL, CENTER, observe

yaw=exp.yaw


def pair(angle):
    old_frame=observe(angle)
    hand=yaw.side.calibrated_hand(MODEL)
    raw=exp._end_on(MODEL,hand,old_frame)
    view=exp._view(raw,hand)
    new_frame=observe(angle,tcp=view["tcp"],yaw=view["yaw"])
    return hand,raw,view,old_frame,new_frame


@pytest.mark.parametrize("angle", [0,-7,-25,25,35,47,54])
def test_matching_physical_views(angle):
    hand,old,view,_,new_frame=pair(angle)
    assert 2-1e-8<=abs(np.rad2deg(view["yaw"]))<=yaw.PREFERRED_DEG+1e-8
    assert view["diagnostics"]["contour"]["insufficient_for_grasp"]
    fresh=yaw._observe(MODEL,hand,new_frame)
    result=exp._joint(fresh,old,hand)
    assert result["diagnostics"]["sources"]==["current","previous_veto_only"]
    np.testing.assert_allclose(result["center"],CENTER,atol=1e-7)
    assert result["diagnostics"]["outline_reobservation"]["max_center_delta_m"]<=yaw.STEP


def test_observation_only_and_one_closure(monkeypatch):
    hand,old,_,first,second=pair(-7)
    normal=yaw._observe
    def fail_at_first(model,hand,frame):
        # Inject this one estimator fault only on the ordinary first call.
        if frame is first and yaw._contour.__name__=="_contour":
            raise ValueError(exp.REASON)
        return normal(model,hand,frame)
    monkeypatch.setattr(yaw,"_observe",fail_at_first)
    with exp.installed():
        with pytest.raises(ValueError,match="needs_view"):
            yaw.evaluate(MODEL,first)
        v=yaw.plan_view(MODEL,first)
        assert v["diagnostics"]["protocol"]==exp.VERSION
        with pytest.raises(ValueError,match="inconsistent_outline"):
            yaw.evaluate(MODEL,first,previous=first)
        r=yaw.evaluate(MODEL,second,previous=first)
        np.testing.assert_allclose(r["center"],CENTER,atol=1e-8)
    with pytest.raises(ValueError,match="inconsistent_outline"):
        yaw.evaluate(MODEL,first)


def test_no_guard_relaxation(monkeypatch):
    hand,old,view,first,second=pair(25)
    with pytest.raises(ValueError,match="joint_no_baseline"):
        exp._joint(old,old,hand)
    moved=observe(25,center=CENTER+[0,.021,0],yaw=view["yaw"],tcp=view["tcp"])
    with pytest.raises(ValueError):
        exp._joint(yaw._observe(MODEL,hand,moved),old,hand)
    def stop(*args):
        raise ValueError("side_yaw_turn_collision")
    monkeypatch.setattr(yaw,"_turn_clear",stop)
    with pytest.raises(ValueError,match="no_usable_view"):
        exp._view(old,hand)


@pytest.mark.parametrize("why",["side_yaw_truncated_target","side_yaw_unstable_axis","side_yaw_no_candidate",
                               "side_yaw_fragmented_outline","side_yaw_inconsistent_centers"])
def test_different_failure_not_rerouted(monkeypatch,why):
    def block(*args,**kwargs):
        raise ValueError(why)
    monkeypatch.setattr(yaw,"evaluate",block)
    with exp.installed(), pytest.raises(ValueError, match=f"^{why}$"):
        yaw.evaluate(MODEL,{})


def test_direct_decision_unchanged():
    f=observe(0)
    ref=yaw.evaluate(MODEL,f)
    with exp.installed():
        result=yaw.evaluate(MODEL,f)
        np.testing.assert_array_equal(result["center"],ref["center"])
        assert result["yaw"]==ref["yaw"]
        assert result["width"]==ref["width"]


def test_protocol_isolation(monkeypatch, tmp_path):
    def prove(argv):
        assert batch.PROTOCOL["version"]==exp.VERSION and batch.PROTOCOL["retries"]==0
        assert batch.JOBS==exp.JOBS
        cmd=batch._command(dict(kit_root="kit",arc_solver="build",video="all"),tmp_path,"A3",305)
        i=cmd.index("-m")+1
        assert cmd[i:i+3]==[exp.__name__,"_worker","geometry"]
        assert "--video" in cmd and "--fast-control" in cmd
        return 5
    monkeypatch.setattr(batch,"main",prove)
    assert exp.main(["run"])==5
    assert batch.PROTOCOL["version"]=="x650-nine-v1"
    assert exp.v2.VERSIONS["geometry"]=="x650-nine-v2"
    assert len(batch.JOBS)==9
    for method,job in (("mask","A2"),("geometry","K3")):
        with pytest.raises(ValueError):
            exp.main(["_worker",method,"--job",job])
