"""Synthetic pose checks and USD structure only. No simulated trial scores."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.diagnostics import x650_contact_probe as probe
from ambench_harness.x650 import high_lamp as scene


def test_peak_even_if_body_resettles():
    trace = np.zeros((4, 7))
    trace[:, 3:] = Rotation.from_euler("x", [[7.], [7.], [16.], [7.]], degrees=True).as_quat()
    trace[1, 3:] *= -1
    trace[2, :3] = [0., .003, .004]
    assert probe.summarize(trace) == pytest.approx(dict(
        max_deg=9., final_deg=0., max_mm=5., max_step_deg=9., peak_tick=2))


@pytest.mark.parametrize("trace", [[], [[0.]*7], np.zeros((2, 7)), np.ones((2, 7)), np.full((2, 7), np.nan)])
def test_invalid_trace_is_not_normalized_away(trace):
    with pytest.raises(ValueError):
        probe.summarize(trace)


def test_stationary_ablation_preserves_axis_radius_and_span():
    pytest.importorskip("pxr")
    from pxr import UsdGeom, UsdPhysics
    case = scene.make_case("I3", 112)
    stage = scene.build(case)
    posts = [p for p in stage.Traverse() if p.IsA(UsdGeom.Capsule) and p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(posts) == 6 and not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    assert probe.probe_shapes(stage, 0, True) == []
    def dims(p, rounded):
        tube = (UsdGeom.Capsule if rounded else UsdGeom.Cylinder)(p)
        radius = tube.GetRadiusAttr().Get()
        assert radius == pytest.approx(.004)
        assert p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI)
        length = tube.GetHeightAttr().Get() + (2*radius if rounded else 0.)
        return length, tube.GetLocalTransformation()
    before = {str(p.GetPath()):dims(p, True) for p in posts}
    assert sorted(v[0] for v in before.values()) == pytest.approx([.032]*4 + [.053]*2)
    assert set(probe.probe_shapes(stage, 0, False)) == set(before)
    for key, (extent, pose) in before.items():
        length, transform = dims(stage.GetPrimAtPath(key), False)
        assert length == pytest.approx(extent) and transform == pose
    assert {p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)} == set(case["objects"])
    with pytest.raises(ValueError, match="Unexpected diagnostic"):
        probe.probe_shapes(stage, 0, False)
