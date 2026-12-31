"""Nominal L1 transport and its candidate detour. No simulated interventions."""

import json

import numpy as np
import pytest

from ambench_harness.x650 import carry_variant, delivery
from ambench_harness.x650.model import X650Model


def nominal(*, view=False, span=1., grasp=True):
    start = np.array([-.36, -.51, 1.65])
    center = np.array([-.46, -.47, .95])
    destination = center + span*np.array([.6, .8, 0.])
    destination[2] = .932
    new_view = dict(position=start+[0., .02, .01], yaw=-.17) if view else None
    candidate = dict(center=center, yaw=.28) if grasp else None
    return delivery.trajectory(X650Model("tilt"), start, delivery.ARM, candidate, destination, view=new_view)


@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize("offset", [.08, -.08, .04, 0.])
def test_only_horizontal_normal_motion_changes(view, offset):
    plan = nominal(view=view)
    original = [a.copy() for a in plan]
    modified = carry_variant.apply(plan, offset_m=offset)
    t, phase, p, v, yaw, grip = modified
    for old, before, new in zip(plan, original, modified, strict=True):
        assert not np.shares_memory(old, new)
        np.testing.assert_array_equal(old, before)
        outside = (t < 19.) | (t > 30.25)
        np.testing.assert_array_equal(new[outside], old[outside])
    for k in (0, 1, 4, 5):
        np.testing.assert_array_equal(plan[k], modified[k])
    dp, dv = p-plan[2], v-plan[3]
    assert np.max(abs(dp[:, 2])) == np.max(abs(dv[:, 2])) == 0.
    np.testing.assert_allclose(dp @ [.6, .8, 0.], 0., atol=1e-12)
    np.testing.assert_allclose(dv @ [.6, .8, 0.], 0., atol=1e-12)
    np.testing.assert_allclose(dp[2955], np.array([-.8, .6, 0.])*offset, atol=1e-12)
    np.testing.assert_allclose(v, np.gradient(p, 1./delivery.HZ, axis=0), atol=1e-12)
    assert np.max(np.linalg.norm(v[phase == 1], axis=1)) <= .15
    metrics = carry_variant.geometry(plan, offset_m=offset)
    assert metrics["unchanged_prefix_ticks"] == 2280
    assert metrics["midpoint_offset_m"] == pytest.approx(offset)
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("offset", [np.nan, np.inf, -.081, .081, True, ".08"])
def test_protocol_rejects_bad_offsets(offset):
    with pytest.raises(ValueError, match="offset"):
        carry_variant.apply(nominal(), offset_m=offset)


def test_rejects_view_only_reapplied_or_overspeed_paths():
    with pytest.raises(ValueError, match="nominal grasp"):
        carry_variant.apply(nominal(view=True, grasp=False))
    with pytest.raises(ValueError, match="horizontal carry"):
        carry_variant.apply(carry_variant.apply(nominal()))
    with pytest.raises(ValueError, match="speed"):
        carry_variant.apply(nominal(span=1.15))


@pytest.mark.parametrize("index", range(6))
def test_rejects_malformed_references(index):
    plan = nominal()
    plan[index][2570] += 1
    with pytest.raises(ValueError):
        carry_variant.apply(plan)


def test_offline_check_does_not_invent_a_path_for_rejected_observation(tmp_path, monkeypatch):
    from ambench_harness.x650 import check_l1
    (tmp_path/"case.json").write_text(json.dumps(dict(job="A1", seed=201)))
    monkeypatch.setattr(check_l1, "check_episode", lambda _: dict(outcome="no_grasp", viewpoint_tick=630))
    report = carry_variant.verify(tmp_path)
    assert not report["variant_physically_tested"]
    assert report["records"] == [dict(job="A1", seed=201, geometry=None, view_tick=630,
                                      excluded="no_grasp_plan")]
    monkeypatch.setattr(check_l1, "check_episode", lambda _: dict(carry_offset_m=.08))
    with pytest.raises(ValueError, match="nominal baseline"):
        carry_variant.verify(tmp_path)
