"""Joint audit checks. Synthetic values here are not robot results."""
import pytest

from scripts import compare_x650_recovery as m


def case(seed, agent, condition, skill, valid=True, delivered=True, matched=True):
    return m._row(seed, condition, agent, dict(directory="item_0001", excluded=None,
        first=dict(verified=True,offset_xy_m=[0., -.26]), action=dict(skill=skill),
        decision=dict(valid=valid, response=dict(raw=skill,inference_s=.12)),
        decision_wall_s=.15, final=dict(intervened=skill=="translate", recovered=delivered,
        success=delivered, outcome="test")), matched)


def test_gain_regression_and_empty_evidence():
    summary = m.paired([False, True, False, True], [True, False, False, True])
    assert (summary["gained"], summary["lost"]) == (1,1)
    assert summary["both_fail"] == summary["both_succeed"] == 1
    assert summary["net_gain"] == 0 and summary["two_sided_p"] == 1.
    assert m.paired([],[])["net_gain"] is None
    assert m.rate(0,0)["ci95"] is None
    assert m.rate(10,10)["ci95"][0] < .7
    assert m.paired([False]*10, [True]*10)["two_sided_p"] == pytest.approx(2./1024.)
    with pytest.raises(ValueError):
        m.paired([True], [])


def test_one_missing_arm_cannot_be_implicitly_counted_as_failure():
    agents = (*m.AGENTS, "preview")
    rows = [case(1, a, "short", "continue", delivered=False) for a in agents]
    rows.extend(case(2, a, "short", "translate", matched=False) for a in agents)
    with pytest.raises(ValueError):
        m._metrics(rows[1:],agents)
    with pytest.raises(ValueError):
        m._metrics(rows+[rows[1]],agents)
    rows[4] = case(1,"preview","short","translate")
    t = m._metrics(rows,agents)
    assert t["short"]["comparisons"]["preview_vs_harness"]["net_gain"] == 1.
    assert t["short"]["agents"]["preview"]["valid_success"]["n"] == 1
    assert t["nominal"]["agents"]["preview"]["valid_success"]["n"] == 0


def test_invalid_model_choice_not_scored_as_success():
    rows = [case(1, a, "nominal","continue",valid=a!="direct") for a in m.AGENTS]
    cols = m._metrics(rows)["nominal"]["agents"]
    assert cols["direct"]["physical_success"]["success"] == 1
    assert cols["direct"]["valid_success"]["success"] == 0
    assert cols["direct"]["correct_skill"]["success"] == 0


def test_protocols_match_only_if_physics_and_sensors_match():
    a = dict(protocol=m.protocol.PROTOCOL,execution="fresh_kit_per_episode",video=False)
    b = dict(a, protocol=m.recover_vlm.PREVIEW_VERSION, physics_protocol=a["protocol"], model={})
    m._verify_protocol(a,b)
    for bad in (dict(b, video=True),dict(b, protocol="other"),dict(b, device="different")):
        with pytest.raises(ValueError):
            m._verify_protocol(a,bad)
