"""In-memory tabletop scene, no simulator, model weights or scene ground truth in decisions."""
from functools import partial
import inspect
import json

import numpy as np
import pytest

from ambench_harness.x650 import tabletop_policy as p, tabletop_wire as wire, tabletop_trial as trial
from ambench_harness.x650.model import X650Model
from scripts import x650_tabletop as cli


def survey():
    y, x = np.indices((384, 384))
    z = np.zeros_like(x, dtype=float)
    z[np.hypot(x-302, y-192) < 8] = .056
    a = np.maximum(abs(x-82), abs(y-192))
    z[a <= 32] = .027
    z[a <= 29] = .012
    T = np.diag([1., -1., -1., 1.])
    T[:3, 3] = [.45, -.85, 2.4]
    return dict(rgb=np.repeat((z*1000).astype(np.uint8)[..., None], 3, axis=2),
                depth=1.4-z, K=np.array([[300.,0,192.],[0,300.,192.],[0,0,1.]]), camera_to_world=T)


def test_same_calibration_and_shifted_support_change_both_observed_goals():
    frame = survey()
    a = p.locate(frame, "depth")
    assert np.allclose([a["support_z"], a["receiver_floor"], a["source_top"]], [1.,1.012,1.056])
    assert a["source_xy"][0] > a["receiver_xy"][0]
    shift = np.array([.13,-1.9,.37])
    frame["camera_to_world"][:3,3] += shift
    b = p.locate(frame, "depth")
    for k in ("receiver_xy","source_xy"):
        np.testing.assert_allclose(np.subtract(b[k],a[k]),shift[:2])
    assert b["receiver_floor"]-a["receiver_floor"] == pytest.approx(shift[2])
    model = X650Model("tilt")
    np.testing.assert_allclose(p.approach(model,b)-p.approach(model,a),shift)


@pytest.mark.parametrize("key", ["job","seed","instance","mask","layout","case","destination",
                                   "target","score","reward","success","goal_tcp_m","truth"])
def test_reject_private_sensors_and_headers(key):
    frame = survey()
    with pytest.raises(ValueError, match="sensor fields"):
        p.locate(dict(frame, **{key:1}), "depth")
    header = dict(kind="survey", mode="depth", reply=None)
    with pytest.raises(ValueError, match="inputs"):
        wire.request(dict(header, **{key:1}), dict(frame, base=np.zeros(3)))
    with pytest.raises(ValueError, match="inputs"):
        wire.request(header, dict(frame, base=np.zeros(3), **{key:1}))


@pytest.mark.parametrize("answer", ["[]", "I do not know", "[200,500,790,500]", "[1300,123,0,0]",
                                    "[200,500,200,500]", "[true,0,100,0]","[1,2,3,4]"])
def test_wrong_model_reply_cannot_fall_back_to_unique_depth_proposals(answer):
    assert p.locate(survey(),"depth")
    with pytest.raises(p.Abstain):
        p.locate(survey(),"vlm",answer)


def test_real_ipc_and_parser_have_no_simulator_metadata():
    frame = survey()
    header = dict(kind="survey", mode="vlm", reply="[789, 500, 214, 500]")
    result, data = wire.request(header, dict(frame, base=np.array([0.,0.,2.])))
    assert result["skill"] == "approach" and data["commands"].shape[1] == 8
    assert set(result["localization"]) == wire.LOC
    assert np.max(np.linalg.norm(data["commands"][:,3:6], axis=1)) <= p.SPEED
    assert result["localization"]["points"] == [[302,192],[82,192]]
    command = p.approach(X650Model("tilt"), result["localization"])
    np.testing.assert_allclose(command, data["commands"][-1,:3])
    assert "side_plan" not in inspect.getsource(p) and "workcell" not in inspect.getsource(p)


@pytest.mark.parametrize("condition,response,n", [
    ("nominal","single",1), ("nominal","feedback",1),
    ("interrupted","single",1), ("interrupted","feedback",2)])
def test_only_policy_can_call_replan_no_grasp_retry_or_true_condition(condition,response,n):
    position = np.array([0., 0., 2.])
    history = []
    def invoke(header, array):
        assert "condition" not in header and "condition" not in array
        if header["kind"] == "acquire":
            return dict(skill="stop", reason="diagnostic_rejection"), {}
        return wire.evaluate(X650Model("tilt"), header, array)

    def act(commands, phase):
        nonlocal position
        assert np.all(phase == -1)
        history.append(commands)
        position = commands[-1,:3]
    events, start, mask = trial._protocol(("depth",response,condition), lambda *args:survey(),
        lambda:position, act, invoke, lambda *_: pytest.fail("Unexpected inference"))
    assert len(history) == n and start is mask is None
    assert sum(r["action"]["skill"] == "replan" for r in events) == n-1
    assert events[-1]["action"]["reason"] == "diagnostic_rejection"


def test_no_hidden_approach_on_bad_vlm_and_no_partial_actions():
    def fail(*args):
        pytest.fail("Unexpected motion")
    events, step, mask = trial._protocol(("vlm","feedback","nominal"),lambda *_:survey(),
            lambda:np.array([0.,0.,2.]),fail,partial(wire.evaluate,X650Model("tilt")),lambda rgb:"[]")
    assert events == [dict(tick=0, action=dict(skill="stop", reason="model_abstained"))]
    assert step is mask is None


def test_gpu_separation_and_complete_factorial(tmp_path, capsys):
    args = ["run","--gpu","0","1","--kit-roots",str(tmp_path/"kit"),"--seed","1851","1852",
            "--modes","vlm","depth","--conditions","nominal","interrupted",
            "--responses","single","feedback","--arc-solver",str(tmp_path/"build"),
            "--output",str(tmp_path/"out"),"--dry-run","--model",str(tmp_path)]
    (tmp_path/"config.json").write_text("{}")
    with pytest.raises(SystemExit):
        cli.main(args+["--model-gpu","1"])
    assert cli.main(args+["--model-gpu","2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["cells"]) == len(set(map(tuple,plan["cells"]))) == 32
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize("delta", [.38, .607, 1.1])
@pytest.mark.parametrize("shift", [-.8, 0., 2.])
def test_dominant_floor_without_affordances_does_not_hide_work_surface(delta, shift):
    frame = survey()
    expected = p.locate(frame, "depth")
    frame["camera_to_world"][2,3] += shift
    # Only a narrow middle band of the table remains in view.
    frame["depth"][:135] += delta
    frame["depth"][248:] += delta
    seen = p.locate(frame, "depth")
    assert seen["support_z"] == pytest.approx(expected["support_z"]+shift)
    for key in ("source_xy", "receiver_xy"):
        np.testing.assert_allclose(seen[key], expected[key])
    _, proposals = p.candidates(frame, observed_support=seen["support_z"])
    assert len(proposals) == 2


def test_two_work_surfaces_each_with_both_roles_are_ambiguous():
    frame = survey()
    frame["depth"][:192] = survey()["depth"][96:288]
    frame["depth"][192:] = survey()["depth"][96:288]+.34
    with pytest.raises(p.Abstain, match="ambiguous_support"):
        p.locate(frame, "depth")


def test_same_plane_distractor_requires_a_real_disambiguating_point():
    frame = survey()
    frame["depth"][145:154, 230:241] -= .04
    with pytest.raises(p.Abstain, match="ambiguous_pickup"):
        p.locate(frame, "depth")
    assert p.locate(frame, "vlm", "[788,501,214,501]")["points"][0] == [302, 192]


def test_cross_platform_clearance_roundoff_cannot_change_labels_counts_or_commands():
    row = dict(clearance_m=.08370660638740471, success=True, seconds=21., model_calls=1)
    record = dict(rows=[row], summary=dict(success=1))
    changed = dict(row, clearance_m=float(np.nextafter(row["clearance_m"], 0.)))
    cli.compare_summary(record, dict(record, rows=[changed]))
    for alteration in (dict(clearance_m=.08370660638), dict(success=1), dict(model_calls=True),
                       dict(seconds=21.-1e-14), dict(clearance_m=None), dict(clearance_m=float("nan"))):
        with pytest.raises(ValueError):
            cli.compare_summary(record, dict(record, rows=[dict(changed, **alteration)]))
    with pytest.raises(ValueError):
        cli.compare_summary(record, dict(record, rows=[]))
    with pytest.raises(ValueError):
        cli.compare_summary(record, dict(record, summary=dict(success=0)))
