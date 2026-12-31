"""Synthetic traces only. No simulator or local research archive required."""
import copy

import numpy as np
import pytest

from scripts import verify_stage_evidence as audit


def data(n=32):
    a = {k: np.zeros((n, *shape)) for k, shape in audit.SHAPES.items()}
    a["time_s"] = np.arange(n)/audit.HZ
    for key in ("command", "tool_pose"):
        a[key][:, 3] = 1
    for key in ("object_quat", "base_quat"):
        a[key][:, 0] = 1
    a["object_m"][:] = audit.TIP
    return a


def pair():
    a = data()
    manifest = dict(room={}, cases=[{}], task_catalogue="same", run_type="expert_demo",
                    stage_eval=dict(stages=list(audit.STAGES), motion={}))
    origin = dict(method="geometry", target="x", trajectory_sha256="source",
                  stages=dict.fromkeys(audit.STAGES, True), eligible_starts={"transport": True})
    source = audit.Run("source", manifest, {}, origin, [(origin, a, {"carry": 18})], ["x"])
    report = audit.compare(a, a)
    report.update(prerequisites={"grasp": True}, source_sha256="source")
    spec = dict(manifest, run_type="stage_replay", stage_eval=dict(stages=["transport"], motion={}))
    row = dict(evaluated_stages=["transport"], warmup_s=18/audit.HZ, scored_s=13/audit.HZ,
               trajectory_sha256="replay", diagnostics=dict(replay=report), success=True,
               stages=dict(grasp=None, transport=True, place=None, retreat=None))
    run = audit.Run("test", spec, {}, row, [(row, copy.deepcopy(a), {"warmup": 0, "carry": 18})], ["x"])
    return run, source


def test_prefix_is_required_but_the_new_policy_can_change_the_suffix():
    run, source = pair()
    assert audit.replay(run, source)["exact_through_end"]
    run.cycles[0][1]["object_m"][-1, 0] += .03
    assert not audit.replay(run, source)["exact_through_end"]
    run.cycles[0][1]["command"][1, 0] += .001
    with pytest.raises(ValueError, match="prefix"):
        audit.replay(run, source)


@pytest.mark.parametrize("change", ["version", "source", "precondition", "sample", "clock", "error"])
def test_rejects_forged_handoff_even_with_logged_pass(change):
    run, source = pair()
    report = run.trial["diagnostics"]["replay"]
    if change == "version":
        run.manifest["task_catalogue"] = "different"
    elif change == "source":
        report["source_sha256"] = "unrelated"
    elif change == "precondition":
        report["prerequisites"]["grasp"] = False
    elif change == "sample":
        run.cycles[0][1]["object_m"][6, 1] += .004  # first of the 13 handoff samples
    elif change == "clock":
        run.trial["warmup_s"] = 0
    else:
        report["errors"]["jaw_m"] = .001
    with pytest.raises(ValueError):
        audit.replay(run, source)


def test_digest_and_clock_checked_separately(tmp_path):
    a = data()
    path = tmp_path/"trajectory.npz"
    np.savez(path, **a)
    row = dict(trajectory=path.name, trajectory_sha256=audit.digest(path),
               warmup_s=0, scored_s=a["time_s"][-1])
    audit.trace(path, row)
    a["time_s"][5] += 1/audit.HZ
    np.savez(path, **a)
    with pytest.raises(ValueError, match="checksum"):
        audit.trace(path, row)
    row["trajectory_sha256"] = audit.digest(path)
    with pytest.raises(ValueError, match="120 Hz"):
        audit.trace(path, row)


def test_signed_terms_rotate_initial_grip_and_separate_drift():
    a = data()
    a["object_m"][1] += [.01, 0, 0]
    a["tool_pose"][15, 3:] = np.array([1, 0, 0, 1]) / np.sqrt(2)
    a["tool_pose"][15, :3] = [.184, -.18, 0]
    a["object_m"][15] = [.182, .01, 0]
    t = audit.handoff(a, {"carry": 1, "lower": 15}, audit.TIP)["xy_mm"]
    np.testing.assert_allclose(t["pick_offset"], [0, 10], atol=1e-8)
    np.testing.assert_allclose(t["relative_change"], [-2, 0], atol=1e-8)
    np.testing.assert_allclose(t["tip_error"], [4, 0], atol=1e-8)
    np.testing.assert_allclose(t["object_error"], [2, 10], atol=1e-8)
    with pytest.raises(ValueError, match="nominal tip"):
        audit.handoff(a, {"carry": 1, "lower": 15}, np.zeros(3))


def test_multitarget_failures_and_unstarted_targets_are_not_upstream_successes():
    first = dict(stages=dict.fromkeys(audit.STAGES, True), success=True, target="first",
                 outcome="delivery_success", trajectory_sha256="a")
    second = dict(stages=dict(grasp=False, transport=None, place=None, retreat=None),
                  success=False, target="second", outcome="no_grasp", trajectory_sha256="b")
    run = audit.Run("three", {}, {"destination": audit.TIP}, dict(first, success=False),
                    [(first, data(), {"carry": 1, "lower": 20}), (second, data(1), {"pick": 0})],
                    ["first", "second", "third"])
    result = audit.summarize([run])
    assert (result["completed"], result["started"], result["not_started"]) == (0, 2, 1)
    assert result["scores"]["grasp"] == {"passed": 1, "eligible": 2}
    assert result["scores"]["transport"] == {"passed": 1, "eligible": 1}
    second["stages"]["transport"] = False
    with pytest.raises(ValueError, match="denominator"):
        audit.summarize([run])
