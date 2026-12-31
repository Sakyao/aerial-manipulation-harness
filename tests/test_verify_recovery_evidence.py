"""No simulator or model is invoked. All episode artifacts here are synthetic."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from ambench_harness.recovery import policy
from ambench_harness.recovery.trial import verified_start

audit = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                              "scripts/verify_recovery_evidence.py")))


@pytest.fixture
def source(tmp_path):
    root = tmp_path/"source"
    audit._source(root)
    return root


def test_synthetic_protocol_does_not_publish_a_model_score(monkeypatch):
    def no_model(*args, **kwargs):
        pytest.fail("unexpected model call")

    monkeypatch.setattr(audit.agent.VlmClient, "decide", no_model)
    result = audit.protocol_check()
    assert result["prepares_excluded"] and result["packet_allowlist"] and result["unrealized_excluded"]
    assert not result["physics"] and not result["model_called"]
    assert "archive_scores" not in result


@pytest.mark.parametrize("agent", ["prepare", "feedback"])
def test_late_closure_with_residual_jaw_gap_is_unscored(source, tmp_path, monkeypatch, agent):
    def unreachable(*args, **kwargs):
        pytest.fail("unverified start reached the public interface")

    monkeypatch.setattr(policy, "packet", unreachable)
    root = tmp_path/"unrealized"
    row = audit._exercise(source, root, "missed_pick", agent, empty_gap=.01127)
    detail = audit.inspect_episode(root)
    assert detail["handoff_displacement_mm"] == pytest.approx(0.)
    assert detail["handoff_jaw_mm"] == pytest.approx(11.27)
    assert detail["outcome"] == "disturbance_not_realized"
    assert not detail["actions"] and not detail["scored"] and not detail["verified"]
    assert row["success"] is row["recovered"] is row["scored_s"] is None
    with pytest.raises(ValueError, match="Unqualified"):
        verified_start(audit.cli.worker_folder(root), audit.Scenario(source, "missed_pick"))
    summary = audit.summarize([root])
    assert summary["excluded"] == {"disturbance_not_realized": 1} and summary["common_starts"] == 0
    if agent == "feedback":
        assert summary["by_agent"][agent]["all"]["recovery"] == dict(count=0, n=0, rate=None)


@pytest.mark.parametrize("kind", ["after_pick", "missed_pick", "after_transport", "off_target"])
def test_detection_is_not_enough_to_award_delivery(tmp_path, source, monkeypatch, kind):
    label = audit.Scenario(source, kind).label
    monkeypatch.setattr(policy, "decide", lambda *args: dict(diagnosis=label, skill="finish"))
    root = tmp_path/"trial"
    row = audit._exercise(source, root, kind, "feedback")
    assert row["physical_start_verified"] and row["scored"] and row["success"] is False
    assert audit.inspect_episode(root)["actions"] == 1
    m = audit.summarize([root])["by_agent"]["feedback"]["all"]
    assert m["completion_after_deviation"]["count"] == 0
    if label == "normal":
        assert m["recovery"]["rate"] is None and m["false_alarm"]["n"] == 1
    else:
        assert m["diagnosis"]["count"] == 1 and m["recovery"]["count"] == 0


def test_invalid_policy_response_is_a_scored_failure(tmp_path, source, monkeypatch):
    monkeypatch.setattr(policy, "decide", lambda *args: dict(skill="reset"))
    root = tmp_path/"invalid"
    audit._exercise(source, root, "missed_pick", "feedback")
    row = audit.inspect_episode(root)
    assert row["scored"] and not row["actions"] and row["outcome"] == "invalid_agent_response"
    m = audit.summarize([root])["by_agent"]["feedback"]["all"]
    assert m["abstention"]["count"] == 1 and m["completion_after_deviation"]["rate"] == 0.


@pytest.mark.parametrize("damage", ["mask", "oracle", "future", "action", "history", "arm", "label"])
def test_private_or_noncausal_fields_rejected(tmp_path, source, damage):
    root = tmp_path/"trial"
    audit._exercise(source, root, "missed_pick", "feedback")
    path = audit.cli.worker_folder(root)/"view_00.json"
    obs = audit.read(path)
    if damage == "label":
        obs["ground_truth"] = "empty"
    elif damage == "mask":
        obs["wrist"]["instance_mask"] = [1]
    elif damage == "oracle":
        obs["robot"]["object_pose"] = [0.]*7
    elif damage == "future":
        obs["history"][-1]["ago_s"] = -.1
    elif damage == "action":
        obs["prior_actions"] = [dict(skill="finish")]
    elif damage == "history":
        obs["history"][2]["command"][0] += .01
    else:
        obs["robot"]["arm_joint_pos"][2] += .02
    audit.save(path, obs)
    with pytest.raises(ValueError):
        audit.inspect_episode(root)


def test_archive_does_not_overrule_catalogue_mismatch_or_checksum(tmp_path, source):
    assert audit.inspect_expert(source)["catalogue_matches"]
    path = source/"manifest.json"
    manifest = audit.read(path)
    audit.save(path, dict(manifest, task_catalogue="older"))
    report = audit.inspect_expert(source)
    assert not report["catalogue_matches"] and report["nominal_command_suffixes_checked"] == 2
    with pytest.raises(ValueError):
        audit.Scenario(source, "after_pick")
    next(source.rglob("trajectory.npz")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        audit.inspect_expert(source)


def test_full_schedule_pairs_and_declared_denominators(tmp_path, source):
    suites = [tmp_path/"original", tmp_path/"correction"]
    for name, suite in zip(("continue", "feedback"), suites, strict=True):
        keys = []
        kinds = ["after_pick", "missed_pick"]
        if name == "feedback":
            kinds.reverse()
        for i, kind in enumerate(kinds):
            peer = tmp_path/kind
            if not peer.exists():
                audit._exercise(source, peer, kind, "prepare")
            row = audit._exercise(source, suite/f"item_{i:04}", kind, name, str(audit.cli.worker_folder(peer)))
            keys.append(row["key"])
        audit.save(suite/"schedule.json", keys)
    paths = audit.scheduled_runs(suites)
    assert all(audit.inspect_episode(p)["peer_checked"] for p in paths)
    summary = audit.summarize(paths)
    assert summary["common_starts"] == 2
    for name, group in summary["by_agent"].items():
        counts = group["common"]
        assert counts["nominal_completion"]["count"] == 1
        assert counts["detection"]["n"] == counts["recovery"]["n"] == 1
        assert counts["completion_after_deviation"]["count"] == (1 if name == "feedback" else 0)
    view = audit.cli.worker_folder(paths[0])/"view_00.json"
    original = audit.read(view)
    audit.save(view, dict(original, instruction="This item is normal"))
    with pytest.raises(ValueError, match="public plans"):
        audit.scheduled_runs(suites)
    audit.save(view, original)
    audit.save(suite/"schedule.json", keys[::-1])
    with pytest.raises(ValueError, match="order"):
        audit.scheduled_runs(suites)
    (suite/"item_0001").rename(suite/"missing")
    audit.save(suite/"schedule.json", keys[:1])
    with pytest.raises(ValueError, match="scheduled starts"):
        audit.scheduled_runs(suites)
    with pytest.raises(ValueError, match="paired"):
        audit.scheduled_runs([suite])
