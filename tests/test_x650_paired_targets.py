"""Offline fixtures for shared targets. No simulated successes are reported."""
import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.diagnostics import x650_paired_targets as tool
from test_export_x650_benchmark import row, dump
from test_x650_report import archive  # noqa: F401 - shared synthetic benchmark fixture


def _slots(root, job, issue):
    audit = row(root, job, 301, issue)
    folder = Path(audit["directory"])
    trial = tool.export._episode(folder, audit)
    observations = tool._load(folder/"observations.json")
    if issue == "second_refused":
        observations[-1]["refusal"] = "insufficient_bilateral_support"
    targets = tool._targets(trial, audit["score"], tool.side_plan.targets(tool._load(folder/"case.json")),
                            tool._refusal(observations))
    return targets, dict(trial, common=targets[int(job == "I3")])


@pytest.mark.parametrize("job,issue,statuses", [
    ("K3", "door_not_open", ["not_reached"]),
    ("A3", "second_refused", ["delivered", "refused", "not_reached"]),
    ("A3", "detached", ["delivered", "invalid_start", "not_reached"]),
    ("I3", "old_failed", ["delivery_failed", "not_reached"]),
    ("I3", "", ["delivered", "delivered"]),
])
def test_target_denominators(tmp_path, job, issue, statuses):
    slots, trial = _slots(tmp_path, job, issue)
    assert [s["status"] for s in slots] == statuses
    if issue == "second_refused":
        assert slots[1]["views"] == 2 and slots[1]["grasp"] is False
        assert slots[2]["grasp"] is slots[2]["delivered"] is None
        assert tool._loss(trial) == "第2果所在轮未过"
    if issue == "detached":
        assert slots[1]["exposed"] and not slots[1]["eligible"]
        assert slots[1]["grasp"] is None
    if issue == "old_failed":
        assert tool._loss(trial) == "旧灯回收前缀未过"
        assert trial["common"]["number"] == 2
    if job == "K3":
        assert tool._loss(trial) == "开门未过"


def test_old_disturbed_does_not_turn_observed_new_lamp_into_a_grasp_failure():
    names = ["/World/old_lamp", "/World/new_lamp"]
    export = dict(job="I3", success=False, targets=2, entered=1, grasped=1, outcome="old_disturbed_after_release",
                  stages=[["grasp", True]], spans=[dict(target=names[0], views=1),
                  dict(target=names[1], views=1, unscored="old_disturbed_after_release")])
    score = dict(stages=dict(old_grasp=True, recycle=True, old_release=True, old_retreat=False))
    old, new = tool._targets(export, score, names)
    assert old["delivered"] is False and old["grasp"]
    assert new["status"] == "unscored" and new["exposed"] and new["grasp"] is new["delivered"] is None
    assert tool._loss(dict(export, common=new, failed_cycle=1)) == "旧灯事后扰动"
    with pytest.raises(ValueError, match="sequence"):
        tool._targets(export, score, names[::-1])
    refusal = dict(target=names[1], refusal="missing_support")
    _, unscored = tool._targets(dict(export, outcome="no_grasp"), score, names, refusal)
    assert unscored["status"] == "unscored" and unscored["refusal"] == "missing_support"


def test_first_refusal_is_a_view_request_but_time_budget_is_terminal():
    first = dict(first_refusal="more evidence needed", reframe={})
    assert tool._refusal([first]) is None
    stop = dict(decision={}, refusal="pick_time_budget")
    assert tool._refusal([first, stop]) == stop


@pytest.mark.parametrize("outcome", ["protected_fruit_moved", "prior_fruit_outside_bin"])
def test_orchard_verdict_does_not_hide_preclosure_refusal(tmp_path, outcome):
    audit = row(tmp_path, "A3", 301, "second_refused")
    folder = Path(audit["directory"])
    trial = tool.export._episode(folder, audit)
    names = tool.side_plan.targets(tool._load(folder/"case.json"))
    observations = tool._load(folder/"observations.json")
    observations[-1]["refusal"] = "side_yaw_inconsistent_outline"
    trial["outcome"] = audit["score"]["outcome"] = outcome
    slots = tool._targets(trial, audit["score"], names, tool._refusal(observations))
    assert slots[1]["status"] == "refused" and slots[1]["refusal"] == observations[-1]["refusal"]
    assert slots[1]["grasp"] is False and slots[1]["eligible"] and slots[2]["grasp"] is None
    assert trial["outcome"] == outcome
    assert tool._targets(trial, audit["score"], names)[1]["status"] == "grasp_failed"
    with pytest.raises(ValueError, match="nonterminal"):
        tool._refusal(observations + [dict(target=names[2])])
    with pytest.raises(ValueError, match="last exposed"):
        tool._targets(trial, audit["score"], names, dict(observations[-1], target=names[0]))


def test_no_silent_pairing_if_first_lane_or_authored_geometry_changes():
    cases = [tool.check_side.side_trial.make_case(job, 301) for job in ("A2", "A3")]
    objects = {"/World/"+k:v[:3] for k,v in cases[0]["layout"].items()}
    scenes = [dict(objects=deepcopy(objects), sizes=dict.fromkeys(objects, [.1]*3), anchors={}, rotations={},
                   receiver="test", destination=[0,0,0], support_vertices={}, fruit_physics={},
                   fruit_labels={k:"yellow" if k in case["targets"] else "green" for k in objects})
              for case in cases]
    assert tool._shared("A", cases, scenes) == "/World/lemon"
    cases[1]["inspection_lanes"][0] += .2
    with pytest.raises(ValueError, match="fruit or station"):
        tool._shared("A", cases, scenes)
    scenes[1]["objects"]["/World/lemon"][0] += .1
    with pytest.raises(ValueError, match="authored objects"):
        tool._shared("A", cases, scenes)


def test_first_wrist_for_new_lamp_uses_second_cycle_and_not_its_reframe(tmp_path):
    # Generate a pose from the URDF, then verify that a mismatched camera is rejected.
    model = tool.check_l1.X650Model("tilt")
    base = np.array([1., 2., 3., 0., 0., 0., 1.])
    arm = np.zeros(3)
    camera = tool.check_l1.rgbd.wrist_pose(model, (base[:3], np.eye(3), None, None, arm, None, None))
    data = dict(cycle=[0,1,1], phase=["pick"]*3, base=[base]*3, arm=[arm]*3,
                new_lamp=[base, base, base+1])
    observations = [dict(target="/World/new_lamp", tick=k, mask_pixels=1) for k in (1,2)]
    targets = [{}, dict(exposed=True, target="/World/new_lamp")]
    def save():
        np.savez(tmp_path/"wrist_2.npz", frame=1, camera_to_world=camera, mask=np.ones((1,1),bool),
                 depth=np.ones((1,1)), K=np.eye(3))
    save()
    pose = tool._pose(tmp_path, model, data, observations, targets, 1)
    assert pose["tick"] == 1 and np.array_equal(pose["object"], base)
    assert pose["relative"][:3] == pytest.approx(camera[:3,:3].T @ (base[:3]-camera[:3,3]))
    camera[0,3] += .1
    save()
    with pytest.raises(ValueError):
        tool._pose(tmp_path, model, data, observations, targets, 1)


@pytest.mark.parametrize("method", ["geometry", "mask"])
def test_single_group_reader_and_digest_guard(tmp_path, monkeypatch, archive, method):
    # Keep real benchmark summary and source-audit handling. The fixture lacks physical side telemetry.
    root = archive("shard", method)
    version = tool.reports.benchmark.VERSIONS[method]
    with tool.reports._grid(tool.reports.DEFAULT_SEEDS):
        summary = tool.reports._arm(method, [root], [])
    path = tmp_path/"summary.json"
    dump(path, summary)
    def fake_side(folder, model, record, audit, edition):
        assert folder.name == f"{record['job']}-{record['seed']}" and edition == version
        names = tool.side_plan.targets(tool._load(folder/"case.json"))
        targets = tool._targets(record, audit["score"], names)
        common = targets[int(record["job"] == "I3")]
        return dict(record, targets=targets, common=common, tick=None), common, {}, None
    monkeypatch.setattr(tool, "_episode", fake_side)
    monkeypatch.setattr(tool, "_shared", lambda zone, cases, scenes:cases[0]["target"])
    out = tmp_path/"review"
    args = ["--input", str(path), "--output", str(out)]
    assert tool.main(args) == 0
    saved = json.loads((out/"targets.json").read_text())
    assert saved["version"] == version and not saved["physical_replay"]
    assert saved["groups"]["I"]["counts"]["delivered"]["only_l2"] == int(method == "mask")
    for file, count in (("pairs.tsv", 30), ("targets.tsv", 90)):
        with (out/file).open(encoding="utf-8-sig") as stream:
            assert len(list(csv.DictReader(stream, delimiter="\t"))) == count
    with pytest.raises(SystemExit):
        tool.main(args)
    (root/"audit.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        tool.analyze(path)
    assert tool.export.batch.PROTOCOL["version"] == "x650-nine-measured"


def test_unknown_version_and_dual_summary_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        tool._context("x650-nine-unknown")
    dump(tmp_path/"summary.json", {"primary":{}, "baseline":{}})
    with pytest.raises(ValueError, match="single-arm"):
        tool.analyze(tmp_path)
