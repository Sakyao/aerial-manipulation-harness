"""Synthetic archives only. Never start the simulator or a model."""
import copy
import json
from itertools import product

import numpy as np
import pytest

from scripts import x650_recovery_robustness as r


def _put(path, data):
    path.write_text(json.dumps(data))


def _plans(tmp_path, study):
    jobs, seeds, arms = r.STUDIES[study]
    roots = []
    for role, (version, agents) in arms.items():
        root = tmp_path/role
        root.mkdir()
        cfg = dict(protocol=version, execution="fresh_kit_per_episode", hz=r.HZ,
                   handoff_tick=r.HANDOFF, retries=0)
        if study == "transfer":
            cfg.update(arm=role)
        elif study == "k1":
            cfg.update(job="K1")
        items = []
        for job, seed, agent in product(jobs,seeds,agents):
            for cond in r._conditions(job):
                item = dict(seed=seed, agent=agent, condition=cond)
                if study != "k1":
                    item.update(job=job)
                items.append(item)
        plan = dict(config=cfg, seeds=list(seeds), episodes=items[::-1])
        if study != "k1":
            plan["jobs"] = jobs
        _put(root/"schedule.json", plan)
        roots.append(root)
    return roots


@pytest.mark.parametrize("study,count,n", [("k1",100,10), ("transfer",60,10), ("agent",36,6)])
def test_registration_rejects_partial_substitution_duplicates_and_extra_runs(tmp_path, study, count, n):
    roots = _plans(tmp_path,study)
    roles, units, notes = r._matrix(study,roots[::-1])
    assert sum(map(len,units.values())) == count and len(units) == n
    assert set(roles) == set(r.STUDIES[study][2]) and notes
    with pytest.raises(ValueError):
        r._matrix(study,roots[:-1])
    path = roots[0]/"schedule.json"
    original = r._read(path)
    for change in ("missing", "duplicate", "seed", "method"):
        plan = copy.deepcopy(original)
        if change == "missing":
            plan["episodes"].pop()
        if change == "duplicate":
            plan["episodes"][1] = plan["episodes"][0]
        if change == "seed":
            plan["seeds"][0] = 201
        if change == "method":
            plan["config"]["protocol"] = "other"
        _put(path, plan)
        with pytest.raises(ValueError):
            r._matrix(study, roots)
    _put(path, original)
    (roots[0]/"item_9999").mkdir()
    with pytest.raises(ValueError, match="Unexpected episode"):
        r._matrix(study,roots)


def _trial(condition="nominal", agent="continue"):
    n = r.HANDOFF+2
    view = dict(rgb=np.zeros((2,3,3),np.uint8), depth=np.ones((2,3)), K=np.eye(3), camera_to_world=np.eye(4))
    trace = dict(states=np.zeros((n,17)), flight=np.zeros((n,29)), velocities=np.zeros((n,3)))
    return dict(meta=dict(condition=condition, agent=agent, excluded=None,physical=True,valid=True,gaps=[]),
        views=[dict(view,mask=np.zeros((2,3),bool))], handoff=copy.deepcopy(view),
        trace=trace, points=("one",), public="same", allocation=np.zeros((r.HZ+n,18)))


def test_commands_stop_before_decision_state_includes_boundary():
    a, b = _trial(), _trial(agent="preview")
    k = r.HANDOFF
    b["trace"]["flight"][k,22:] = 10.
    b["trace"]["velocities"][k] = 1.
    b["trace"]["states"][k+1,1] = 1.
    b["allocation"][k+r.HZ,17] = 1.
    pair = r._pair(("K1",501),a,b)
    assert r._criteria([pair])["exact_joint_allocation"]
    b["trace"]["states"][k,1] = 1.e-7
    assert not r._pair(("K1",501),a,b)["flags"]["state"]
    b["meta"]["condition"] = "short"
    b["handoff"]["rgb"][:] = 128
    b["public"] = "intentionally different"
    pair = r._pair(("K1",501),a,b)
    assert pair["through"] == r.START and "public_bytes" not in pair["flags"]
    assert r._criteria([pair])["exact_joint_allocation"]
    b["trace"]["flight"][r.START,2] += 1.e-10
    assert not r._pair(("K1",501),a,b)["flags"]["state"]


def test_exact_control_includes_early_compensation_and_separates_units():
    a, b = _trial(), _trial(agent="preview")
    b["trace"]["flight"][:500,22] += 5.
    b["trace"]["flight"][:500,26:29] = [.25,.04,-.1]
    b["allocation"][0,4] = .9
    pair = r._pair(("K1",501),a,b)
    flags = r._criteria([pair])
    assert flags["exact_motion"] and not flags["exact_control"]
    assert not pair["flags"]["allocation"] and not flags["exact_joint_allocation"]
    assert pair["maxima"]["bias_n"] == .25 and pair["maxima"]["bias_nm"] == .1
    assert pair["maxima"]["thrust_n"] == 5. and pair["maxima"]["wrench_torque_nm"] == .9
    a["allocation"] = None
    assert r._pair(("K1",501),a,b)["flags"]["allocation"] is None


def test_public_packet_raw_picture_and_earlier_grounding_have_different_denominators():
    a, b = _trial(), _trial(agent="preview")
    a["handoff"]["depth"][0,0] = b["handoff"]["depth"][0,0] = np.nan
    assert r._criteria([r._pair(("A1",911),a,b)])["exact_joint"]
    b["public"] = "different"
    b["handoff"]["depth"][0,0] = .3
    b["handoff"]["depth"][0,1] = 1.5
    b["views"][0]["rgb"][0,0,1] = 255
    b["views"][0]["mask"][1,1] = True
    b["points"] = ("other",)
    pair = r._pair(("A1",911),a,b)
    flags = r._criteria([pair])
    assert flags["exact_handoff_rgb"] and flags["exact_control"]
    assert not flags["exact_grasp"] and not flags["exact_public"] and not flags["exact_joint"]
    assert pair["maxima"]["grasp_rgb"] == 255 and pair["maxima"]["grasp_mask_mismatch_px"] == 1
    assert pair["maxima"]["handoff_depth_m"] == .5
    assert pair["maxima"]["handoff_depth_finite_mismatch_px"] == 1
    del a["views"][0]["rgb"]
    assert r._pair(("A1",911),a,b)["flags"]["grasp_rgb"] is None


def test_grasp_rgb_required_only_when_actually_consumed_for_control_inputs():
    a, b = _trial(), _trial(agent="preview")
    b["views"][0]["rgb"][0,0,0] = 1
    assert not r._criteria([r._pair(("A1",911),a,b)])["exact_control_inputs"]
    a["points"] = b["points"] = None
    flags = r._criteria([r._pair(("A1",701),a,b)])
    assert flags["exact_control_inputs"] and not flags["exact_joint"]


def test_exact_selected_point_not_a_private_judging_mask(tmp_path):
    item = dict(job="I1",seed=911,condition="nominal",agent="compact")
    _put(tmp_path/"recovery.json",dict(item=item,files={},config={},excluded="no_grasp"))
    np.savez(tmp_path/"wrist_initial.npz", **_trial()["views"][0])
    response = dict(receipt=dict(response=dict(raw="[500, 500]")))
    _put(tmp_path/"points.json",[dict(response=response, reference_sha256="private")])
    episode = r._episode("agent",tmp_path,item)
    assert episode["points"] == ("[500, 500]",)
    assert "original_scene_layer_unavailable" in episode["meta"]["gaps"]


@pytest.mark.parametrize("kind", ["refusal", "second", "handoff"])
def test_missing_predecision_evidence_is_a_gap_not_a_success_or_exact_match(tmp_path, kind):
    item = dict(job="I1",seed=701,condition="nominal",agent="continue")
    row = dict(item=item,files={},config={"video": True},
               excluded="handoff_not_realized" if kind == "handoff" else "no_grasp")
    _put(tmp_path/"recovery.json",row)
    view = _trial()["views"][0]
    if kind != "handoff":
        np.savez(tmp_path/"wrist_initial.npz", **view)
    if kind != "refusal":
        np.savez(tmp_path/"wrist.npz", **view)
        (tmp_path/"overview.mp4").touch()
    if kind == "handoff":
        np.savez(tmp_path/"trace.npz",states=np.zeros((r.HANDOFF+1,17)),flight=np.zeros((r.HANDOFF,29)))
    episode = r._episode("rules",tmp_path,item)
    gaps = episode["meta"]["gaps"]
    assert episode["meta"]["physical"] is None
    if kind == "refusal":
        assert "initial_refusal_no_post_settle_motion" in gaps and "missing_motion_trace" not in gaps
    elif kind == "second":
        assert "missing_motion_trace" in gaps and "rejected_after_reobservation" in gaps
    else:
        assert "no_boundary_flight_state" in gaps and "missing_velocities" in gaps
    pair = r._pair(("I1",701),episode,_trial(agent="preview"))
    assert not r._criteria([pair])["exact_joint"]
    assert pair["flags"]["state"] is None and pair["flags"]["public_bytes"] is None


def test_conditional_effects_stay_paired_and_do_not_count_invalid_fallback():
    base, preview = _trial(), _trial(agent="preview")
    preview["meta"]["valid"] = False
    preview["trace"]["flight"][50,22] = 1.
    data = {("nominal","continue"):base, ("nominal","preview"):preview,
            ("short","continue"):_trial("short"), ("short","preview"):_trial("short","preview")}
    data["short","continue"]["meta"]["physical"] = False
    pairs = [r._pair(("K1",501),a,b) for a,b in r.combinations(data.values(),2)]
    group = dict(seed=501,matched=True,pairs=pairs,episodes=data,tiers=r._criteria(pairs))
    rows = r._effects("K1",["continue","preview"],[group,dict(seed=502,matched=False)])
    def result(condition,tier,endpoint="valid_delivery"):
        return next(x for x in rows if x["condition"]==condition and x["tier"]==tier and x["endpoint"]==endpoint)
    assert result("nominal","original")["lost"] == 1
    assert result("nominal","original","physical_delivery")["lost"] == 0
    assert result("short","original")["delta_right_minus_left"] == 1.
    assert result("short","exact_control")["delta_right_minus_left"] is None
    assert result("short","exact_two_this_condition")["n"] == 1
    assert result("nominal","exact_two_this_condition")["n"] == 0


def test_output_is_separate_and_verifier_failure_cannot_create_gains(tmp_path, monkeypatch):
    monkeypatch.setattr(r,"HANDOFF",8)
    monkeypatch.setattr(r,"START",4)
    roots = _plans(tmp_path,"agent")
    def read(role,path,item):
        row = _trial(item["condition"],item["agent"])
        row["meta"].update(role=role,folder=path.name)
        if item["seed"] == 911 and item["agent"] == "compact":
            row["handoff"]["rgb"][0,0,0] = 1
        return row

    def verify(study,plans,notes):
        return {(j,s):s!=913 for j,s in product(*r.STUDIES[study][:2])}

    monkeypatch.setattr(r,"_episode",read)
    monkeypatch.setattr(r,"_original",verify)
    args = ["agent","--input",str(roots[0]),"--output"]
    out = tmp_path/"checks"
    assert r.main(args+[str(out)]) == 0
    report = r._read(out/"robustness.json")
    assert report["planned_episodes"] == 36 and report["planned_units"] == 6
    for details in report["jobs"].values():
        assert details["n_by_tier"]["original"] == 2 and details["n_by_tier"]["exact_joint"] == 1
    assert len(report["pairs"]) == 6*15 and (out/"effects.tsv").is_file()
    with pytest.raises(ValueError):
        r.main(args+[str(out)])
    with pytest.raises(ValueError):
        r.main(args+[str(roots[0]/"report")])

    def incompatible(*args):
        raise ValueError("wrong frozen source signature")

    monkeypatch.setattr(r,"_original",incompatible)
    bad = tmp_path/"diagnostics"
    assert r.main(args+[str(bad)]) == 1
    skipped = r._read(bad/"robustness.json")
    assert skipped["diagnostic_only"] and skipped["effects"] == [] and not (bad/"effects.tsv").exists()
    assert "wrong frozen" in skipped["failures"][0] and (bad/"pairs.tsv").is_file()
