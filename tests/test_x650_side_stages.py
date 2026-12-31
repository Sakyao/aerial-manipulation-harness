"""Synthetic side-stage evidence and prefix integrity, independent of Isaac."""
import copy
import json

import numpy as np
import pytest

from ambench_harness.x650 import high_lamp, high_score, side_plan, side_stages as s, side_score


def lamp_exchange(tmp_path, seed=1501):
    """Use real reference timings and artificial perfect motion to exercise event alignment."""
    case = high_lamp.make_case("I3", seed)
    chunks, ids, records = [], [], []
    for i, target in enumerate(side_plan.targets(case)):
        if i:
            shift = side_plan.access(case, case, 1, chunks[-1].tcp[-1])
            chunks.append(shift)
            ids.extend([i]*len(shift))
        records.append(dict(target=target, tick=len(ids), mask_pixels=71))
        path = side_plan.transfer(case, side_plan.station(case, case, i), side_plan.nominal_pick(case, case, i), i)
        chunks.append(path)
        ids.extend([i]*len(path))
    n = len(ids)
    q = np.tile([0., 0., 0., 1.], (n, 1))
    cycle = np.array(ids)
    segment = np.concatenate([r.segments for r in chunks])
    phase = np.concatenate([r.phases for r in chunks])
    tcp = np.c_[np.concatenate([r.tcp for r in chunks]), q]
    tcp[:,3:] = high_score.tool_rotation.as_quat()
    fingers = np.full((n, 2), .031)
    data = dict(t=np.arange(n)/s.HZ, tcp=tcp, base=tcp.copy(), cycle=cycle,
                fingers=fingers, segment=segment, phase=phase)
    for i, key in enumerate(("old_lamp", "new_lamp")):
        source, goal = ((high_lamp.WALL, high_lamp.RETURN), (high_lamp.SPARE, high_lamp.WALL))[i]
        values = np.c_[np.tile(source, (n,1)), q]
        closed = np.flatnonzero((cycle == i) & (segment == "close"))[0]
        opened = np.flatnonzero((cycle == i) & (segment == "open"))[0]
        values[closed:opened, :3] = tcp[closed:opened, :3]
        values[opened:, :3] = goal
        fingers[closed:opened] = .0193
        data[key] = values
    end = np.flatnonzero(cycle == 1)[0]
    prefix = {key:array[:end] for key, array in data.items()}
    gate = side_score.score(case, case, prefix, at_boundary=True)
    (tmp_path/"boundary_1.json").write_text(json.dumps(gate))
    return case, data, records


def test_i3_full_exchange_uses_eight_ordered_events_and_the_actual_gate(tmp_path):
    case, data, records = lamp_exchange(tmp_path)
    result = side_score.score(case, case, data)
    assert result["success"]
    old, new = s._manifest(tmp_path, case, case, data, result, records)
    assert old["gate"]["next_allowed"]
    assert old["stop_exclusive"] == new["start_tick"]
    assert new["stages"]["transition"]["stop_exclusive"] == new["observations"][0]["tick"]
    for item, operation in ((old,"recycle"),(new,"insert")):
        evidence = item["evidence"]
        assert item["grasp_status"] == "success" and evidence["held_through_carry"]
        assert evidence["operation"] == operation and evidence["official"][operation]
        assert all(evidence["official"].values()) and len(evidence["official"]) == 4
        assert item["stages"]["transport"]["success"] is None
        assert item["stages"]["place"]["success"]
        assert item["stages"]["retreat"]["success"]
    assert new["evidence"]["measurements"]["final_depth_m"] == pytest.approx(.0148)


@pytest.mark.parametrize("fault", ["old_moved_after_release", "new_only_partly_inserted", "lost_in_transit"])
def test_i3_rejects_shortcuts_and_preserves_original_gate(tmp_path, fault):
    case, data, records = lamp_exchange(tmp_path)
    new = data["cycle"] == 1
    if fault == "old_moved_after_release":
        data["old_lamp"][-10:, 1] += .025
    elif fault == "new_only_partly_inserted":
        for key in ("new_lamp", "tcp"):
            data[key][new & np.isin(data["phase"], ["lower", "open", "retreat"]), 0] -= .015
    else:
        data["fingers"][new & (data["phase"] == "carry")] = 0.
    result = side_score.score(case, case, data)
    assert not result["success"]
    old, spare = s._manifest(tmp_path, case, case, data, result, records)
    assert old["gate"]["next_allowed"]
    if fault == "old_moved_after_release":
        assert not old["stages"]["retreat"]["success"]
        assert spare["grasp_status"] == "unscored" and spare["closure_commanded"]
    else:
        assert not spare["stages"]["place"]["success"]
        assert spare["evidence"]["held_through_carry"] == (fault != "lost_in_transit")


def test_boundary_file_cannot_override_physics_or_event_timing(tmp_path):
    case, data, records = lamp_exchange(tmp_path)
    result = side_score.score(case, case, data)
    bad = copy.deepcopy(result)
    bad["events_s"]["insert"] = 1.
    with pytest.raises(ValueError, match="Lamp event"):
        s._manifest(tmp_path, case, case, data, bad, records)
    (tmp_path/"boundary_1.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="boundary"):
        s._manifest(tmp_path, case, case, data, result, records)


def test_refusal_and_second_image_are_one_opportunity_and_later_fruit_unreached(tmp_path):
    names = ["/World/lemon", "/World/lemon_2", "/World/lemon_3"]
    case = dict(job="A3", target=names[0], targets=names)
    data = dict(t=np.arange(12)/s.HZ, cycle=np.zeros(12,int), phase=np.repeat("pick",12),
                segment=np.repeat(["survey","reframe","refused"],4))
    score = dict(cycles=[dict(target=names[0], start_tick=0, stop_tick=12, stages={"grasp":False},
                              eligible_starts={})])
    records = [dict(tick=4,target=names[0],mask_pixels=5,first_refusal="new_view",reframe={}),
               dict(tick=8,target=names[0],mask_pixels=15,refusal="no_bilateral_support")]
    a, b, c = s._manifest(tmp_path, case, {}, data, score, records)
    assert a["grasp_status"] == "refused" and not a["closure_commanded"]
    assert [o["file"] for o in a["observations"]] == ["wrist_1.npz", "wrist_1_second.npz"]
    assert a["stages"]["grasp"]["eligible"] and not a["grasp_success"]
    assert b["grasp_status"] == c["grasp_status"] == "not_entered"
    assert b["grasp_success"] is c["grasp_success"] is None
    invalid = dict(cycles=[], outcome="invalid_reference_already_detached")
    first, *_ = s._manifest(tmp_path, case, {}, data, invalid, records)
    assert first["grasp_status"] == "unscored" and first["grasp_success"] is None
    assert not first["stages"]["grasp"]["eligible"]
    assert first["observations"][-1]["refusal"] == "no_bilateral_support"
    records[1]["tick"] += 1
    with pytest.raises(ValueError, match="reframe"):
        s._manifest(tmp_path, case, {}, data, score, records)


def test_k3_closed_door_is_not_a_grasp_refusal(tmp_path):
    case = dict(job="K3", target="/World/cabinet_can")
    data = dict(t=np.arange(8)/s.HZ,cycle=np.zeros(8,int),phase=np.repeat("access",8),
                segment=np.repeat(["push","front_view"],4))
    result = dict(cycles=[], access=dict(opening_m=.1))
    only, = s._manifest(tmp_path, case, {}, data, result, [])
    assert not only["stages"]["access"]["success"] and only["grasp_status"] == "not_entered"


def stream():
    n = 16
    position = np.tile([0.,0.,0.,0.,0.,0.,1.], (n,1))
    return dict(t=np.arange(n)/s.HZ, base=position.copy(), tcp=position.copy(), fruit=position.copy(),
                neighbor=position.copy(), phase=np.repeat("pick",n), segment=np.repeat("align",n),
                cycle=np.zeros(n,int), velocity=np.zeros((n,3)), base_velocity=np.zeros((n,3)),
                thrust=np.zeros((n,4)), compensation=np.zeros((n,3)), skid=np.ones(n),
                heading=np.zeros(n), reference=np.zeros((n,4)), fingers=np.zeros((n,2)),
                tilt=np.zeros((n,4)), arm=np.zeros((n,3)))


def test_prefix_ends_at_observation_before_next_command_even_at_tick_zero(tmp_path):
    data = stream()
    row = dict(verified_route=True, setup={}, sha256={"settle.json":"settle"}, handoffs={}, targets=[])
    for tick in (0,5):
        key = f"1.observation{tick}"
        s._handoff(row, data, tick, 1, f"observation{tick}", True, [], {})
        prefix = tmp_path/f"{tick}.npz"
        s._export((row,data,[]), key, prefix)
        expected = row["handoffs"][key]["prefix_sha256"]
        assert s.verify_prefix(prefix, expected) == tick
        with np.load(prefix, allow_pickle=False) as arrays:
            assert len(arrays["reference"]) == tick and len(arrays["tcp"]) == tick+1
            altered = dict(arrays)
        altered["fruit"][-1,2] += .001
        np.savez_compressed(prefix, **altered)
        with pytest.raises(ValueError, match="Prefix"):
            s.verify_prefix(prefix, expected)
        with pytest.raises(FileExistsError):
            s._export((row,data,[]), key, prefix)


def test_no_future_command_or_outcome_contamination_and_strict_actor_comparison():
    left, right = stream(), stream()
    right["reference"][5:,0] = .3
    right["fruit"][6:,1] = .4
    right["segment"] = right["segment"].astype("<U30")
    right["segment"][5:] = "future_label_changed"
    assert s._prefix_digest({}, left, 5) == s._prefix_digest({}, right, 5)
    actors = ["fruit","neighbor"]
    assert s._differences(left, right, actors, 5)["passed"]
    right["fruit"][:,3:] *= -1.
    assert s._differences(left, right, actors, 5)["passed"]
    right["neighbor"][5,1] = .0031
    assert s._differences(left, right, actors, 5)["violations"] == ["actor_m"]
    right["velocity"][0,1] = .001
    assert not s._differences(left, right, actors, 5)["passed"]


def test_same_archive_cannot_supply_its_own_independent_pair():
    row = dict(setup={},verified_route=True,directory="left",sha256={"states.npz":"s","nmpc.csv":"n"},
               handoffs={"1.grasp":dict(tick=3,eligible=True,prefix_sha256="hash")})
    left = (row, stream(), ["fruit"])
    assert s._compare(left,left)["handoffs"]["1.grasp"]["violations"] == ["duplicate_evidence"]
    other = copy.deepcopy(left)
    other[0]["sha256"]["nmpc.csv"] = "different"
    assert s._compare(left,other)["handoffs"]["1.grasp"]["passed"]
    other[0]["verified_route"] = False
    assert not s._compare(left,other)["handoffs"]["1.grasp"]["passed"]
