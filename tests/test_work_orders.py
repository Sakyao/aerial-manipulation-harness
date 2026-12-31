"""The workpiece must reach the correct receiver, survive release and stay there."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness import grasp_eval
from ambench_harness.unified import assembly, build_cases, missions
from ambench_harness.unified.transfer import PlacementJudge, TransferTrial


def cases():
    return build_cases({"mission": "work_order", "jobs": list(missions.JOBS), "seeds": [101]})


def test_jobs_have_context_and_distinct_goals(capsys):
    args = ["--unified", "--cases", "configs/work-orders.json", "--methods", "geometry", "--dry-run"]
    assert grasp_eval.main(args) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["success_protocol"] == missions.PROTOCOL
    assert manifest["stage_eval"]["stages"] == ["grasp", "transport", "place", "retreat"]
    assert len(manifest["cases"]) == 9
    assert len(manifest["jobs"]) == 9 and len(manifest["operation_types"]) == 7
    assert manifest["duration_s"] == 212.
    assert len(manifest["arm_reference_deg"]) == 9
    assert manifest["cases"] == cases()
    assert len({c["operation"] for c in cases()}) == 7
    assert len({c["scene"] for c in manifest["cases"]}) == 9
    assert all("keep holding" not in c["instruction"] for c in manifest["cases"])
    with pytest.raises(SystemExit):
        grasp_eval.main(["--unified", "--cases", "configs/work-orders.json", "--prepare-starts", "--dry-run"])
    with pytest.raises(ValueError):
        build_cases(dict(mission="work_order", tasks=["cube"], seeds=[1]))


@pytest.mark.parametrize("case", [c for c in cases() if c["receiver"] in ("tray", "bin")], ids=lambda c: c["job"])
def test_receiver_has_real_colliders(case):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from ambench_harness.unified.interiors import Set
    stage = Usd.Stage.CreateInMemory()
    kit = Set(stage)
    order = missions.order_for(case)
    missions.build_receiver(kit, order)
    from ambench_harness.unified.check import inspect_receiver
    assert not inspect_receiver(stage, order)
    parts = [p for p in stage.Traverse() if p.IsA(UsdGeom.Gprim)]
    assert all(p.HasAPI(UsdPhysics.CollisionAPI) for p in parts)
    floor, = [p for p in parts if p.GetName().startswith("ReceiverFloor")]
    box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(floor).ComputeAlignedRange()
    np.testing.assert_allclose(list(box.GetMidpoint())[:2]+[box.GetMax()[2]], order.destination, atol=1e-6)
    UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Set(False)
    assert inspect_receiver(stage, order)


def test_tilted_fruit_uses_actual_support_and_unchanged_tray_limits():
    case = missions.suite(dict(mission="work_order", jobs=["A1"], seeds=[101]))[0]
    # A rounded fruit contacts the tray at its surface, not the corner of its box.
    vertices = np.vstack((np.eye(3), -np.eye(3))) * [.035, .025, .025]
    judge = PlacementJudge(case, [.09, .078, .05], vertices)
    judge.attitude = Rotation.from_euler("x", 20, degrees=True)
    point = np.array(case["destination"])
    point[2] -= judge.attitude.apply(vertices)[:, 2].min()
    tool = point + [0., 0., .3]
    assert judge.conditions(point, tool) == (True, True, True)
    for dz in (-.009, .009):
        assert not judge.conditions(point + [0., 0., dz], tool)[1]
    assert not judge.conditions(point + [.14, 0., 0.], tool)[0]


SIZES = {"meat_can": [.12, .10, .084], "cabinet_can": [.053, .053, .064],
         "lemon": [.077, .052, .05], "stock": [.072, .045, .048], "plate": assembly.PLATE_SIZE,
         "pin": [assembly.HEAD_R*2, assembly.HEAD_R*2, assembly.PIN_H]}


@pytest.mark.parametrize("case", cases(), ids=lambda c: c["job"])
@pytest.mark.parametrize("fault", [None, "wrong_goal", "unreleased", "disturbed", "dropped", "no_retreat"])
def test_synthetic_scoring(case, fault):
    task = case["task"]
    judge = PlacementJudge(case, SIZES[task])
    judge.attitude = Rotation.identity()
    judge.stages["grasp"] = True
    hand = SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=np.array([.18, 0., 0.]))
    point = judge.center.copy()
    if task == "pin":
        plate = np.array(assembly.BASE)+[0., 0., assembly.PLATE_SIZE[2]/2]
        judge.plate_pose = (plate, Rotation.identity())
        point[2] += assembly.PLATE_SIZE[2] - assembly.SHAFT_L
    high = point + [0., 0., .2]

    def observe(phase, t, target, width, clear=False):
        offset = [-.24, 0., 0.] if case["receiver"] in ("bin", "shelf_tray") else [0., 0., .18]
        tool = np.r_[point-hand.tip_offset + (offset if clear else np.zeros(3)), 1., 0., 0., 0.]
        if phase == "carry":
            tool[:3] = target-hand.tip_offset
        judge.observe(phase, t, target, tool, width, hand)

    observe("carry", 0., high, .09 if fault == "dropped" else .04)
    assert judge.arrived(high)
    judge.finish_transport(high)
    observe("lower", 1., point, .04)
    width = .04 if fault == "unreleased" else .09
    if fault == "wrong_goal":
        point[0] += .35
    for t in (2., 2.3, 2.6):
        observe("open", t, point, width)
    if fault == "disturbed":
        point[1] += .007
    for t in (3., 3.3, 3.6):
        observe("retreat", t, point, width, fault != "no_retreat")
    assert (judge.outcome() == "delivery_success") == (fault is None)


@pytest.mark.parametrize("case", cases(), ids=lambda c: c["job"])
def test_command_path_does_not_use_outcome_or_hidden_source(case):
    tip = [.18, 0., 0.]
    start = np.array([.4, -.23, 1.2, 1., 0., 0., 0., -1.])
    for phase in ("carry", "lower", "open", "retreat"):
        path = missions.motion(case, phase, start, tip)
        blind = missions.motion({"task": case["task"], "job": case["job"]}, phase, start, tip)
        np.testing.assert_array_equal(path, blind)
        assert np.isfinite(path).all()
        start = path[-1]
        assert start[-1] == (1. if phase in ("open", "retreat") else -1.)


def test_no_transfer_if_receiver_is_missing(tmp_path):
    case = cases()[0]
    trial = TransferTrial(dict(case=case, method="geometry", output=tmp_path, duration=18., reference=tmp_path))
    with pytest.raises(ValueError, match="receiver"):
        trial.start_task({}, {"sizes": {case["target"]: SIZES["meat_can"]}, "nominal_quat": [1, 0, 0, 0]})


@pytest.mark.parametrize("case", cases(), ids=lambda c: c["job"])
def test_nominal_route_reaches_receiver_before_opening_and_clears_it(case):
    # Ideal kinematics, no simulation or claim that a particular grasp is feasible.
    order = missions.order_for(case)
    hand = SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=np.array([.18, 0., 0.]))
    judge = PlacementJudge(case, SIZES[case["task"]])
    judge.attitude = Rotation.identity()
    horizontal = order.receiver in ("bin", "shelf_tray")
    orientation = Rotation.identity() if horizontal else Rotation.from_euler("y", 90, degrees=True)
    offset = orientation.apply(hand.tip_offset)
    point = judge.center.copy()
    if order.receiver == "bin":
        start = [1.38, 0., 1.2]
    elif order.receiver == "shelf_tray":
        start = [2.31, -1.30, 1.59]
    elif case["task"] == "plate":
        start = [0., -.5, assembly.BENCH+assembly.PLATE_SIZE[2]/2+.14]
    elif case["task"] == "pin":
        start = [0., -.5, assembly.BENCH+assembly.PIN_H/2+.14]
        judge.plate_pose = (np.array(assembly.BASE)+[0., 0., assembly.PLATE_SIZE[2]/2], Rotation.identity())
        point[2] += assembly.PLATE_SIZE[2] - assembly.SHAFT_L
    else:
        start = [0., -.5, point[2]-.012+.14]
    goal = np.r_[start-offset, np.roll(orientation.as_quat(), 1), -1.]
    for phase in ("carry", "lower", "open", "retreat"):
        goal = missions.motion(case, phase, goal, hand.tip_offset)[-1]
        tip = goal[:3]+offset
        if phase == "carry":
            assert judge.arrived(tip)
        if phase == "open":
            if order.receiver in ("bin", "shelf_tray"):
                assert tip[2] > order.destination[2]+order.rim
            else:
                assert np.linalg.norm(tip-point) < .02
        if phase == "retreat":
            assert all(judge.conditions(point, tip))


def test_misaligned_workpiece_does_not_fit_jig():
    judge = PlacementJudge(cases()[-1], assembly.PLATE_SIZE)
    judge.attitude = Rotation.from_euler("z", 45., degrees=True)
    assert not judge.conditions(judge.center, judge.center + [0, 0, .25])[0]


def suite(*jobs, seeds=(101,)):
    return build_cases(dict(mission="work_order", jobs=list(jobs), seeds=list(seeds)))


def test_paired_baselines_and_physical_variants():
    assert len(suite(*missions.JOBS)) == 9
    rows = missions.suite(dict(mission="work_order", jobs=list(missions.JOBS),
                               l1_modes=["standard", "native"], seeds=list(range(101, 121))))
    assert len({r["id"] for r in rows}) == len(rows) == 240
    for seed in range(101, 121):
        by_key = {c["condition"]: c for c in rows if c["seed"] == seed}
        standard = [row for row in by_key.values() if row["mode"] == "standard"]
        assert len(standard) == 3
        for field in ("target", "task", "axis", "layout", "destination", "tool_offset_m",
                      "arm_init_deg", "instruction", "receiver"):
            assert all(c[field] == standard[0][field] for c in standard)
        assert by_key["K2-native"]["layout"] == by_key["K3-native"]["layout"]
        assert {by_key[j+"1-native"]["task"] for j in "KAI"} == {"meat_can", "lemon", "stock"}
        single, multi = by_key["A2-native"], by_key["A3-native"]
        assert len(single["targets"]) == 1 and len(set(multi["targets"])) == 3
        assert single["layout"] == multi["layout"] and len(single["layout"]) == 9
        assert single["inspection_lanes"] == multi["inspection_lanes"][:1]
        for job in (single, multi):
            assert set(job["targets"]).isdisjoint(job["protected_fruit"])
            assert {"/World/"+p for p in job["layout"]} == set(job["targets"]+job["protected_fruit"])
            np.testing.assert_allclose(np.add(job["layout"]["lemon"][:3], job["tool_offset_m"]),
                                       missions.observation_station(job["inspection_lanes"][0]))
        assert by_key["A1-native"]["axis"] == [0, 0, 1] and single["axis"] == [-1, 0, 0]


@pytest.mark.parametrize("invalid", [dict(jobs=["A4"]), dict(jobs=[]), dict(jobs=["A1", "A1"]),
                                    dict(l1_modes=["foo"]), dict(seeds=[True]), dict(tasks=["lemon"])])
def test_reject_ambiguous_suite(invalid):
    with pytest.raises(ValueError):
        build_cases(dict(dict(mission="work_order", jobs=["A1"], seeds=[1]), **invalid))


def test_shelf_exit_and_door_collision():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics
    from ambench_harness.unified.check import inspect_receiver
    from ambench_harness.unified.kitchen import kitchen
    from ambench_harness.unified.interiors import Set
    from ambench_harness.unified.sequence import door_route
    for case in suite("K2", "K3"):
        order = missions.order_for(case)
        stage = Usd.Stage.CreateInMemory()
        kit = Set(stage)
        kitchen(kit, "wood.png", job=case["job"])
        missions.build_receiver(kit, order)
        assert not inspect_receiver(stage, order)
        names = {prim.GetName().split("_")[0] for prim in stage.Traverse()}
        assert {"Backtop", "IslandBase", "Hood", "Shelf"} <= names
        assert not {"ShelfTop", "Bracket", "Support", "ShelfPanel"} & names
        x, y, z, _ = case["layout"]["cabinet_can"]
        p = np.array([x-.18, y, z+.174, 1., 0., 0., 0., -1.])
        back, across, below, goal = missions.motion(case, "carry", p, [.18, 0., 0.])
        assert back[0]+.194 < missions.DOOR_ORIGIN[0]-.099 and back[1] == p[1]
        assert across[1] == pytest.approx(order.destination[1])
        assert back[0] == across[0] == below[0] < goal[0]
        assert back[2] == across[2] == p[2] > below[2] > goal[2]
        assert below[2] < missions.SHELF_TOP-.15
        assert goal[0]+.18 == pytest.approx(order.destination[0])
        if case["job"] == "K2":
            kit.box("Obstruction", (x, y, z+.05), (.1, .1, .1), "ffffff", True)
            assert "Blocked wall bay" in inspect_receiver(stage, order)
    kit.box("Obstruction", (missions.DOOR_ORIGIN[0], -.78, 1.63), (.02, .1, .1), "ffffff", True)
    assert "Invalid or obstructed sliding Panel" in inspect_receiver(stage, order)
    stage.RemovePrim(f"/World/Set/Obstruction_{kit.index}")
    assert not inspect_receiver(stage, order)
    UsdPhysics.PrismaticJoint.Get(stage, missions.DOOR+"Rail").GetUpperLimitAttr().Set(0.)
    assert inspect_receiver(stage, order)
    contact, end = door_route()[1:3]
    assert contact[0]+.194 < missions.DOOR_ORIGIN[0]-.011
    assert contact[1]+.066 < missions.BAY_Y-.175-.013
    assert end[1]+.066-(missions.BAY_Y-.175-.013) == pytest.approx(.50)


def scene_for(case):
    targets = case.get("assembly_steps", case.get("targets", [case["target"]])) + case.get("protected_fruit", [])
    return dict(objects={p: [1.5, 0., 1.3] for p in targets},
                anchors={p: [0.]*3 for p in targets}, sizes={p: [.05]*3 for p in targets},
                rotations={p: [1., 0., 0., 0.] for p in targets}, nominal_quat=[1., 0., 0., 0.],
                destination=case["destination"], receiver=case["receiver"])


@pytest.mark.parametrize("travel,expected", [(0., False), (.374, False), (.376, True), (.44, True), (.49, True), (.60, False)])
def test_access_uses_actual_panel_not_command(tmp_path, travel, expected):
    from ambench_harness.unified.sequence import AccessTrial
    case, = suite("K3")
    trial = AccessTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path,
                             duration=18., config=dict(stage_eval=dict(stages=["access"]))))
    trial.start_task({}, scene_for(case))
    trial.checked = True
    trial.route.clear()

    def pose(path):
        return np.array(missions.DOOR_ORIGIN)+[0., travel, 0.], np.array([1., 0., 0., 0.])

    trial.update(dict(time_s=10.), {}, pose, np.zeros(8), None, None)
    assert trial.done and trial.success is expected


@pytest.mark.parametrize("fault", [None, "lost", "failed"])
def test_harvest_requires_all_three_without_reset_or_retry(tmp_path, fault):
    from ambench_harness.unified.sequence import WorkSequence
    case, = suite("A3")
    scene = scene_for(case)
    active = TransferTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path, duration=18.))
    active.start_task({}, scene)
    active.adapter = object()
    run = WorkSequence(active, scene)
    positions = {p: np.array(case["destination"])+[0., dy, .025]
                 for p, dy in zip(case["targets"], [-.09, 0., .09])}

    def pose(path):
        return positions[path], np.array([1., 0., 0., 0.])

    for i in range(3):
        assert active.target == case["targets"][i]
        if i == 1 and fault == "lost":
            positions[case["targets"][0]][1] += .60
        active.success = not (i == 1 and fault == "failed")
        active.outcome = "delivery_success" if active.success else "no_grasp"
        active.phase = "finished"
        active.trace = [(0., np.zeros(3), np.zeros(7), 0., np.zeros(3), np.zeros(8),
                         np.zeros(4), np.zeros(4), np.zeros(4))]
        active = run.advance(active, pose, (i+1)*32.)
        if not active:
            break
    assert active is None
    result = run.report((i+1)*32.)
    assert result["success"] == (fault is None)
    assert len(result["cycles"]) == (2 if fault == "lost" else 3)
    assert result["harvested_count"] == {None: 3, "failed": 2, "lost": 1}[fault]
    assert result["outcome"] == {None: "harvest_complete", "lost": "prior_fruit_outside_bin",
                                 "failed": "no_grasp"}[fault]


@pytest.mark.parametrize("job", ["A2", "A3"])
def test_green_fruit_is_protected(job, tmp_path):
    from ambench_harness.unified.sequence import WorkSequence
    case, = suite(job)
    scene = scene_for(case)
    active = TransferTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path, duration=18.))
    active.start_task({}, scene)
    run = WorkSequence(active, scene)
    active.success = True
    green = case["protected_fruit"][-1]

    def pose(path):
        shift = .02 if path == green else .001
        return np.array(scene["objects"][path])+[0., 0., shift], [1., 0., 0., 0.]

    run.check_protected(active, pose)
    assert not active.success and active.outcome == "protected_fruit_moved"
    assert run.violations == [green]


def test_physical_insert_requires_two_open_bores_and_movable_parts():
    pytest.importorskip("pxr")
    from pxr import Usd
    from ambench_harness.unified.check import inspect_receiver
    from ambench_harness.unified.interiors import Set
    stage = Usd.Stage.CreateInMemory()
    kit = Set(stage)
    order = missions.order_for(suite("I2")[0])
    missions.build_receiver(kit, order)
    for path in (assembly.PLATE, assembly.PIN):
        assembly.body(kit, path)
    assert not inspect_receiver(stage, order)
    kit.box("Plug", np.array(assembly.BASE)-[0., 0., .01], (.015, .015, .01), "ffffff", True)
    assert "Blocked socket" in inspect_receiver(stage, order)
    stage.RemovePrim(f"/World/Set/Plug_{kit.index}")
    assert not inspect_receiver(stage, order)
    stage.RemovePrim(assembly.PLATE+"/Rail1")
    assert inspect_receiver(stage, order)


def test_open_fork_supports_shoulder_and_leaves_shaft_and_jaws_clear():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    from ambench_harness.unified.check import inspect_receiver
    from ambench_harness.unified.interiors import Set
    stage = Usd.Stage.CreateInMemory()
    kit = Set(stage)
    order = missions.order_for(suite("I2")[0])
    missions.build_receiver(kit, order)
    for path in (assembly.PLATE, assembly.PIN):
        assembly.body(kit, path)
    sections = [UsdGeom.Cylinder.Get(stage, assembly.PIN+"/"+part)
                for part in ("Shaft", "Shoulder", "Grip", "Cap")]
    shaft, shoulder, grip, cap = sections
    assert shaft.GetRadiusAttr().Get() == .010 and shaft.GetHeightAttr().Get() == .062
    bands = [UsdGeom.Mesh.Get(stage, assembly.PIN+"/"+name) for name in assembly.BANDS]
    assert len(bands) == 2 and grip.GetRadiusAttr().Get() < .020
    total = sum(p.GetHeightAttr().Get() for p in sections)
    for band in bands:
        points = np.asarray(band.GetPointsAttr().Get())
        np.testing.assert_allclose(np.ptp(points, axis=0), [.048, .024*np.sqrt(3), .014], atol=1e-7)
        for y in (points[:,1].min(), points[:,1].max()):
            face = points[points[:,1]==y]
            assert len(face) == 4 and np.ptp(face[:,0]) == pytest.approx(.024)
        total += np.ptp(points[:,2])
    assert total == pytest.approx(.142)
    cache = UsdGeom.BBoxCache(0, ["default"])
    forks = [p for p in stage.Traverse() if p.GetName().startswith("PinFork_")]
    assert len(forks) == 2
    boxes = sorted([cache.ComputeWorldBound(f).ComputeAlignedRange() for f in forks],
                   key=lambda b: b.GetMin()[1])
    x, y, z = assembly.FEED
    assert z > assembly.BENCH+.008
    for b in boxes:
        assert b.GetMin()[0] < x < b.GetMax()[0]
        assert b.GetMax()[2] == pytest.approx(z+.062)
    assert .010 < y-boxes[0].GetMax()[1] < shoulder.GetRadiusAttr().Get()
    assert .010 < boxes[1].GetMin()[1]-y < shoulder.GetRadiusAttr().Get()
    assert not inspect_receiver(stage, order)
    hull = UsdPhysics.MeshCollisionAPI(bands[0].GetPrim()).GetApproximationAttr()
    hull.Set("boundingSphere")
    assert "Invalid pin section LowerBand" in inspect_receiver(stage, order)
    hull.Set("convexHull")
    for name, point in [("Blocked shaft view", [x-.035, y, z+.035]),
                        ("Blocked jaw approach", [x, y+.05, z+.08])]:
        kit.box("Blocker", point, (.01, .01, .01), "ffffff", True)
        assert name in inspect_receiver(stage, order)
        stage.RemovePrim(f"/World/Set/Blocker_{kit.index}")
    UsdPhysics.CollisionAPI(forks[0]).GetCollisionEnabledAttr().Set(False)
    assert any("PinFork" in e for e in inspect_receiver(stage, order))


def test_pin_survey_is_an_oblique_wrist_station_before_live_top_down_pick(tmp_path):
    pytest.importorskip("pxr")
    from ambench_harness.unified.sequence import first_trial, AccessTrial
    case, = suite("I2")
    scene = scene_for(case)
    scene["objects"][assembly.PIN] = np.add(assembly.FEED, [0., 0., .002+assembly.PIN_H/2])
    active = first_trial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path, duration=18.))
    assert isinstance(active, AccessTrial)
    start = active.start_task({}, scene)
    np.testing.assert_allclose(start["spawn_tool_position_m"], assembly.PIN_SURVEY)
    assert active.needs_observation(0.) and active.inspect_pin
    assert list(active.route) == [assembly.PIN_CLEAR, assembly.PIN_VIEW]
    assert assembly.PIN_CLEAR[:2] == assembly.PIN_SURVEY[:2]
    assert assembly.PIN_CLEAR[2] > assembly.PIN_VIEW[2]
    assert case["arm_init_deg"] == suite("I3")[0]["arm_init_deg"]
    assert missions.rotation(active.survey_quat).as_euler("xyz", degrees=True)[1] == pytest.approx(30.)
    assert missions.rotation(active.view_quat).as_euler("xyz", degrees=True)[1] == pytest.approx(88.)
    lifted = np.array([0., 0., assembly.SUPPORT_Z+.14, 1., 0., 0., 0., -1.])
    lower, = missions.motion(case, "lower", lifted, [.18, 0., 0.])
    assert lower[2] == pytest.approx(assembly.BASE[2]+assembly.PLATE_SIZE[2]+.008)


@pytest.mark.parametrize("job,part", [("I2","pin"), ("I3","pin"), ("I3","plate")])
@pytest.mark.parametrize("historical", [False, True])
def test_carry_speed_is_uniform_except_for_archived_experts(tmp_path, job, part, historical):
    case, = suite(job)
    case.update(task=part, target="/World/"+part)
    active = TransferTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path, duration=18.))
    active.execution = {"historical": historical}
    speed = .075 if historical and part == "pin" else .15
    active.adapter = SimpleNamespace(gripper=SimpleNamespace(tip_offset=np.array([.18,0.,0.])))
    active.motion = {}
    active.command = np.array([.055, -.33, 1.30, 1., 0., 0., 0., -1.])
    active._advance_phase("carry")
    active._advance_phase("lower")
    carry, lower = active.steps
    assert carry.speed == speed and lower.speed == .10
    assert case["carry_budget_s"] == 36.
    travel_s = 1.875*np.linalg.norm(carry.goal[:3]-active.command[:3])/speed
    assert travel_s + 9. < case["carry_budget_s"]


@pytest.mark.parametrize("pin", [True, False])
def test_industrial_demo_clears_shoulder_but_keeps_plate_grasp(monkeypatch, pin):
    from ambench_harness.tools.backends import grasp
    from ambench_harness.unified.experts import support_grasp

    xy = assembly.FEED[:2] if pin else (-.29, -.39)
    cloud = np.array([[*xy, 1.]])
    monkeypatch.setattr(grasp, "cloud_from_view", lambda view: (cloud, [0], [0]))
    monkeypatch.setattr(grasp, "plan_ranked_grasps", lambda candidates, *a, **kw: candidates[0])
    view = SimpleNamespace(optical_to_local=np.eye(3), origin=np.zeros(3))
    obj = SimpleNamespace(view=view, mask=np.ones((1, 1), dtype=bool))
    hand = SimpleNamespace(front=.194, tip_offset=np.array([.18, 0., 0.]))
    ctx = SimpleNamespace(target_observations={"target": obj}, gripper=hand, diagnostics={})
    candidate = support_grasp({"target": "target"}, ctx)
    bottom = assembly.SUPPORT_Z + assembly.SHOULDER_H if pin else assembly.BENCH
    np.testing.assert_allclose(candidate[:3], [*xy, bottom+.008+.014])


@pytest.mark.parametrize("dx,dz,tilt,plate_dx,expected", [
    (0., 0., 0., 0., True), (.006, 0., 0., .002, True),
    (.012, 0., 0., .005, False), (.007, 0., 0., -.007, False),
    (0., .02, 0., 0., False), (0., .064, 0., 0., False),
    (0., 0., 10., 0., False), (0., 0., 180., 0., False),
])
def test_pin_must_cross_plate_and_enter_socket(dx, dz, tilt, plate_dx, expected):
    base = np.array(assembly.BASE)
    center = base + [dx, 0., .042 - assembly.SHAFT_L + assembly.PIN_H/2 + dz]
    plate = base + [plate_dx, 0., .021]
    judge = PlacementJudge(suite("I2")[0], [.052, .052, assembly.PIN_H])
    judge.attitude = Rotation.from_euler("y", tilt, degrees=True)
    judge.plate_pose = (plate, Rotation.identity())
    assert all(judge.conditions(center, base+[0., 0., .3])) == expected
    if expected:
        assert judge.seating["insertion_m"] == pytest.approx(.020)


@pytest.mark.parametrize("placed,inserted", [(False, False), (True, False), (True, True)])
def test_assembly_uses_one_adapter_and_requires_both_cycles(tmp_path, placed, inserted):
    from ambench_harness.unified.sequence import WorkSequence
    case, = suite("I3")
    scene = scene_for(case)
    active = TransferTrial(dict(case=case, method="geometry", output=tmp_path, reference=tmp_path, duration=18.))
    active.start_task({}, scene)
    adapter = active.adapter = object()
    run = WorkSequence(active, scene)
    for target, success in zip(case["assembly_steps"], (placed, inserted)):
        assert active.adapter is adapter and active.target == target
        if target == assembly.PIN:
            assert not active.inspect_pin and not active.check_reset
            assert list(active.route) == [assembly.PLATE_VIEW, assembly.PIN_SURVEY,
                                          assembly.PIN_CLEAR, assembly.PIN_VIEW]
        active.success = success
        active.outcome = "delivery_success" if success else "no_grasp"
        active.phase = "finished"
        active.trace = [(0., np.zeros(3), np.zeros(7), 0., np.zeros(3), np.zeros(8),
                         np.zeros(4), np.zeros(4), np.zeros(4))]
        active = run.advance(active, None, 35.)
        if not active:
            break
    result = run.report(35.)
    assert active is None and result["installed"] == (placed and inserted)
    assert len(result["cycles"]) == 1+placed


def test_seeded_layout_and_order_are_independent():
    spec = dict(mission="work_order", seeds=list(range(101,121)), jobs=["K3","A3","I2"])
    rows = missions.suite(spec)
    other = missions.suite(dict(spec, harvest_order="nearest_bin"))
    assert {r["initial_open_m"] for r in rows if r["job"] == "K3"} == {0.,.06,.12}
    assert len({tuple(r["layout"]["plate"]) for r in rows if r["job"] == "I2"}) == 20
    assert any(a["target"] != b["target"] for a,b in zip(rows, other))
    for a, b in zip(rows, other):
        assert a["layout"] == b["layout"]
        if a["job"] == "A3":
            assert set(a["targets"]) == set(b["targets"]) and a["id"] != b["id"]
            assert len({p[0] for p in a["layout"].values()}) == 9
