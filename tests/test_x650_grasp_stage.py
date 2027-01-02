"""Local control-flow, audit and corruption tests. No real flights are scored here."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.unified import missions
from ambench_harness.unified.stages import digest
from ambench_harness.x650 import benchmark as high, cloud_execution, delivery, expert_view as qa
from ambench_harness.x650 import grasp_stage as stage, grasp_stage_audit as audit
from ambench_harness.x650 import l1, rgbd, side_plan as plan, side_score, side_trial, workcell
from ambench_harness.x650.model import X650Model
from scripts import x650_grasp_stage as cli
from scripts import x650_parallel as parallel


@pytest.fixture(scope="module")
def model():
    return X650Model("tilt")


def test_frozen_texture_root_requires_original_path_and_contents(tmp_path, monkeypatch):
    from ambench_harness.unified import texture_assets as assets

    monkeypatch.delenv("AMBENCH_TEXTURES", raising=False)
    name = "plastered_wall_02_diff_1k.jpg"
    bundled = assets.texture_path(name)
    other = tmp_path / name
    other.write_bytes(bundled.read_bytes())
    layer = tmp_path / "scene.usda"
    layer.write_text(f"asset inputs:file = @{other.resolve()}@")
    with pytest.raises(ValueError, match="different texture path"):
        assets.check_texture_references(layer)
    monkeypatch.setenv("AMBENCH_TEXTURES", str(tmp_path))
    assets.check_texture_references(layer)
    assert assets.texture_path(name) == other.resolve()
    other.write_bytes(b"modified")
    with pytest.raises(ValueError, match="texture mismatch"):
        assets.check_texture_references(layer)
    monkeypatch.setenv("AMBENCH_TEXTURES", ".")
    with pytest.raises(ValueError, match="absolute path"):
        assets.texture_path(name)
    with pytest.raises(ValueError, match="basename"):
        assets.texture_path("../" + name)


def test_reuse_complete_inputs_never_calls_flight(tmp_path, monkeypatch):
    original, root = tmp_path/"original", tmp_path/"copy"
    root.mkdir()
    expected = cli.prepare_plan(["K1"], [7], tmp_path/"solver", transport="ros2")
    folder = parallel.folder(original, expected["cells"][0])
    folder.mkdir(parents=True)
    (folder/"exit.json").write_text('{"returncode":0}')
    (original/"plan.json").write_text(json.dumps(expected))
    (original/"progress.json").write_text(json.dumps(dict(planned=1, running=[])))
    monkeypatch.setattr(cli, "verify", lambda _:dict(ready=True, issues=[]))
    monkeypatch.setattr(audit, "inspect_flight", lambda *a: dict(outcome="prepared"))
    monkeypatch.setattr(parallel,"schedule",pytest.fail)
    monkeypatch.setattr(stage,"fly",pytest.fail)
    with pytest.raises(ValueError):
        cli.frozen_plan(original, dict(expected, transport="direct"))
    with pytest.raises(ValueError):
        cli.frozen_plan(original, dict(expected, seeds=[8]))
    assert cli.frozen_plan(original, expected) == expected
    cli.copy_prepared(original, root, expected)
    assert digest(root/"plan.json") == digest(original/"plan.json")
    assert audit.read(root/"prepared_source.json")["source"] == str(original)
    assert audit.read(root/"progress.json")["checked"] == 1
    (folder/"exit.json").rename(folder/"other.json")
    with pytest.raises(ValueError):
        cli.frozen_plan(original, expected)
    assert (root/"expert/K1-7/exit.json").is_file()


def test_nine_orders_keep_all_positions_and_high_industry(tmp_path, capsys):
    args = ["prepare", "--seed", *map(str, range(1501,1511)), "--gpu", "0",
            "--kit-roots", str(tmp_path/"kit"), "--arc-solver", str(tmp_path/"build"),
            "--output", str(tmp_path/"never"), "--dry-run"]
    assert cli.main(args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["scene"] == high.VERSIONS["geometry"]
    assert len(data["cells"]) == 110 and data["planned"] == 120
    assert data["targets"]["I1-1501"] == ["/World/old_lamp"]
    assert data["targets"]["I3-1501"] == ["/World/old_lamp", "/World/new_lamp"]
    assert len(data["targets"]["A3-1501"]) == 3
    assert not (tmp_path/"never").exists()
    assert not cli.summarize(data, [], [])["ready"]
    assert len(cli.summarize(data, [], [])["slots"]) == 120
    with pytest.raises(ValueError):
        cli.prepare_plan(["K1", "K1"], [1], "/solver")


def test_no_filtering_later_targets_on_failed_expert():
    data = cli.prepare_plan(["I3", "A3"], [1501], "/solver")
    accepted = dict(sha256="a", check=dict(qualified=True))
    row = dict(job="I3", method=None, target=None, seed=1501, entries=[accepted],
               outcome="expert_prefix_failed", grasped=None)
    report = cli.summarize(data, [row], [{"reason":"missing A3"}])
    assert not report["ready"]
    assert len(report["slots"]) == 5
    assert report["totals"][-1]["eligible"] == 1
    assert report["totals"][-1]["statuses"] == {
        "accepted":1, "expert_prefix_failed":1, "missing_evidence":3}
    assert report["totals"][-1]["grasps"] is None


def test_wrong_method_or_missing_reference_never_starts():
    with pytest.raises(ValueError):
        stage.Flight("cloud", 1)
    with pytest.raises(ValueError):
        stage.Flight("unknown", 1, Path("/unknown"), ["abc"])
    with pytest.raises(ValueError):
        stage.Flight(target=1)


def test_policy_only_receives_owned_sensor_values(model, monkeypatch):
    packet = {k:np.array([2.]) for k in (*qa.SENSOR, "instance", "actors", "landmark", "view")}
    def propose(model, frame, home, method):
        assert set(frame) == set(qa.SENSOR)
        assert method == "stable"
        frame["mask"][0] = 0
        home[0] = -5
        return "measured", None, "synthetic refusal"
    monkeypatch.setattr(cloud_execution, "top", propose)
    receipt = {}
    decision = stage.execute(model, "stable", packet, {}, {}, 0, 0, None, receipt,
                             lambda _:pytest.fail("simulated refusal must stop"))
    assert packet["mask"][0] == packet["view"][0] == 2.
    assert decision["stages"]["grasp"] is False and receipt == {"refusal":"synthetic refusal"}
    assert set(stage.cloud_grasp.POLICIES) == {"midpoint","cloud","stable"}


@pytest.mark.parametrize("key", [*stage.cloud_grasp.INPUTS,"instance","tick",*qa.STATE,"actors","landmark","view"])
def test_pair_checks_geometry_and_physical_state(key):
    packet = {k:np.array([0.]) for k in (*stage.cloud_grasp.INPUTS,"instance","tick",*qa.STATE,
                                          "actors","landmark","view","rgb")}
    live = {k:a.copy() for k,a in packet.items()}
    live["rgb"] += 1  # policy always receives the frozen RGB from the same file
    assert stage.match(packet, live) is None
    live[key] += .001
    assert stage.match(packet, live) == "changed_"+key


@pytest.mark.parametrize("job,index,key", [("I1",0,"old_grasp"), ("I2",0,"new_grasp"),
                                          ("I3",0,"old_grasp"), ("I3",1,"new_grasp")])
def test_judge_reads_only_selected_high_lamp_grasp(job, index, key):
    with high.scene(job, "geometry"):
        case = side_trial.make_case(job, 1501)
        assert stage.stage_verdict(case, index, dict(success=False, stages={key:True})) is True
        assert stage.stage_verdict(case, index, dict(success=False, stages={key:None})) is None


def test_independent_judge_ignores_later_drops():
    assert stage.stage_verdict({"job":"K1"}, 0, dict(success=False, stages={"grasp":True}))
    score = dict(success=False, cycles=[dict(stages={"grasp":True}),dict(stages={"grasp":False})])
    assert stage.stage_verdict({"job":"A3"}, 1, score) is False
    assert stage.stage_verdict({"job":"A3"}, 2, score) is None


@pytest.mark.parametrize("job", cli.batch.JOBS)
def test_flight_dispatch_selects_existing_scene_and_separate_stage(job, model, monkeypatch, tmp_path):
    called = []
    def launch(args, **kw):
        assert args[args.index("--job")+1] == job
        assert {"--arc-native", "--fast-control", "--video"} <= set(args)
        assert kw["trial"].__self__.method is None
        assert ("--station-jitter" in args) == job.startswith("I")
        if job in ("A1","K1"):
            assert kw["station"] is qa.overhead_home and "--no-active-view" in args
        else:
            case = side_trial.make_case(job, 1501)
            if job.startswith("I"):
                assert case["version"] == high.high_lamp.VERSION and case["seat"][2] == 3.05
                np.testing.assert_array_equal(plan.posture(model)[1], delivery.ARM)
            assert "station" not in kw
        called.append(1)
    monkeypatch.setattr(high.assets, "_assets", lambda:None)
    monkeypatch.setattr(l1 if job in stage.TOP else side_trial, "main", launch)
    stage.fly(job, 1501, tmp_path/"trial", tmp_path/"kit", tmp_path/"solver")
    assert called == [1] and "I1" in plan.JOBS


def test_stabilization_is_fixed_before_exposure_and_does_not_change_continuous_route():
    case = side_trial.make_case("A3", 1501)
    view = plan.station(case, {}, 0)
    original = plan.observation_prefix(case, view)
    first, hold = stage.observation_prefix(case, view)
    np.testing.assert_array_equal(original.tcp, first.tcp)
    assert len(hold) + np.count_nonzero(np.all(first.tcp == first.tcp[-1], axis=1)) == stage.HZ
    assert np.all(hold.grip == plan.OPEN) and np.all(hold.tcp == first.tcp[-1])
    assert np.all(hold.phases == "pick")
    assert len(plan.observation_prefix(case, view)) == len(original)
    assert stage.observation_prefix({"job":"I1"}, np.zeros(3)) == ()


def test_frozen_actor_and_station_checked_with_unfiltered_target(model, monkeypatch):
    with high.scene("I3","geometry"):
        case = side_trial.make_case("I3", 1501)
        case["station_jitter"] = True
        offset, arm = plan.posture(model)
        view = plan.station(case, case, 1)
        state = (view-offset, np.eye(3), np.zeros(3), np.zeros(3), arm, np.full(2,.031), np.zeros(4))
        plant = SimpleNamespace(report=case, scene=None, sim=None, state=lambda:state)
        def camera(sim, scene, model, state, *, target, record_instance):
            assert target == "/World/new_lamp" and record_instance
            pose, k = rgbd.wrist_pose(model,state), rgbd.wrist_intrinsics()
            q = k @ pose[:3,:3].T @ (case["supply"]-pose[:3,3])
            x, y = np.rint(q[:2]/q[2]).astype(int)
            mask = np.zeros(qa.SHAPE, bool)
            mask[y-14:y+15,x-10:x+11] = True
            return dict(rgb=np.repeat(mask[...,None],3,axis=2).astype("uint8"), instance=mask.copy(),
                        mask=mask, depth=np.where(mask, q[2]-.02, .5), frame=8, K=k, camera_to_world=pose)
        monkeypatch.setattr(rgbd, "snapshot", camera)
        monkeypatch.setattr(side_trial, "_actor", lambda plant,key:np.r_[case["objects"][key],0.,0.,0.,1.])
        packet, check = stage.observe(plant, model, "/World/new_lamp", arm, view, 10, case=case)
        assert check["qualified"] and packet["actors"].shape == (2,7)
        np.testing.assert_array_equal(packet["landmark"], case["supply"])
        with pytest.raises(ValueError, match="landmark"):
            stage.check_packet(model, packet, case, case, "/World/old_lamp", arm, view)
        with pytest.raises(ValueError, match="station"):
            stage.check_packet(model, packet, case, case, "/World/new_lamp", arm, view+.01)


def test_expert_access_or_prefix_failure_has_no_retry(tmp_path, monkeypatch):
    captured, moved = [], []
    def observe(*args, **kwargs):
        captured.append(args[2])
        return {"tick":0, "mask":np.ones((2,2),bool)}, dict(qualified=True)
    def transfer(*args):
        moved.append(1)
        return SimpleNamespace(tcp=[np.zeros(3)], phases=np.array(["pick"]))
    rec = SimpleNamespace(step=lambda i,route:None, rows={"t":[]}, arrays=lambda:{}, selected=[])
    monkeypatch.setattr(stage, "observe", observe)
    monkeypatch.setattr(plan, "transfer", transfer)
    monkeypatch.setattr(plan, "nominal_pick", lambda *a:np.zeros(3))
    monkeypatch.setattr(side_score, "score", lambda *a,**k:dict(stages=dict(old_retreat=False)))
    monkeypatch.setattr(stage, "execute", lambda *a:pytest.fail("no measured policy in preparation"))
    with high.scene("I3", "geometry"):
        case = side_trial.make_case("I3", 1501)
        result = dict(entries=[])
        stage.Flight()._reach(SimpleNamespace(report={}), None, case, tmp_path, None, rec,
                             plan.targets(case), None, np.zeros(3), result, False)
        assert result["outcome"] == "expert_prefix_failed"
        assert captured == ["/World/old_lamp"] and moved == [1]
    monkeypatch.setattr(plan, "start", lambda *a:np.zeros(3))
    monkeypatch.setattr(plan, "access", lambda *a:object())
    monkeypatch.setattr(side_score, "access_failed", lambda *a:True)
    result = dict(entries=[])
    stage.Flight()._reach(SimpleNamespace(report={}), None, {"job":"K3"}, tmp_path,
                         None, rec, ["can"], None, np.zeros(3), result, False)
    assert result == dict(entries=[], outcome="expert_access_failed")
    assert len(captured) == len(moved) == 1

class MockControl:
    """Local stand-in restricted to stationary setup, with no physics claims."""
    def __init__(self):
        self.controller = self
        self.count = 0

    def step(self, *args):
        self.count += 1

    def save(self, out):
        assert self.count == stage.HZ
        arr = np.column_stack((np.arange(self.count), np.zeros(self.count), np.ones(self.count)*1000000))
        np.savetxt(out/"nmpc.csv", arr, delimiter=",", header="tick,status,solve_ns", comments="", fmt="%d")
        return dict(solver="acados", interface="native", solves=self.count, failures=0,
                    mean_ms=1., p95_ms=1., p99_ms=1.)


def _synthetic_flight(root, data, model, monkeypatch, *, clipped=False, depth=.39, rgb=80, cell=None):
    """Run the real stage entry and audit around a temporary synthetic camera."""
    root.mkdir(exist_ok=True)
    l1.save_json(root/"plan.json", data)
    cell = cell or data["cells"][0]
    method, index, source, hashes = audit.worker_args(data, cell)
    out = parallel.folder(root, cell)
    out.mkdir(parents=True)
    _, job, seed = cell
    with missions.mesh_receiver(), high.scene(job, "geometry"):
        case = workcell.make_case(seed, job)
        name = case["target"]
        center = np.array([.3, .4, 1.])
        scene = dict(objects={name:center.tolist()}, sizes={name:[.11,.07,.083]}, anchors={name:[0.,0.,0.]})
        home = qa.overhead_home(model, case, scene)
        case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(delivery.ARM).tolist(),
                    reset_link="gripper_tcp_link", base_init_m=home.tolist(), finger_init_m=plan.OPEN)
        l1.save_json(out/"case.json", case)
        l1.save_json(out/(case["scene"]+".json"), scene)
        (out/(case["scene"]+".usda")).write_text("#usda 1.0\n# synthetic test fixture\n")
        state = (home, np.eye(3), np.zeros(3), np.zeros(3), delivery.ARM, np.full(2,.031), np.zeros(4))
        plant = SimpleNamespace(report=scene, scene=None, sim=None, stock_pose=lambda:np.r_[center,0.,0.,0.,1.],
                                state=lambda:state)
        def camera(sim, robot_scene, model, state, *, target, record_instance):
            assert target == name and record_instance
            pose, k = rgbd.wrist_pose(model, state), rgbd.wrist_intrinsics()
            q = k @ pose[:3,:3].T @ (center-pose[:3,3])
            x, y = np.rint(q[:2]/q[2]).astype(int)
            mask = np.zeros(qa.SHAPE, bool)
            lo = 0 if clipped else y-14
            mask[lo:y+15,x-10:x+11] = True
            image = np.repeat(mask[...,None], 3, axis=2).astype("uint8")*rgb
            return dict(rgb=image, instance=mask.copy(), mask=mask, depth=np.where(mask, depth, .5),
                        frame=8, K=k, camera_to_world=pose)
        monkeypatch.setattr(stage, "make_control", lambda *a, **kw:MockControl())
        monkeypatch.setattr(rgbd, "snapshot", camera)
        flight = stage.Flight(method, index, source, hashes)
        result = flight.overhead(plant, model, case, home, out, False, arc_solver=None)
        l1.save_json(out/"result.json", result)
        l1.save_json(out/"exit.json", dict(returncode=0, plan_sha256=digest(root/"plan.json"),
                                          files=audit.evidence_files(out)))
        return out


def test_preparation_refuses_clipped_frame_even_if_grasper_would_accept(tmp_path, model, monkeypatch):
    root = tmp_path/"clipped"
    data = cli.prepare_plan(["K1"], [1505], "/solver")
    monkeypatch.setattr(stage, "execute", lambda *a:pytest.fail("invalid image reached the policy"))
    _synthetic_flight(root, data, model, monkeypatch, clipped=True)
    report = cli.verify(root)
    assert report["issues"] == [] and not report["ready"]
    assert report["slots"][0]["reasons"] == "touches_border"
    with pytest.raises(ValueError, match="rejected"):
        cli.run_plan(root, ["stable"], "/solver")


def test_frozen_policy_input_reused_and_refusals_count(tmp_path, model, monkeypatch):
    root, test = tmp_path/"prepare", tmp_path/"run"
    data = cli.prepare_plan(["K1"], [1505], "/solver")
    out = _synthetic_flight(root, data, model, monkeypatch)
    assert cli.verify(root)["ready"]
    plan_data = cli.run_plan(root, ["cloud", "stable", "midpoint"], "/solver")
    seen = []
    def refuse(model, frame, view, method):
        assert frame["rgb"].max() == 80 and set(frame) == set(qa.SENSOR)
        seen.append(method)
        return "measured", None, "synthetic refusal"
    monkeypatch.setattr(cloud_execution, "top", refuse)
    original = digest(out/"input_1.npz")
    for cell in plan_data["cells"]:
        _synthetic_flight(test, plan_data, model, monkeypatch, rgb=81, cell=cell)
    assert seen == ["cloud","stable","midpoint"]
    report = cli.verify(test)
    assert report["issues"] == [] and report["ready"]
    assert {s["sha256"] for s in report["slots"]} == {original}
    assert all(t["grasps"] == 0 and t["eligible"] == 1 for t in report["totals"])
    assert all(r["entries"][0]["rgb_equal"] is False for r in report["flights"])
    assert digest(out/"input_1.npz") == original


def test_changed_physical_input_blocks_policy_and_rates(tmp_path, model, monkeypatch):
    root, run = tmp_path/"prepare", tmp_path/"run"
    _synthetic_flight(root, cli.prepare_plan(["K1"], [1507], "/solver"), model, monkeypatch)
    plan_data = cli.run_plan(root, ["stable"], "/solver")
    monkeypatch.setattr(stage, "execute", lambda *a:pytest.fail("unpaired input reached policy"))
    _synthetic_flight(run, plan_data, model, monkeypatch, depth=.40)
    report = cli.verify(run)
    assert report["issues"] == [] and not report["ready"]
    assert report["slots"][0]["mismatch"] == "changed_depth"
    assert report["totals"][0]["grasps"] is None


def test_changed_frozen_input_blocks_worker_and_admission(tmp_path, model, monkeypatch):
    root = tmp_path/"prepare"
    data = cli.prepare_plan(["K1"], [1507], "/solver")
    out = _synthetic_flight(root, data, model, monkeypatch)
    plan_data = cli.run_plan(root, ["stable"], "/solver")
    path = out/"input_1.npz"
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="Changed expert input"):
        _synthetic_flight(tmp_path/"run", plan_data, model, monkeypatch)
    assert not cli.verify(root)["ready"]
    with pytest.raises(ValueError, match="rejected"):
        cli.run_plan(root, ["stable"], "/solver")


def test_entry_audit_recomputes_image_quality_even_after_rehash(tmp_path, model, monkeypatch):
    root = tmp_path/"prepare"
    data = cli.prepare_plan(["K1"], [1507], "/solver")
    out = _synthetic_flight(root, data, model, monkeypatch, clipped=True)
    result = audit.read(out/"result.json")
    result["entries"][0]["check"].update(qualified=True, reasons=[])
    result["outcome"] = "prepared"
    l1.save_json(out/"result.json", result)
    receipt = audit.read(out/"exit.json")
    receipt["files"] = audit.evidence_files(out)
    l1.save_json(out/"exit.json", receipt)
    report = cli.verify(root)
    assert not report["ready"] and report["issues"]


@pytest.mark.parametrize("deg", [-60, -50, -7, 0, 7, 50, 60])
def test_expert_with_a_rotated_mesh_keeps_both_open_jaws_clear(model, deg):
    u = np.linspace(0., 2*np.pi, 360, endpoint=False)
    a = np.deg2rad(deg)
    x, y = .038*np.cos(u), .0248*np.sin(u)
    points = np.column_stack((x*np.cos(a)-y*np.sin(a), x*np.sin(a)+y*np.cos(a), 0.*x))
    opening = model.opening(plan.OPEN)
    yaw = stage.mesh_heading(points, opening)
    assert abs(yaw) <= np.deg2rad(40.)
    assert np.sign(yaw) == (0 if abs(deg)<10 else np.sign(deg))
    def room(angle):
        return opening/2-np.max(np.abs(points[:,1]*np.cos(angle)-points[:,0]*np.sin(angle)))
    assert room(yaw)>=stage.SIDE_MARGIN_M
    if yaw:
        assert room(yaw-np.sign(yaw)*np.deg2rad(1)) < stage.SIDE_MARGIN_M
    assert stage.mesh_heading(points[::-1], opening) == yaw


def test_mesh_heading_rejects_invalid_or_infeasible_expert_geometry(model):
    opening = model.opening(plan.OPEN)
    for bad in ([], [[0., 0.]], [[0., np.inf, 0.]], [[0., .08, 0.],[0., -.08, 0.]]):
        with pytest.raises(ValueError):
            stage.mesh_heading(bad, opening)


def test_new_prefix_uses_mesh_only_before_the_measured_grasp(model):
    case = side_trial.make_case("A3", 1501)
    target = case["targets"][0]
    points = np.array([[.02,.034,0.],[-.02,-.034,0.]])
    xyz = case["layout"][target.split("/")[-1]][:3]
    report = {"objects":{target:xyz}, "support_vertices":{target:points}}
    view = plan.station(case, report, 0)
    prefix = stage.observation_prefix(case,view)
    v = prefix[-1].tcp[-1]
    old = stage.expert_transfer(model, case, report, v, 0, None)
    route = stage.expert_transfer(model, case, report, v, 0)
    assert not old.heading.any() and route.heading.max() > 0.
    assert route.heading[-1] == 0. and route.grip[-1] == plan.OPEN
    assert np.count_nonzero(route.phases=="pick")+sum(map(len,prefix)) <= 18*stage.HZ
    assert np.all(route.heading[route.segments=="close"]==route.heading.max())
    with pytest.raises(ValueError, match="Unknown expert"):
        stage.expert_transfer(model, case, report, v, 0, "wrong")


def test_inherit_by_route_for_all_seeds_including_an_invalid_source(tmp_path,model,monkeypatch):
    old, new = tmp_path/"old", tmp_path/"new"
    legacy = cli.prepare_plan(["K1","A3"],[1501,1502],"/solver",expert_route=None)
    assert "expert_route" not in legacy
    for seed in legacy["seeds"]:
        _synthetic_flight(old,legacy,model,monkeypatch,cell=("expert","K1",seed),clipped=seed==1502)
    plan_data = cli.prepare_plan(legacy["jobs"],legacy["seeds"],"/solver",reuse=old)
    assert set(plan_data["reuse"]["receipts"]) == {"K1-1501","K1-1502"}
    assert all("A3" not in k for k in plan_data["reuse"]["receipts"])
    new.mkdir()
    l1.save_json(new/"plan.json",plan_data)
    report = cli.verify(new)
    assert len(report["slots"]) == 8 and not report["ready"]
    assert [s["status"] for s in report["slots"] if s["inherited"]] == ["accepted","invalid_expert_view"]
    with pytest.raises(ValueError,match="rejected"):
        cli.run_plan(new,["stable"],"/solver")
    with pytest.raises(ValueError,match="cannot be relaunched"):
        cli._worker("_worker",str(new),"expert","K1","1501",str(tmp_path/"kit"))
    with pytest.raises(ValueError,match="identical"):
        cli.prepare_plan(["K1","A3"],[1501],"/solver",reuse=old)
    path = old/"expert"/"K1-1501"/"exit.json"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError,match="Changed source"):
        audit.expert_folder(new,"K1-1501",plan_data)
    with pytest.raises(ValueError,match="plan changed"):
        cli.verify(new)


def test_unchanged_and_revised_sources_reach_correct_policy_input(tmp_path,model,monkeypatch):
    old, new = tmp_path/"old", tmp_path/"new"
    base = cli.prepare_plan(["K1","A3"],[1505],"/solver",expert_route=None)
    _synthetic_flight(old,base,model,monkeypatch,cell=("expert","K1",1505))
    data = cli.prepare_plan(base["jobs"],base["seeds"],"/solver",reuse=old)
    new.mkdir()
    l1.save_json(new/"plan.json", data)
    row = audit.inspect_flight(new,("expert","K1",1505),data)
    assert row["inherited"] and row["outcome"] == "prepared"
    cells = [["stable-1","K1",1505],["stable-3","A3",1505]]
    test = dict(data,mode="run",cells=cells,input=str(new),hashes={"K1-1505":["a"],"A3-1505":["b"]*3})
    assert audit.worker_args(test,cells[0])[2] == old/"expert"/"K1-1505"
    assert audit.worker_args(test,cells[1])[2] == new/"expert"/"A3-1505"
