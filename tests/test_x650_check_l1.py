"""Synthetic recordings exercise the offline verifier, including real search and decoding."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import check_l1, delivery, l1, rgbd, workcell
from ambench_harness.x650.delivery import ARM, FPS, HZ, TICKS, VIEW_TICK
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import search


def record(out, seed, *, visible, job="I1"):
    """Raycast the flat visible face, then supply ideal states to the production CSV writer."""
    out.mkdir()
    model = X650Model("tilt")
    case = workcell.make_case(seed, job)
    x, y, z, degrees = case["layout"][case["target"].split("/")[-1]]
    rot = Rotation.from_euler("z", degrees, degrees=True)
    stock = case["target"]
    report = dict(seed=seed, receiver="tray", destination=case["destination"], anchors={stock: [0.]*3},
                  sizes={stock: np.abs(rot.as_matrix()) @ [.072, .045, .048]},
                  rotations={stock: np.roll(rot.as_quat(), 1)}, objects={stock: [x, y, z+.026]})
    home = l1.start_position(model, case, report)
    case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM), reset_link="gripper_tcp_link",
                base_init_m=home, finger_init_m=l1.OPEN)
    l1.save_json(out / "case.json", case)
    if job != "I1":
        # No-grasp archives with a landmark offset and a rotating free body.
        assert not visible
        anchor = np.array([.003, 0., .026])
        report["anchors"][stock] = anchor
        point = np.asarray(report["objects"][stock])
        settled = rot * Rotation.from_rotvec([.3, 0., 0.])
        l1.save_json(out / "settle.json", dict(
            initial=np.r_[point - rot.apply(anchor), rot.as_quat()],
            settled=np.r_[point - settled.apply(anchor), settled.as_quat()], displacement_m=0., turn_rad=.3))
    l1.save_json(out / (case["scene"] + ".json"), report)
    pose = rgbd.wrist_pose(model, (home, np.eye(3), None, None, ARM, None, None))
    f = 384*19.6/20.955
    k = np.array([[f, 0., 192.], [0., f, 192.], [0., 0., 1.]])
    v, u = np.indices((384, 384))
    rays = np.stack([(u-192)/f, (v-192)/f, np.ones_like(v)], axis=2) @ pose[:3, :3].T
    top = (z+.048-pose[2, 3])/rays[:, :, 2]
    local = (pose[:3, 3] + top[:, :, None]*rays - [x, y, z]) @ rot.as_matrix()
    mask = (np.abs(local[:, :, :2]) < [.036, .0225]).all(axis=2) & visible
    depth = np.where(mask, top, (z-pose[2, 3])/rays[:, :, 2]).astype(np.float32)
    np.savez_compressed(out / "wrist.npz", frame=8, mask=mask, depth=depth, K=k, camera_to_world=pose)
    meta = dict(platform="x650_tilt", engine="isaac_lab_physx", job=job, method="geometry",
                perception="wrist_axial_depth_and_instance_mask", retries=0, hz=HZ, seed=seed,
                frame=8, mask_pixels=int(mask.sum()), wrist_intrinsic=k, wrist_to_world=pose)
    if not visible:
        l1.save_json(out / "result.json", dict(meta, outcome="no_grasp", success=False,
                     detail="geometry_search_requires_target_mask",
                     stages=dict(grasp=False, transport=None, release=None, place=None, retreat=None)))
        return
    grasp = search(model, depth, mask, k, pose)
    l1.save_json(out / "grasp.json", grasp)
    t, _, base, _, yaw, _ = delivery.trajectory(model, home, ARM, grasp, case["destination"])
    turn = Rotation.from_euler("z", yaw[:, None])
    stock_pose = base + turn.apply(model.fk(ARM)["gripper_tcp_link"][:3, 3])
    stock_pose += [x, y, z+.024] - grasp["center"]
    stock_pose[t < 12.] = [x, y, z+.024]
    stock_pose[t >= 35.25] = np.add(case["destination"], [0., 0., .024])
    tick = 0

    def state():
        finger = .0218 if 12. <= t[tick] < 35.25 else .031
        return base[tick], turn[tick].as_matrix(), None, None, ARM, np.full(2, finger), np.zeros(4)

    def step(*args):
        nonlocal tick
        tick += 1
        return SimpleNamespace(thrust=np.zeros(4))

    plant = SimpleNamespace(report=report, state=state, stock_pose=lambda: np.r_[stock_pose[tick], rot.as_quat()])
    control = SimpleNamespace(model=model, step=step, compensation=SimpleNamespace(bias=np.zeros(3)))
    result = delivery.execute(plant, control, case, home, grasp, out, False)
    l1.save_json(out / "result.json", {**meta, **result})


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    out = tmp_path_factory.mktemp("records") / "I1-101"
    record(out, 101, visible=True)
    return out


@pytest.fixture
def episode(source, tmp_path):
    return shutil.copytree(source, tmp_path / "I1-101")


def test_mixed_controller_settings_do_not_form_a_batch(tmp_path):
    for seed in [101, 102]:
        out = tmp_path / f"I1-{seed}"
        record(out, seed, visible=False)
    path = out / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), compensation_limit_n=6.))
    assert "Controller settings" in check_l1.check(tmp_path)["errors"][0]


def _solver_log(out):
    """Exercise the production serializer with synthetic solver timing samples."""
    from ambench_harness.x650.arc_nmpc import ArcNMPC
    path = out / "result.json"
    data = json.loads(path.read_text())
    n = HZ + data.get("ticks", 0)
    samples = [(i, 0, i + 100_000) for i in range(n)]
    stats = ArcNMPC.save(SimpleNamespace(samples=samples, actuation=[], native=False), out)
    l1.save_json(path, dict(data, controller="arc_nmpc", nmpc=stats))
    return stats


def test_nmpc_includes_settling_and_all_flight_steps(episode):
    stats = _solver_log(episode)
    item = check_l1.check_episode(episode)
    assert item["controller"] == "arc_nmpc"
    assert item["nmpc"]["solves"] == TICKS + HZ == stats["solves"]
    record(episode.parent / "I1-102", 102, visible=False)
    assert "Controller settings" in check_l1.check(episode.parent)["errors"][0]


def test_nmpc_rejected_first_observation_still_has_settling(tmp_path):
    out = tmp_path / "I1-101"
    record(out, 101, visible=False)
    stats = _solver_log(out)
    assert check_l1.check_episode(out)["nmpc"]["solves"] == HZ
    path = out / "result.json"
    data = json.loads(path.read_text())
    for key in ("solves", "failures", "mean_ms", "p95_ms", "p99_ms"):
        l1.save_json(path, dict(data, nmpc={**stats, key: stats[key]+1}))
        assert key in check_l1.check(out)["errors"][0]
    l1.save_json(path, dict(data, controller="linear"))
    assert "Unexpected NMPC" in check_l1.check(out)["errors"][0]
    l1.save_json(path, data)
    csv = out / "nmpc.csv"
    rows = csv.read_text().splitlines()
    for row, reason in (("1,0,100000", "tick"), ("0,1,100000", "status"), ("0,0,0", "solve_ns"),
                        ("0,0,-1", "solve_ns"), ("0,0,0.5", "solve_ns")):
        csv.write_text("\n".join([rows[0], row, *rows[2:]]))
        assert reason in check_l1.check(out)["errors"][0]
    csv.write_text("\n".join(rows[:-1]))
    assert "nmpc.csv" in check_l1.check(out)["errors"][0]


def test_fast_control_requires_native_and_cannot_mix_in_one_batch(tmp_path):
    for seed in (101, 102):
        out = tmp_path / f"I1-{seed}"
        record(out, seed, visible=False)
        path = out / "result.json"
        raw = json.loads(path.read_text())
        assert check_l1.check_episode(out)["fast_control"] is False
        l1.save_json(path, dict(raw, fast_control=True))
        with pytest.raises(ValueError, match="fast_control"):
            check_l1.check_episode(out)
        l1.save_json(path, raw)
        _solver_log(out)
        arc = json.loads(path.read_text())
        l1.save_json(path, dict(arc, fast_control=True))
        with pytest.raises(ValueError, match="fast_control"):
            check_l1.check_episode(out)
        arc["nmpc"]["interface"] = "native"
        l1.save_json(path, dict(arc, fast_control=1))
        with pytest.raises(ValueError, match="fast_control"):
            check_l1.check_episode(out)
        l1.save_json(path, dict(arc, fast_control=seed == 101))
        assert check_l1.check_episode(out)["fast_control"] is (seed == 101)
    assert "Controller settings" in check_l1.check(tmp_path)["errors"][0]


def test_calibration_includes_rejected_grasps_in_denominator(episode):
    import runpy
    from pathlib import Path
    summarize = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                   "scripts/x650_l1_calibration.py"))["summarize"]
    record(episode.parent / "I1-102", 102, visible=False)
    report = check_l1.check(episode.parent, seeds=[101, 102])
    item = summarize(report)
    assert (item["trials"], item["grasp"], item["delivery"]) == (2, 1, 1)
    assert item["outcomes"] == {"delivery_success": 1, "no_grasp": 1}
    with pytest.raises(ValueError, match="Incomplete batch"):
        summarize(dict(report, verified=False))


def test_batch_including_reproducible_no_grasp(episode):
    root = episode.parent
    record(root / "I1-102", 102, visible=False)
    data = check_l1.check(root, seeds=[102, 101], video=True)
    assert data["verified"], data
    first, second = data["episodes"]
    assert first["success"] and first["audit_passed"] and first["video"] == "not_recorded"
    assert first["surface_profile"] == "flat" and not first["settle_checked"]
    assert "ros_reference_ticks" not in first
    assert not second["success"] and second["audit_passed"] is None and second["outcome"] == "no_grasp"
    assert "Expected seeds" in check_l1.check(root, seeds=[101, 102, 103])["errors"][0]
    (root / "I1-102" / "failure.txt").write_text("interrupted")
    data = check_l1.check(root)
    assert not data["verified"] and data["episodes"] == [first] and "failure.txt" in data["errors"][0]


def test_profiles_are_fixed_even_when_no_grasp(tmp_path):
    a1 = tmp_path / "A1-101"
    record(a1, 101, job="A1", visible=False)
    old = check_l1.check_episode(a1)
    assert old["surface_profile"] == "curved" and old["settle_checked"]
    assert not check_l1.check(a1, legacy_flat_k1=True)["verified"]
    path = a1 / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), surface_profile="flat"))
    assert "surface_profile" in check_l1.check(a1)["errors"][0]


def test_k1_legacy_mode_cannot_mix_profiles(tmp_path, monkeypatch):
    old, new = tmp_path / "K1-101", tmp_path / "K1-102"
    record(old, 101, job="K1", visible=False)
    record(new, 102, job="K1", visible=False)
    path = new / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), surface_profile="lid"))
    assert "--legacy-flat-k1" in check_l1.check(old)["errors"][0]
    monkeypatch.setattr("sys.argv", ["check_l1", str(old), "--legacy-flat-k1"])
    assert check_l1.main() == 0
    path = old / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), surface_profile="flat"))
    assert check_l1.check_episode(old, legacy_flat_k1=True)["surface_profile"] == "flat"
    assert check_l1.check_episode(new)["surface_profile"] == "lid"
    for legacy in (True, False):
        data = check_l1.check(tmp_path, legacy_flat_k1=legacy)
        assert not data["verified"] and len(data["episodes"]) == 1


def _record_view(out, monkeypatch, *, reject_again, video=False, observation_policy="v3"):
    """Drive the real two-view recorder with raycast depth and an ideal base servo."""
    from test_x650_search import render

    out.mkdir()
    model = X650Model("tilt")
    case = workcell.make_case(101, "K1")
    target = case["target"]
    x, y, z, angle = case["layout"]["meat_can"]
    center = np.array([x, y, z+.026])
    rot = Rotation.from_euler("z", angle, degrees=True)
    size = [.080, .056, .048]
    report = dict(seed=101, receiver="tray", destination=case["destination"], anchors={target: [0.]*3},
                  sizes={target: np.abs(rot.as_matrix()) @ size}, rotations={target: np.roll(rot.as_quat(), 1)},
                  objects={target: center})
    home = l1.start_position(model, case, report)
    case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(ARM), reset_link="gripper_tcp_link",
                base_init_m=home, finger_init_m=l1.OPEN)
    l1.save_json(out / "case.json", case)
    l1.save_json(out / (case["scene"] + ".json"), report)
    plant = SimpleNamespace(report=report, sim=None, scene=None, stock_pose=lambda: np.r_[center, rot.as_quat()])
    plant.current = home, np.eye(3), None, None, ARM, np.full(2, l1.OPEN), np.zeros(4)
    plant.state = lambda: plant.current
    exposures = []
    tick = -HZ  # The live runner first settles for one second.

    def step(state, pos, yaw, arm, finger, velocity=None):
        nonlocal tick
        tick += 1
        plant.current = pos, Rotation.from_euler("z", yaw).as_matrix(), None, None, arm, np.full(2, finger), np.zeros(4)
        return SimpleNamespace(thrust=np.zeros(4))

    def snapshot(sim, scene, model, state, **kwargs):
        exposures.append(tick)
        base, axes = state[:2]
        local = (center - base) @ axes
        yaw = np.deg2rad(angle) - np.arctan2(axes[1, 0], axes[0, 0])
        offset = model.fk(ARM)["gripper_tcp_link"][:3, 3] - local
        depth, mask, k, _ = render(model, local, yaw, offset, size=size)
        if tick == 0 or reject_again:
            depth[~mask] = 0.  # No observable insertion volume.
        return dict(depth=depth, mask=mask, K=k, camera_to_world=rgbd.wrist_pose(model, state),
                    frame=8*len(exposures), rgb=np.zeros((*mask.shape, 3), np.uint8))

    control = SimpleNamespace(model=model, step=step, nonlinear=False, slew_reference=False,
                              compensation=SimpleNamespace(bias=np.zeros(3), limits=[2., 1., 1.]))
    monkeypatch.setattr(l1, "make_control", lambda *a, **kw: control)
    monkeypatch.setattr(rgbd, "snapshot", snapshot)
    monkeypatch.setattr(rgbd, "aim_overview", lambda *a: None)
    monkeypatch.setattr(rgbd, "overview_frame", lambda *a: np.zeros((16, 16, 3), np.uint8))
    result = l1.run(plant, model, case, home, out, video, active_view=True, observation_policy=observation_policy)
    assert result["fast_control"] is False
    assert exposures == [0, VIEW_TICK]
    assert tick == result["ticks"] == (VIEW_TICK if reject_again else TICKS)
    l1.save_json(out / "result.json", result)
    return out


def test_reframed_lid_uses_both_measured_camera_poses(tmp_path, monkeypatch):
    out = _record_view(tmp_path / "K1-101", monkeypatch, reject_again=False)
    item = check_l1.check_episode(out)
    assert item["viewpoint_tick"] == VIEW_TICK and item["viewpoint_mode"] == "on_rejection"
    assert item["outcome"] == "extraction_not_held"  # The stand-in object stays still.
    file = out / "viewpoint.json"
    view = json.loads(file.read_text())
    for key, value in (("failure", "wrong"), ("tick", VIEW_TICK-1), ("plan", dict(view["plan"], yaw=.9)),
                       ("base_xyz", [0., 0., 0.])):
        l1.save_json(file, dict(view, **{key: value}))
        assert not check_l1.check(out)["verified"]
    l1.save_json(file, view)
    path = out / "wrist_initial.npz"
    with np.load(path) as saved:
        initial = dict(saved)
    np.savez(path, **dict(initial, frame=16))
    assert "frame order" in check_l1.check(out)["errors"][0]
    depth = initial["depth"].copy()
    depth[~initial["mask"]] = 1.
    np.savez(path, **dict(initial, depth=depth))
    assert "first rejection" in check_l1.check(out)["errors"][0]


def test_second_rejection_only_verifies_executed_prefix(tmp_path, monkeypatch):
    pytest.importorskip("imageio_ffmpeg")
    out = _record_view(tmp_path / "K1-101", monkeypatch, reject_again=True, video=True)
    result = json.loads((out / "result.json").read_text())
    assert result["video_frames"] == 126 and result["seconds"] == 5.25
    _solver_log(out)
    item = check_l1.check_episode(out, video=True)
    assert item["nmpc"]["solves"] == HZ + VIEW_TICK
    assert item["video"] == "verified" and item["outcome"] == "no_grasp" and not item["success"]
    assert item["stages"]["grasp"] is False and item["stages"]["transport"] is None
    file = out / "flight.csv"
    lines = file.read_text().splitlines()
    file.write_text("\n".join(lines[:-1]))
    assert "flight.csv" in check_l1.check(out)["errors"][0]
    file.write_text("\n".join(lines))
    (out / "viewpoint.json").unlink()
    assert "viewpoint.json" in check_l1.check(out)["errors"][0]


def test_no_view_possible_and_single_view_can_not_mix(tmp_path):
    for seed in (101, 102):
        out = tmp_path / f"K1-{seed}"
        record(out, seed, visible=False, job="K1")
        file = out / "result.json"
        data = dict(json.loads(file.read_text()), surface_profile="lid")
        if seed == 102:
            data.update(viewpoint_mode="on_rejection", viewpoint_error="geometry_search_viewpoint_no_target_depth")
        l1.save_json(file, data)
    report = check_l1.check(tmp_path)
    assert len(report["episodes"]) == 2 and "Viewpoint settings" in report["errors"][0]
    l1.save_json(file, dict(data, viewpoint_error="wrong"))
    assert "viewpoint_error" in check_l1.check(out)["errors"][0]


def test_current_i1_requires_settling_and_matching_first_pose(episode):
    path = episode / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), surface_profile="flat"))
    assert "settle.json" in check_l1.check(episode)["errors"][0]
    root = np.loadtxt(episode / "states.csv", skiprows=1, delimiter=",", max_rows=1)[1:8]
    initial = root.copy()
    initial[2] += .002
    settle = dict(initial=initial, settled=root, displacement_m=.002, turn_rad=0.)
    path = episode / "settle.json"
    l1.save_json(path, settle)
    assert check_l1.check_episode(episode)["settle_checked"]
    for key in ("displacement_m", "turn_rad"):
        l1.save_json(path, dict(settle, **{key: .001}))
        assert key in check_l1.check(episode)["errors"][0]
    l1.save_json(path, dict(settle, initial=initial + [.015, 0, 0, 0, 0, 0, 0]))
    assert "initial" in check_l1.check(episode)["errors"][0]
    l1.save_json(path, dict(settle, settled=initial, displacement_m=0.))
    assert "settled position" in check_l1.check(episode)["errors"][0]
    changed = Rotation.from_quat(root[3:]) * Rotation.from_rotvec([.01, 0., 0.])
    l1.save_json(path, dict(settle, settled=np.r_[root[:3], changed.as_quat()], turn_rad=.01))
    assert "settled rotation" in check_l1.check(episode)["errors"][0]


@pytest.mark.parametrize("name,key,value", [
    ("grasp", "yaw", .81), ("case", "seed", 102), ("result", "mask_pixels", 0),
    ("result", "stages", {}), ("result", "audit", {"initial_valid": False}), ("result", "surface_profile", "lid"),
])
def test_inconsistent_results(episode, name, key, value):
    path = episode / (name + ".json")
    l1.save_json(path, dict(json.loads(path.read_text()), **{key: value}))
    result = check_l1.check(episode)
    assert not result["verified"] and key in result["errors"][0]


@pytest.mark.parametrize("name,col,expected", [
    ("states", 0, "time"), ("flight", 0, "time"), ("flight", 1, "phase"), ("flight", 16, "references"),
    ("flight", 2, "TCP position"), ("flight", 9, "TCP position"), ("flight", 5, "base quaternion"),
    ("states", 8, "TCP position"), ("states", 11, "TCP rotation"),
])
def test_broken_csv_timeline(episode, name, col, expected):
    path = episode / (name + ".csv")
    lines = path.read_text().splitlines()
    fields = lines[51].split(",")
    fields[col] = "0.123456"
    lines[51] = ",".join(fields)
    path.write_text("\n".join(lines))
    result = check_l1.check(episode)
    assert not result["verified"] and expected in result["errors"][0] and "50" in result["errors"][0]


def test_recompute_search_from_saved_depth(episode):
    path = episode / "wrist.npz"
    with np.load(path) as data:
        frame = dict(data)
    frame["depth"][frame["mask"]] = 0.
    np.savez(path, **frame)
    assert not check_l1.check(episode)["verified"]


def test_rounded_timestamp_columns(episode):
    for name in ("states.csv", "flight.csv"):
        path = episode / name
        header, *rows = path.read_text().splitlines()
        rounded = [f"{float(t):.6f},{rest}" for t, rest in (row.split(",", 1) for row in rows)]
        path.write_text("\n".join([header, *rounded]))
    assert check_l1.check(episode, seeds=[101])["verified"]


@pytest.fixture(scope="module")
def ros_recording(source, tmp_path_factory):
    path = shutil.copytree(source, tmp_path_factory.mktemp("ros") / "I1-101")
    result = path / "result.json"
    l1.save_json(result, dict(json.loads(result.read_text()), ros_reference_ticks=TICKS))
    flight = np.loadtxt(path / "flight.csv", skiprows=1, delimiter=",")
    t, base = flight[:, 0], flight[:, 16:19]
    velocity = np.gradient(base, 1./HZ, axis=0)
    plan = np.column_stack((t, base, velocity, flight[:, 19], flight[:, 9:12], flight[:, 20]))
    received = np.column_stack((plan, 2*np.arange(TICKS), t.round(9)))
    header = "t,ref_x,ref_y,ref_z,ref_vx,ref_vy,ref_vz,ref_yaw,ref_j1,ref_j2,ref_j3,ref_finger"
    np.savetxt(path / "ros_plan.csv", plan, header=header, delimiter=",", comments="")
    np.savetxt(path / "ros_received.csv", received, header=header+",seq,stamp", delimiter=",", comments="")
    return path


def test_ros_reference_can_skip_sequence_numbers(ros_recording):
    result = check_l1.check(ros_recording, seeds=[101])
    assert result["verified"], result
    assert result["episodes"][0]["ros_reference_ticks"] == 5040


@pytest.mark.parametrize("name,col,value,reason", [
    ("ros_plan", 4, 1., "ros_plan.csv"), ("ros_received", 10, 1., "ros_received.csv"),
    ("ros_received", 12, 98, "seq"), ("ros_received", 12, 99.5, "seq"),
    ("ros_received", 12, -2, "seq"), ("ros_received", 13, 50/HZ + 2.e-8, "stamp"),
])
def test_ros_mismatch(tmp_path, ros_recording, name, col, value, reason):
    out = shutil.copytree(ros_recording, tmp_path / "I1-101")
    path = out / (name+".csv")
    lines = path.read_text().splitlines()
    fields = lines[51].split(",")
    fields[col] = str(value)
    lines[51] = ",".join(fields)
    path.write_text("\n".join(lines))
    data = check_l1.check(out)
    assert not data["verified"] and reason in data["errors"][0] and "50" in data["errors"][0]


def test_ros_requires_metadata_and_both_logs(episode, ros_recording):
    result = episode / "result.json"
    local = json.loads(result.read_text())
    l1.save_json(result, dict(local, ros_reference_ticks=TICKS-1))
    assert "ros_reference_ticks" in check_l1.check(episode)["errors"][0]
    l1.save_json(result, dict(local, ros_reference_ticks=TICKS))
    shutil.copy(ros_recording / "ros_plan.csv", episode)
    assert "ros_received.csv" in check_l1.check(episode)["errors"][0]
    l1.save_json(result, local)
    assert "ros_reference_ticks" in check_l1.check(episode)["errors"][0]


def test_optional_decoding_checks_timestamps_count_and_ticks(episode):
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    ticks = np.arange(0, TICKS, HZ // FPS)
    path = episode / "result.json"
    l1.save_json(path, dict(json.loads(path.read_text()), video_frames=len(ticks), video_fps=FPS))
    np.savetxt(episode / "video_ticks.csv", ticks, fmt="%d", header="physics_tick", comments="")
    assert check_l1.check_episode(episode)["video"] == "unchecked"
    for fps, count in ((FPS, len(ticks)), (FPS+1, len(ticks)), (FPS, len(ticks)-1)):
        writer = ffmpeg.write_frames(str(episode / "overview.mp4"), size=(16, 16), fps=fps, codec="libx264")
        writer.send(None)
        for _ in range(count):
            writer.send(bytes(16*16*3))
        writer.close()
        if fps == FPS and count == len(ticks):
            assert check_l1.check_episode(episode, video=True)["video"] == "verified"
        else:
            with pytest.raises(ValueError, match="overview.mp4"):
                check_l1._video(episode)
    ticks[1] += 1
    np.savetxt(episode / "video_ticks.csv", ticks, header="physics_tick")
    with pytest.raises(ValueError, match="video_ticks.csv"):
        check_l1._video(episode)
