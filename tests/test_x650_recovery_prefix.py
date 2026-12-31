"""Synthetic control steps and images. Use the live stop paths and real archive verifier."""
from types import SimpleNamespace

import numpy as np
import pytest

from ambench_harness.x650 import recover_run as r


def _episode(folder, monkeypatch, stop, *, video=False, job="K1"):
    model = r.X650Model("tilt")
    case = r.workcell.make_case(201, "K1")  # Patched by the transfer adapter.
    assert case["job"] == job
    source, target = np.array([-.50, -.52, .944]), case["target"]
    report = dict(seed=201, receiver=case["receiver"], destination=case["destination"],
                  objects={target: source}, sizes={target: [.05, .05, .048]},
                  anchors={target: [0., 0., 0.]}, rotations={target: [1., 0., 0., 0.]})
    if job == "A1":
        report["support_vertices"] = {target:[[x,y,z] for x in (-.025, .025)
            for y in (-.025,.025) for z in (-.024,.024)]}
    home = r.l1.start_position(model, case, report)
    case.update(platform="x650_tilt", arm_init_deg=np.rad2deg(r.ARM), reset_link="gripper_tcp_link",
                base_init_m=home, finger_init_m=r.OPEN)
    r.save_json(folder/"case.json", case)
    r.save_json(folder/(case["scene"]+".json"), report)
    config = r._config("cpu", True, video)
    item = dict(condition="short" if job == "K1" else "lateral", agent="continue", seed=201)

    # Use the real FK at a single static arm pose, including the optical transform.
    frames = model.fk(r.ARM)
    monkeypatch.setattr(model, "fk", lambda *args, **kwargs: frames)
    state = (home, np.eye(3), np.zeros(3), np.zeros(3), r.ARM, np.full(2, r.OPEN), np.zeros(4))
    plant = SimpleNamespace(report=report, stock_pose=lambda: np.r_[source, 0., 0., 0., 1.],
                            state=lambda: state, scene=None, sim=None)
    steps = []

    def step(*args):
        steps.append(args)
        return SimpleNamespace(thrust=np.ones(4))

    control = SimpleNamespace(model=model, step=step, compensation=SimpleNamespace(bias=np.zeros(3)))
    cameras = []

    def frame(*args):
        cameras.append(len(steps))
        return dict(rgb=np.zeros((8, 8, 3), np.uint8), depth=np.ones((8, 8)), mask=np.ones((8, 8), bool),
                    K=np.eye(3), camera_to_world=r.rgbd.wrist_pose(model, state), frame=len(cameras))

    def evaluate(model, frame, *, previous=None):
        if stop == "zero":
            return "flat", None, "geometry_search_confirmed_collision"
        if (previous is None and stop != "direct") or stop == "view":
            return "flat", None, "geometry_search_unknown: synthetic refusal"
        center = source + [1., 0., 0.] if stop == "alignment" else source
        return "flat", dict(center=center, yaw=0.), None

    monkeypatch.setattr(r, "_frame", frame)
    monkeypatch.setattr(r.observation, "evaluate", evaluate)
    monkeypatch.setattr(r, "plan_view", lambda *args, **kwargs: dict(position=home+[.01, 0., 0.], yaw=0.))
    if video:
        # Small genuine H.264 stream to test the frame clock without requiring Isaac.
        ffmpeg = pytest.importorskip("imageio_ffmpeg")
        write = ffmpeg.write_frames
        monkeypatch.setattr(ffmpeg, "write_frames", lambda path, size, **kw: write(path, (16, 16), **kw))
        monkeypatch.setattr(r.rgbd, "aim_overview", lambda scene: None)
        monkeypatch.setattr(r.rgbd, "overview_frame", lambda *args: np.zeros((16, 16, 3), np.uint8))
    result = r._fly(plant, control, case, home, folder, item["condition"], item["agent"], video,
                    experiment=object())  # Any call to decide() would fail.
    n = len(steps)
    assert cameras == ([r.HZ] if stop in ("zero", "direct") else [r.HZ, r.HZ+r.delivery.VIEW_TICK])
    np.savetxt(folder/"nmpc.csv", np.c_[np.arange(n), np.zeros(n), np.full(n, 10000)],
               delimiter=",", header="tick,status,solve_ns", comments="", fmt="%d")
    record = dict(result, item=item, config=config,
                  nmpc=dict(interface="native", solves=n, failures=0, mean_ms=.01, p95_ms=.01, p99_ms=.01))

    def read():
        # Re-sign mutations so checksum checking cannot hide a weak semantic replay.
        files = {p.name:r.digest(p) for p in folder.iterdir() if p.name != "recovery.json"}
        r.save_json(folder/"recovery.json", dict(record, files=files))
        return r._read_episode(folder, item, config, model, experiment=object())

    result, trace = read()
    assert trace is None and result["excluded"] and "action" not in result
    assert n == r.HZ + result.get("ticks", 0)
    return result, read


def _trace(folder):
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        return dict(data)


@pytest.mark.parametrize("stop,frames", [("view", 126), ("handoff", 775)])
def test_video_ends_at_last_observed_tick(tmp_path, monkeypatch, stop, frames):
    record, read = _episode(tmp_path, monkeypatch, stop, video=True)
    assert record["video_frames"] == frames
    clock = tmp_path/"video_ticks.csv"
    assert int(clock.read_text().splitlines()[-1]) == (frames-1)*5
    clock.write_text(clock.read_text()+"9999\n")
    with pytest.raises(ValueError, match="video_ticks"):
        read()
    clock.unlink()
    with pytest.raises(ValueError, match="video"):
        read()


def test_rejected_alignment_has_no_grasp_and_cannot_lose_its_prefix(tmp_path, monkeypatch):
    result, read = _episode(tmp_path, monkeypatch, "alignment")
    assert result["detail"] == "geometry_search_unreachable_view_correction"
    data = _trace(tmp_path)
    assert data["flight"].shape == (630, 29) and data["states"].shape == (630, 17)
    assert np.all(data["flight"][:, 20] == r.OPEN)
    assert not {"grasp.json", "overview.mp4", "video_ticks.csv"} & result["files"].keys()
    data["boundary"][2] += .1
    np.savez_compressed(tmp_path/"trace.npz", **data)
    with pytest.raises(ValueError, match="optical pose"):
        read()
    (tmp_path/"trace.npz").unlink()
    with pytest.raises(ValueError, match="Missing executed prefix"):
        read()


def test_unrealized_handoff_validates_grasp_and_previous_commands(tmp_path, monkeypatch):
    result, read = _episode(tmp_path, monkeypatch, "handoff")
    assert result["excluded"] == "handoff_not_realized"
    data = _trace(tmp_path)
    assert len(data["states"]) == 3871 and len(data["flight"]) == len(data["velocities"]) == 3870
    path = tmp_path/"trace.npz"
    for key, index, error in (("flight", (10, 16), "references"), ("states", (8, 0), "states time"),
                              ("velocities", (-1, 1), "velocities"), ("boundary", (2,), "TCP position"),
                              ("flight", (100, -1), "compensation")):
        changed = data[key].copy()
        changed[index] += 9.
        np.savez_compressed(path, **dict(data, **{key:changed}))
        with pytest.raises(ValueError, match=error):
            read()
    np.savez_compressed(path, states=data["states"], flight=data["flight"])  # Legacy exclusion.
    with pytest.raises(ValueError, match="Incomplete"):
        read()
    np.savez_compressed(path, **data)
    grasp = r.load(tmp_path/"grasp.json")
    r.save_json(tmp_path/"grasp.json", dict(grasp, yaw=.3))
    with pytest.raises(ValueError, match="grasp"):
        read()


def test_zero_steps_do_not_generate_motion_or_video(tmp_path, monkeypatch):
    result, read = _episode(tmp_path, monkeypatch, "zero", video=True)
    assert not {"trace.npz", "video_ticks.csv", "overview.mp4"} & result["files"].keys()
    (tmp_path/"overview.mp4").touch()
    with pytest.raises(ValueError, match="video"):
        read()


def test_point_trial_transfer_preserves_lateral_references_without_video(tmp_path, monkeypatch):
    from scripts import x650_agent_trial as agent
    with agent._context("A1"):
        result, read = _episode(tmp_path, monkeypatch, "direct", job="A1")
        assert result["excluded"] == "handoff_not_realized"
        assert r.protocol.path is agent.carry_limits.path and result["video_frames"] == 0
        (tmp_path/"video_ticks.csv").touch()
        with pytest.raises(ValueError, match="video"):
            read()
