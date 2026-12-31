"""X650 I1 control references. No simulated scores in these trajectory tests."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650.delivery import ARM, FPS, PHASES, SECONDS, TICKS, skid_height, trajectory
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.l1 import start_position
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.workcell import make_case


def test_orchard_rebuilds_for_each_seed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    from ambench_harness.x650.l1 import orchard_batch

    calls = []
    def launch(command, check):
        assert check
        calls.append(command)
        dest = Path(command[command.index("--output")+1])
        dest.mkdir()
        (dest / "result.json").write_text("{}")

    monkeypatch.setattr("subprocess.run", launch)
    args = SimpleNamespace(kit_root=None, seed=[102, 107], video=False, video_first=True,
                           device="cpu", slew_reference=False, compensation_limit_n=2.)
    orchard_batch(tmp_path, args)
    assert len(calls) == 2
    for i, cmd in enumerate(calls):
        assert cmd[cmd.index("--seed")+1] == str(args.seed[i])
        assert cmd[cmd.index("--kit-root")+1] == str(tmp_path / "kit")
        assert ("--video" in cmd) == (i == 0)
        assert (tmp_path / f"A1-{args.seed[i]}" / "result.json").exists()


@pytest.mark.parametrize("seed", range(101, 111))
def test_approach_and_placement_in_tool_frame(seed):
    case = make_case(seed)
    model = X650Model("tilt")
    x, y, table, degrees = case["layout"]["stock"]
    start = start_position(model, case, {"objects": {case["target"]: [x, y, table+.026]}})
    yaw = np.deg2rad((degrees + 90) % 180 - 90)
    grasp = dict(center=[x, y, table+.031], yaw=yaw)
    t, phase, base, velocity, heading, grip = trajectory(model, start, ARM, grasp, case["destination"])
    assert len(t) == TICKS and len(t[::HZ//FPS]) == SECONDS*FPS
    assert list(np.unique(phase)) == list(range(len(PHASES)))
    assert np.all(np.diff(phase) >= 0)
    np.testing.assert_allclose(np.diff(t), 1/HZ)
    assert np.linalg.norm(velocity[phase == 1], axis=1).max() <= .15
    assert np.max(np.abs(np.diff(grip))) * HZ < .2
    rot = Rotation.from_euler("z", heading[:, None])
    tcp = base + rot.apply(model.fk(ARM)["gripper_tcp_link"][:3, 3])
    np.testing.assert_allclose(tcp[0], np.add([x, y, table+.026], case["tool_offset_m"]))
    np.testing.assert_allclose(tcp[12*HZ], grasp["center"])
    np.testing.assert_allclose(tcp[36*HZ], np.add(case["destination"], [0., 0., .046]))
    assert np.linalg.norm(np.diff(tcp, axis=0), axis=1).max() * HZ <= .15
    assert np.max(np.abs(np.diff(heading))) * HZ <= .60
    assert np.max(np.diff(tcp[phase==0, 2])) * HZ <= .10
    assert tcp[-1, 2] > case["destination"][2] + .16
    assert grip[-1] == pytest.approx(.031)
    lowest = np.argmin(base[:, 2])
    assert skid_height((base[lowest], rot[lowest].as_matrix())) > table + .09


def test_grasp_location_independent_of_object_metadata():
    model = X650Model("tilt")
    case = make_case()
    start = start_position(model, case, {"objects": {case["target"]: [-.5, -.5, .946]}})
    grasp = dict(center=[-.42, -.30, .95], yaw=-.14)
    _, _, base, _, _, _ = trajectory(model, start, ARM, grasp, case["destination"])
    tcp = base[12*HZ] + Rotation.from_euler("z", -.14).apply(model.fk(ARM)["gripper_tcp_link"][:3, 3])
    np.testing.assert_allclose(tcp, grasp["center"])
