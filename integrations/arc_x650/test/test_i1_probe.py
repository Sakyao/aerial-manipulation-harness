"""Exercise the I1 command protocol without importing ROS or opening sockets."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as Obj

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "x650_ros_probe.py"
PROBE = runpy.run_path(str(SCRIPT))
HEADER = "t,ref_x,ref_y,ref_z,ref_vx,ref_vy,ref_vz,ref_yaw,ref_j1,ref_j2,ref_j3,ref_finger\n"
N = 5040


def references():
    return [f"{i/120},{i/N},.1,1.3,.11,-.12,.13,-.4,-.8,.5,-1.2,.031\n" for i in range(N)]


@pytest.mark.parametrize("error", ["columns", "length", "stamp", "velocity", "gripper"])
def test_invalid_i1_plan(tmp_path, error):
    rows = references()
    header = HEADER
    if error == "columns":
        header = header.replace("ref_vx", "stock_x")
    elif error == "length":
        rows.pop()
    elif error == "stamp":
        rows[12] = rows[13]
    elif error == "velocity":
        rows[12] = rows[12].replace(",.11,", ",nan,")
    else:
        rows[12] = rows[12].replace(".031\n", ".045\n")
    path = tmp_path / "plan.csv"
    path.write_text(header + "".join(rows))
    with pytest.raises(ValueError, match="I1"):
        PROBE["i1_plan"](path)


@pytest.mark.parametrize("args", [["--i1-plan", "a"], ["--arc", "--i1-plan", "a", "--lift-plan", "b"]])
def test_i1_cli_requires_arc_and_one_plan(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *args])
    with pytest.raises(SystemExit) as error:
        PROBE["main"]()
    assert error.value.code == 2


def simulate(monkeypatch, path, ticks):
    class PositionCommand:
        TRAJECTORY_STATUS_READY = 1

        def __init__(self):
            self.position = Obj()
            self.velocity = Obj()

    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--arc", "--i1-plan", str(path)])
    for name, cls in (("geometry_msgs", Obj(PoseStamped=Obj)), ("sensor_msgs", Obj(JointState=Obj)),
                      ("nav_msgs", Obj(Odometry=Obj)), ("arcmsgs", Obj(PositionCommand=PositionCommand))):
        monkeypatch.setitem(sys.modules, name + ".msg", cls)

    subscriptions, sent = {}, {"joint_targets": [], "position_cmd": []}
    node = Obj(create_publisher=lambda _, topic, depth: Obj(publish=sent[topic].append),
               create_subscription=lambda _, topic, cb, depth: subscriptions.update({topic: cb}),
               destroy_node=lambda: None)
    # End the fake wall-clock timeout only after processing every simulated input.
    ticks = iter(ticks)
    clock = Obj(now=0.)
    monkeypatch.setitem(PROBE["main"].__globals__, "time", Obj(monotonic=lambda: clock.now))

    def spin_once(node, timeout_sec):
        i = next(ticks, None)
        if i is None:
            clock.now = 90.
            return
        if not path.exists():
            # The ROS process starts before Isaac Lab has generated the plan.
            path.write_text(HEADER + "".join(references()))
        stamp = Obj(sec=i//120, nanosec=round((i % 120)*1.e9/120))
        header = Obj(stamp=stamp, frame_id="world")
        position = Obj(x=min(i, N-1)/N, y=.1, z=1.3)
        if i == 0:
            subscriptions["joint_states"](Obj(
                name=["arm_j1_joint", "arm_j2_joint", "arm_j3_joint",
                      "gripper_left_joint", "gripper_right_joint"],
                position=[-.8, .5, -1.2, .031, .031]))
        subscriptions["odom_world"](Obj(header=header, child_frame_id="base_link",
                                         pose=Obj(pose=Obj(position=position))))

    monkeypatch.setitem(sys.modules, "rclpy", Obj(init=lambda: None, create_node=lambda *a, **k: node,
                                                  spin_once=spin_once, shutdown=lambda: None))
    PROBE["main"]()
    return sent


def test_current_i1_episode_repeats_tick_and_waits_for_terminal_state(tmp_path, monkeypatch, capsys):
    ticks = [0, 0, *range(1, N), N-1, N]
    sent = simulate(monkeypatch, tmp_path / "plan.csv", ticks)
    stats = json.loads(capsys.readouterr().out)
    assert stats["last_t"] == 42. and stats["unique_ticks"] == N
    assert stats["odometry"] == len(ticks)
    assert stats["sent"] == len(ticks) - 1
    assert len(sent["position_cmd"]) == len(sent["joint_targets"]) == stats["sent"]
    for tick, flight, joints in zip(ticks, sent["position_cmd"], sent["joint_targets"]):
        assert flight.header is joints.header
        stamp = flight.header.stamp
        assert stamp.sec == tick//120 and stamp.nanosec == round((tick % 120)*1.e9/120)
        assert flight.trajectory_flag == flight.TRAJECTORY_STATUS_READY
        assert flight.position.x == tick/N and flight.yaw == -.4
        assert (flight.velocity.x, flight.velocity.y, flight.velocity.z) == (.11, -.12, .13)
        assert joints.position == [-.8, .5, -1.2, .031, .031]


def test_i1_does_not_succeed_on_final_command_alone(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="probe failed"):
        simulate(monkeypatch, tmp_path / "plan.csv", range(N))


def test_i1_cannot_skip_a_reference(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="odometry stamp"):
        simulate(monkeypatch, tmp_path / "plan.csv", [0, 2])
