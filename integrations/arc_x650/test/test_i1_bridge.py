"""I1 lockstep command matching, independent of a ROS installation or simulator."""
from contextlib import closing
from pathlib import Path
import select
import socket
import sys
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc_x650.bridge import RosSide
from arc_x650.endpoint import ARM, FINGERS, HOST, Channel, SimEndpoint, joint_names


def header(ns=0):
    sec, nanosec = divmod(1_000_000_000 + ns, 10**9)
    return Obj(frame_id="world", stamp=Obj(sec=sec, nanosec=nanosec))


def command(ns=0, flag=1):
    zero = Obj(x=0., y=0., z=0.)
    return Obj(header=header(ns), position=Obj(x=1., y=-.25, z=1.2), yaw=.3, yaw_dot=0.,
               velocity=zero, acceleration=zero, trajectory_flag=flag,
               TRAJECTORY_STATUS_READY=1, TRAJECTORY_STATUS_COMPLETED=3)


def joints(ns=0, grip=.02):
    return Obj(header=header(ns), name=[*ARM, *FINGERS], position=[-.96, .61, -1.22, grip, grip])


def state(bridge, seq=0, stamp=1., session="first"):
    packet = dict(session=session, seq=seq, stamp=stamp, orientation=[1., 0., 0., 0.],
                  position=[0.] * 3, linear_velocity=[0.] * 3, angular_velocity=[0.] * 3,
                  joint_position=[0.] * len(bridge.names), joint_velocity=[])
    bridge.receive = lambda kind: [packet]
    return bridge.latest_state()


@pytest.fixture
def bridge(monkeypatch):
    # Use the production state and command paths with an in-memory packet sink.
    def init(self, variant, *ports):
        self.names = joint_names(variant)

    monkeypatch.setattr(Channel, "__init__", init)
    b = RosSide("tilt", require_synced_joints=True)
    b.packets = []
    b.send = b.packets.append
    return b


@pytest.mark.parametrize("joints_first", [True, False])
def test_either_order_consumes_both_halves(bridge, joints_first):
    state(bridge)
    first = lambda: bridge.accept_joints(joints())
    second = lambda: bridge.accept_position(command(), "arc")
    if not joints_first:
        first, second = second, first
    first()
    assert not bridge.packets
    second()
    packet, = bridge.packets
    assert packet["position"] == [1., -.25, 1.2] and packet["arm"] == [-.96, .61, -1.22]
    assert packet["gripper"] == .02 and packet["stamp"] == 1.
    second()
    assert len(bridge.packets) == 1
    state(bridge, seq=1)  # Repeated odometry for a frozen step.
    first()
    assert [p["seq"] for p in bridge.packets] == [0, 1]


@pytest.mark.parametrize("ns", [-100_000_000, -11, 11, 8_333_333])
def test_requires_current_odometry_and_current_stamp(bridge, ns):
    bridge.accept_joints(joints())
    bridge.accept_position(command(), "arc")
    state(bridge)
    bridge.accept_position(command(ns), "arc")
    bridge.accept_joints(joints(ns))
    bridge.accept_position(command(), "arc")
    assert not bridge.packets
    bridge.accept_joints(joints())
    assert len(bridge.packets) == 1


def test_both_halves_must_also_match_each_other(bridge):
    state(bridge, stamp=1. + 1/120)
    bridge.accept_position(command(8_333_333 + 10), "arc")
    bridge.accept_joints(joints(8_333_333 - 10))
    assert not bridge.packets
    bridge.accept_joints(joints(8_333_333))
    assert bridge.packets[0]["stamp"] == bridge.stamp


@pytest.mark.parametrize("waiting_for", ["position", "joints"])
def test_stop_is_immediate_and_clears_both_halves(bridge, waiting_for):
    state(bridge)
    if waiting_for == "position":
        bridge.accept_joints(joints())
    else:
        bridge.accept_position(command(), "arc")
    bridge.accept_position(command(flag=4), "arc")
    assert bridge.packets == [dict(type="reference", session="first", stamp=1., seq=0, stop=True)]
    if waiting_for == "position":
        bridge.accept_position(command(), "arc")
    else:
        bridge.accept_joints(joints())
    assert len(bridge.packets) == 1


def test_step_boundary_and_session_change_drop_incomplete_pairs(bridge):
    state(bridge)
    bridge.accept_joints(joints())
    state(bridge, seq=1, stamp=1.01)
    bridge.accept_position(command(10_000_000), "arc")
    assert not bridge.packets
    state(bridge, stamp=1.01, session="second")
    assert state(bridge, seq=2, stamp=1.02) is None  # delayed state in retired session
    bridge.accept_joints(joints(10_000_000))
    assert not bridge.packets
    bridge.accept_position(command(10_000_000), "arc")
    assert bridge.packets[0]["session"] == "second" and bridge.packets[0]["seq"] == 0
    bridge.accept_joints(joints(10_000_000))
    state(bridge, stamp=1.01, session="third")
    bridge.accept_position(command(10_000_000), "arc")
    assert len(bridge.packets) == 1


def test_default_keeps_position_only_and_recent_joint_behavior(bridge):
    other = RosSide("tilt")
    other.send = bridge.packets.append
    state(other)
    other.accept_position(command(), "arc")
    assert "arm" not in bridge.packets[0]
    other.accept_joints(joints())
    state(other, seq=1, stamp=1.01)
    other.accept_position(command(10_000_000), "arc")
    assert bridge.packets[1]["gripper"] == .02


def test_real_loopback_pair_and_stop():
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as a, \
            closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as b:
        try:
            a.bind((HOST, 0))
            b.bind((HOST, 0))
        except PermissionError:
            pytest.skip("No loopback binding on this host")
        ports = a.getsockname()[1], b.getsockname()[1]
    with RosSide("tilt", *ports, require_synced_joints=True) as ros, SimEndpoint("tilt", *ports) as sim:
        sim.send_state(stamp=1., position=[0.] * 3, orientation=[1., 0., 0., 0.],
                       linear_velocity=[0.] * 3, angular_velocity=[0.] * 3, arm=[0.] * 3,
                       gripper=.031, tilt=[0.] * 4)
        assert select.select([ros.sock], [], [], 1.)[0]
        assert ros.latest_state()["session"] == sim.session
        ros.accept_position(command(), "arc")
        assert not select.select([sim.sock], [], [], .01)[0]
        ros.accept_joints(joints())
        assert select.select([sim.sock], [], [], 1.)[0]
        assert sim.poll_reference(1.)["gripper"] == .02
        ros.accept_position(command(flag=4), "arc")
        assert select.select([sim.sock], [], [], 1.)[0]
        assert sim.poll_reference(1.) is None and sim.reference_seq == 1
