"""Protocol checks, plus real UDP exchanges when localhost is available."""
from contextlib import closing
import math
import os
from pathlib import Path
import select
import socket
import sys
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc_x650.bridge import RosSide, joint_reference, position_reference, seconds
from arc_x650.endpoint import ARM, FINGERS, HOST, TILTS, SimEndpoint, joint_names


def header(s=1, ns=0):
    return Obj(frame_id="world", stamp=Obj(sec=s, nanosec=ns))


def arc_command(flag=1):
    return Obj(header=header(), position=Obj(x=0., y=1., z=2.),
               velocity=Obj(x=0., y=-0.1, z=0.), acceleration=Obj(x=0., y=0., z=0.),
               yaw=1., yaw_dot=-0.05, trajectory_flag=flag,
               TRAJECTORY_STATUS_READY=1, TRAJECTORY_STATUS_COMPLETED=3)


def target():
    return Obj(header=header(), name=[*reversed(FINGERS), *reversed(ARM)],
               position=[.0156, .0156, 0., .4, -.4])


def state(stamp=1.):
    return dict(stamp=stamp, position=[0., 0., 1.5], orientation=[1, 0, 0, 0],
                linear_velocity=[0., 0., 0.], angular_velocity=[0., 0., 0.],
                arm=[-.4, .4, 0], gripper=.0156)


def ports():
    with closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as a, \
            closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as b:
        try:
            a.bind((HOST, 0))
            b.bind((HOST, 0))
        except PermissionError:
            pytest.skip("UDP loopback bind is prohibited on this host")
        return a.getsockname()[1], b.getsockname()[1]


def wait_packet(channel):
    # sendto() may return before the loopback datagram reaches a nonblocking socket.
    assert select.select([channel.sock], [], [], 1.)[0], "loopback datagram timed out"


@pytest.mark.parametrize("flag", [0, 4, 5, 6, 7, 255])
def test_abort_invalid_and_empty_references_are_not_commands(flag):
    assert position_reference(arc_command(flag), "arc") is None


def test_ros_stamp_and_yaw_reference():
    point = Obj(x=1., y=-2., z=0.)
    q = Obj(w=math.sqrt(.5), x=0., y=0., z=-math.sqrt(.5))
    goal = Obj(header=header(0, 250000000), pose=Obj(orientation=q, position=point))
    assert seconds(goal) == .25
    values = position_reference(goal, "pose")
    assert values["yaw"] == pytest.approx(-math.pi / 2)
    assert values["position"] == [1, -2, 0]
    assert values["velocity"] == values["acceleration"] == [0, 0, 0]
    for s, ns in [(-1, 0), (1, 10**9), (1, -1)]:
        goal.header = header(s, ns)
        with pytest.raises(ValueError):
            seconds(goal)


def test_named_targets_metadata_and_limits():
    msg = target()
    assert joint_reference(msg) == ([-.4, .4, 0], .0156)
    assert joint_names("quad") == ARM + FINGERS
    assert joint_names("tilt") == ARM + FINGERS + TILTS
    with pytest.raises(ValueError):
        joint_names("hexa")
    msg.position[0:2] = [.045, .045]
    with pytest.raises(ValueError):
        joint_reference(msg)


def test_arc_source_contract():
    """Optional check against a local checkout, without importing ROS."""
    root = os.environ.get("ARC_SOURCE")
    if not root:
        pytest.skip("Set ARC_SOURCE to check the local ARC message definitions")
    msg = Path(root) / "msgs" / "msg"
    definition = (msg / "PositionCommand.msg").read_text().splitlines()
    fields = {line.split("#", 1)[0].strip() for line in definition}
    assert {
        "std_msgs/Header header", "geometry_msgs/Point position",
        "geometry_msgs/Vector3 velocity", "geometry_msgs/Vector3 acceleration",
        "float64 yaw", "float64 yaw_dot", "uint8 trajectory_flag",
        "uint8 TRAJECTORY_STATUS_READY = 1", "uint8 TRAJECTORY_STATUS_COMPLETED = 3",
    } <= fields
    assert "float64[4] arm_joint" in (msg / "UamCommand.msg").read_text().splitlines()


def test_arc_generated_message():
    """Validate actual generated arcmsgs fields when the workspace is sourced."""
    cls = pytest.importorskip("arcmsgs.msg").PositionCommand
    command = cls()
    command.header.frame_id = "world"
    command.trajectory_flag = cls.TRAJECTORY_STATUS_READY
    command.position.z, command.velocity.x, command.yaw_dot = 1.2, .15, .5
    assert position_reference(command, "arc") == {
        "position": [0., 0., 1.2], "velocity": [.15, 0., 0.],
        "acceleration": [0., 0., 0.], "yaw": 0., "yaw_dot": .5,
    }


@pytest.mark.parametrize("variant", ["tilt", "quad"])
def test_state_and_command_exchange(variant):
    p = ports()
    with RosSide(variant, *p) as ros, SimEndpoint(variant, *p) as sim:
        angles = [.02, 0, -.01, .03] if variant == "tilt" else []
        sim.send_state(**state(), tilt=angles or None)
        wait_packet(ros)
        obs = ros.latest_state()
        assert obs["orientation"] == [1, 0, 0, 0]
        assert obs["joint_position"] == [-.4, .4, 0, .0156, .0156] + angles
        assert ros.names == ARM + FINGERS + (TILTS if angles else ())
        ros.accept_joints(target())
        ros.accept_position(arc_command(), "arc")
        wait_packet(sim)
        assert sim.poll_reference(1.) == dict(position=[0, 1, 2], velocity=[0, -.1, 0],
            acceleration=[0, 0, 0], yaw=1., yaw_dot=-.05, arm=[-.4, .4, 0], gripper=.0156)
        assert sim.poll_reference(1.15)["gripper"] == .0156
        assert sim.poll_reference(1.251) is None


def test_measure_fingers_independently():
    p = ports()
    with RosSide("quad", *p) as ros, SimEndpoint("quad", *p) as sim:
        sim.send_state(**dict(state(), gripper=[.025, .024]))
        wait_packet(ros)
        assert ros.latest_state()["joint_position"][-2:] == [.025, .024]


def test_no_implicit_hold_on_abort():
    p = ports()
    with RosSide("quad", *p) as ros, SimEndpoint("quad", *p) as sim:
        sim.send_state(**state())
        wait_packet(ros)
        ros.latest_state()
        ros.accept_position(arc_command(3), "arc")
        wait_packet(sim)
        assert sim.poll_reference(1.)["yaw"] == 1.
        ros.accept_position(arc_command(4), "arc")
        wait_packet(sim)
        assert sim.poll_reference(1.) is None


def test_chronology_and_malformed_packets():
    p = ports()
    with RosSide("quad", *p) as ros, SimEndpoint("quad", *p) as sim:
        sim.send_state(**state(2.))
        wait_packet(ros)
        ros.latest_state()
        ros.accept_position(arc_command(), "arc")  # stale
        message = arc_command()
        message.header = header(3)
        ros.accept_position(message, "arc")  # future
        assert sim.poll_reference(2.) is None
        message.header = header(2)
        ros.accept_position(message, "arc")
        wait_packet(sim)
        malicious = dict(type="reference", session=sim.session, seq=0, stamp=2.,
                         **position_reference(message, "arc"))
        malicious["yaw"] = 0.
        ros.send(malicious)  # duplicate sequence
        ros.send(dict(malicious, session="previous", seq=2))
        ros.send(dict(malicious, seq=3, position=[1., 2.]))
        ros.sock.sendto(b'["wrong"]', ros.peer)
        ros.sock.sendto(b'{"stamp": NaN}', ros.peer)
        ros.sock.sendto(b'\xff', ros.peer)
        assert sim.poll_reference(2.)["yaw"] == 1.
        with pytest.raises(ValueError):
            sim.send_state(**state(1.))


def test_frames_and_limits():
    message = arc_command()
    message.header.frame_id = "map"
    with pytest.raises(ValueError):
        position_reference(message, "arc")
    message = arc_command()
    message.position.z = float("inf")
    with pytest.raises(ValueError):
        position_reference(message, "arc")
    for index, value in [(1, .005), (3, 5.), (0, math.nan)]:
        msg = target()
        msg.position[index] = value
        with pytest.raises(ValueError):
            joint_reference(msg)
    msg = target()
    msg.name[-1] = msg.name[0]
    with pytest.raises(ValueError):
        joint_reference(msg)


def test_pose_mode_does_not_import_ros():
    p = ports()
    msg = Obj(header=header(), pose=Obj(position=Obj(x=.05, y=.02, z=1.),
        orientation=Obj(w=math.cos(.1), x=0., y=0., z=math.sin(.1))))
    with RosSide("quad", *p) as ros, SimEndpoint("quad", *p) as sim:
        sim.send_state(**state())
        wait_packet(ros)
        ros.latest_state()
        ros.accept_position(msg, "pose")
        wait_packet(sim)
        assert sim.poll_reference(1.)["yaw"] == pytest.approx(.2)
        msg.pose.orientation = Obj(w=0., x=1., y=0., z=0.)
        with pytest.raises(ValueError):
            ros.accept_position(msg, "pose")


def test_sensor_packet_must_match_airframe():
    p = ports()
    with RosSide("tilt", *p) as ros, SimEndpoint("quad", *p) as sim:
        sim.send_state(**state())
        wait_packet(ros)
        assert ros.latest_state() is None
        with pytest.raises(ValueError):
            sim.send_state(**state(), tilt=[0, 0, 0, 0])
