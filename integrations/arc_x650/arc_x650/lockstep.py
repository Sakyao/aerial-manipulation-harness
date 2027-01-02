"""ROS 2 nodes for simulation-only, acknowledged ARC reference and actuator exchange.

Run through the X650 evaluation runtime. Each episode launches separate bridge
and control processes. There are no simulator bindings or model imports here.
"""
from itertools import count
import math
import socket
import sys
import time

import rclpy
from rclpy.duration import Duration
from arcmsgs.msg import PositionCommand
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from ambench_harness.x650 import ros_wire as wire
from .endpoint import ARM, FINGERS, TILTS

BUNDLE = (Odometry, JointState, PositionCommand, JointState)
MEASURED = list(ARM + FINGERS + TILTS)
TARGET = list(ARM + FINGERS)


def timestamp(tick):
    sec, nanosec = wire.stamp(tick)
    return Time(sec=sec, nanosec=nanosec)


def xyz(point):
    return [point.x, point.y, point.z]


def messages(tick, data):
    odom, measured, ref, target = (cls() for cls in BUNDLE)
    stamp = timestamp(tick)
    for obj, frame in zip((odom, measured, ref, target), ("world", "base_link", "world", "base_link")):
        obj.header.stamp, obj.header.frame_id = stamp, frame
    odom.child_frame_id = "base_link"
    p = odom.pose.pose
    p.position.x, p.position.y, p.position.z = data[:3]
    q = p.orientation
    q.x, q.y, q.z, q.w = data[3:7]
    t = odom.twist.twist
    t.linear.x, t.linear.y, t.linear.z = data[7:10]
    t.angular.x, t.angular.y, t.angular.z = data[10:13]
    measured.name, measured.position = MEASURED, data[13:22]
    ref.trajectory_id, ref.trajectory_flag = tick+1, ref.TRAJECTORY_STATUS_READY
    ref.position.x, ref.position.y, ref.position.z = data[22:25]
    ref.yaw = data[25]
    target.name, target.position = TARGET, data[26:30]+[data[29]]
    ref.velocity.x, ref.velocity.y, ref.velocity.z = data[30:33]
    return odom, measured, ref, target


def decode(tick, odom, measured, ref, target):
    for obj, frame in zip((odom, measured, ref, target), ("world", "base_link", "world", "base_link")):
        if obj.header.stamp != timestamp(tick) or obj.header.frame_id != frame:
            raise ValueError("Wrong frame or simulation clock")
    if (odom.child_frame_id != "base_link" or measured.name != MEASURED or target.name != TARGET
            or len(measured.position) != 9 or len(target.position) != 5 or target.position[3] != target.position[4]
            or ref.trajectory_id != tick+1 or ref.trajectory_flag != ref.TRAJECTORY_STATUS_READY):
        raise ValueError("Unexpected robot joints or ARC command")
    twist = odom.twist.twist
    pose = odom.pose.pose
    return [*xyz(pose.position), *xyz(pose.orientation), pose.orientation.w,
            *xyz(twist.linear), *xyz(twist.angular), *measured.position, *xyz(ref.position), ref.yaw,
            *target.position[:4], *xyz(ref.velocity)]


class Mailbox:
    """Reject duplicate deliveries and multiple publishers. Never use stale data."""

    def __init__(self, node, types, names):
        self.node, self.pending, self.names = node, {}, names
        self.inputs = [node.create_subscription(cls, name, self.callback(name), 4)
                       for cls, name in zip(types, names, strict=True)]

    def callback(self, name):
        def receive(item):
            if name in self.pending:
                raise ValueError("Duplicate message in one control cycle")
            self.pending[name] = item
        return receive

    def wait(self, ready, seconds):
        end = time.monotonic()+seconds
        while not ready():
            left = end-time.monotonic()
            if left <= 0:
                raise TimeoutError("ROS 2 lockstep deadline exceeded")
            rclpy.spin_once(self.node, timeout_sec=min(left, .02 if seconds == 30 else .5))

    def discover(self, pubs):
        self.wait(lambda: all(p.get_subscription_count() == 1 for p in pubs) and
                  all(self.node.count_publishers(name) == 1 for name in self.names), 30)

    def take(self, names, seconds):
        self.wait(lambda: all(k in self.pending for k in names), seconds)
        return [self.pending.pop(k) for k in names]


def bridge(node, isaac):
    pubs = [node.create_publisher(cls, name, 4) for cls, name in zip(BUNDLE, wire.TOPICS[:-1], strict=True)]
    clock = node.create_publisher(Clock, "clock", 4)
    inbox = Mailbox(node, [Float64MultiArray], [wire.TOPICS[-1]])
    inbox.discover(pubs)
    isaac.sendall(wire.READY)
    for tick in count():
        data = wire.receive(isaac, wire.REQUEST, tick, allow_end=True)
        if data is None:
            fin = PositionCommand()
            fin.trajectory_id, fin.trajectory_flag = tick+1, fin.TRAJECTORY_STATUS_COMPLETED
            fin.header.stamp = timestamp(tick)
            pubs[2].publish(fin)
        else:
            clock.publish(Clock(clock=timestamp(tick)))
            for pub, item in zip(pubs, messages(tick, data), strict=True):
                pub.publish(item)
        reply, = inbox.take([wire.TOPICS[-1]], 15)
        values = list(reply.data)
        if data is None:
            if values != [float(tick)]:
                raise ValueError("Bad stream closure")
            isaac.sendall(wire.READY)
            return
        if len(values) != 36 or values[0] != tick or not all(map(math.isfinite, values)):
            raise ValueError("Invalid or stale actuator result")
        isaac.sendall(wire.RESPONSE.pack(tick, *values[1:]))


def controller(node, solver):
    if wire.read(solver, len(wire.READY)) != wire.READY:
        raise RuntimeError("Native numerical solver not ready")
    pub = node.create_publisher(Float64MultiArray, wire.TOPICS[-1], 4)
    inbox = Mailbox(node, BUNDLE, wire.TOPICS[:-1])
    inbox.discover([pub])
    for tick in count():
        # Time between ticks can include a long paused simulation and a VLM call.
        ref, = inbox.take([wire.TOPICS[2]], 600)
        if ref.trajectory_flag == ref.TRAJECTORY_STATUS_COMPLETED:
            if ref.trajectory_id != tick+1 or ref.header.stamp != timestamp(tick) or inbox.pending:
                raise ValueError("Incomplete stream")
            wire.close_request(solver)
            pub.publish(Float64MultiArray(data=[float(tick)]))
            # Every regular reply is acknowledged by the next reference.
            # At shutdown there is no next tick. Keep the writer alive until
            # the reliable reader has acknowledged the one final receipt.
            if not pub.wait_for_all_acked(Duration(seconds=8)):
                raise TimeoutError("Missing ROS 2 close acknowledgment")
            return
        odom, joints, target = inbox.take([wire.TOPICS[i] for i in (0, 1, 3)], 10)
        values = decode(tick, odom, joints, ref, target)
        solver.sendall(wire.REQUEST.pack(tick, *values))
        result = wire.receive(solver, wire.RESPONSE, tick)
        pub.publish(Float64MultiArray(data=[float(tick), *result]))


def main():
    role, namespace, fd = sys.argv[1:]
    run = {"bridge": bridge, "control": controller}[role]
    rclpy.init(args=[])
    node = rclpy.create_node("x650_"+role, namespace=namespace, enable_rosout=False)
    try:
        with socket.socket(fileno=int(fd)) as channel:
            run(node, channel)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
