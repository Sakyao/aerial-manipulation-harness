"""Fixed-size lockstep wire between disjoint Python ABIs. Only stdlib imports.

The ROS graph carries typed messages. Socket pairs only cross the Isaac/rclpy
and acados/rclpy interpreter boundaries. No externally reachable command port.
"""
import math
from struct import Struct

HZ = 120
# xyz, xyzw, linear velocity (body), angular velocity (body), 3 arm,
# 2 fingers, 4 tilt, target xyz, yaw, 3 arm goals, aperture/2, velocity (world).
REQUEST = Struct("!Q33d")
# solver status, solve ns, thrust[4], tilt[4], arm[3], finger, bias[3],
# raw/corrected/allocated wrenches[6] each.
RESPONSE = Struct("!Q35d")
READY = b"X650"
END = 2**64-1
TOPICS = ("odom", "joint_states", "position_cmd", "joint_targets", "actuation")


def stamp(tick):
    return divmod(tick*1_000_000_000//HZ, 1_000_000_000)


def read(sock, n):
    buf = bytearray()
    while len(buf) < n:
        data = sock.recv(n-len(buf))
        if not data:
            raise ConnectionError("Controller connection closed before receipt")
        buf.extend(data)
    return bytes(buf)


def receive(sock, fmt, tick, *, allow_end=False):
    seq, *values = fmt.unpack(read(sock, fmt.size))
    if allow_end and seq == END and not any(values):
        return None
    if seq != tick or not all(map(math.isfinite, values)):
        raise ValueError("Out-of-order or non-finite control message")
    return values


def close_request(sock):
    sock.sendall(REQUEST.pack(END, *([0.]*33)))
