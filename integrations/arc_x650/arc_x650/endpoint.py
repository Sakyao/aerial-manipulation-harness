"""Socket half of the X650 bridge. No ROS dependency in the simulator."""
from contextlib import AbstractContextManager
import json
import math
import secrets
import socket

HOST = "127.0.0.1"
STATE_PORT = 46500
REFERENCE_PORT = 46501
TTL = 0.25  # Simulation seconds
ARM = ("arm_j1_joint", "arm_j2_joint", "arm_j3_joint")
FINGERS = ("gripper_left_joint", "gripper_right_joint")
TILTS = tuple(f"tilt_{i}_joint" for i in range(4))
ARM_LIMITS = ((-2.2689, 0.6109), (-2.0944, 2.3562), (-2.0944, 2.0944))


def scalar(x):
    if isinstance(x, (str, bool)) or not math.isfinite(x):
        raise ValueError("expected a finite number")
    return float(x)


def vector(x, n=3):
    if isinstance(x, (dict, str)) or len(x) != n:
        raise ValueError(f"expected vector of length {n}")
    return [scalar(v) for v in x]


def quaternion(x):
    q = vector(x, 4)
    length = math.hypot(*q)
    if abs(length - 1) > 1e-3:
        raise ValueError("expected a unit wxyz quaternion")
    return [v / length for v in q]


def validate_joints(arm, grip, *, target):
    arm = vector(arm)
    grip = scalar(grip)
    if target:
        if not all(lo <= q <= hi for q, (lo, hi) in zip(arm, ARM_LIMITS)):
            raise ValueError("arm reference outside X650 joint limits")
        if not 0 <= grip <= 0.031:
            raise ValueError("expected single finger travel in [0, 0.031] m")
    return arm, grip


def joint_names(variant):
    if variant not in ("tilt", "quad"):
        raise ValueError("expected tilt or quad")
    return ARM + FINGERS + (TILTS if variant == "tilt" else ())


def reference_fields(ref):
    fields = {key: vector(ref[key]) for key in ("position", "velocity", "acceleration")}
    fields.update(yaw=scalar(ref["yaw"]), yaw_dot=scalar(ref["yaw_dot"]))
    if "arm" in ref or "gripper" in ref:
        fields["arm"], fields["gripper"] = validate_joints(ref["arm"], ref["gripper"], target=True)
    return fields


class Channel(AbstractContextManager):
    """Separate loopback ports for each simulation, with no global ROS state."""

    def __init__(self, variant, state_port=STATE_PORT, reference_port=REFERENCE_PORT, *, sim=False):
        self.names = joint_names(variant)
        self.variant = variant
        if state_port == reference_port or not all(0 < p <= 65535 for p in (state_port, reference_port)):
            raise ValueError("expected two distinct UDP ports")
        self.peer = (HOST, state_port if sim else reference_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((HOST, reference_port if sim else state_port))
            self.sock.setblocking(False)
        except Exception:
            self.sock.close()
            raise

    def send(self, message):
        data = json.dumps(dict(message, variant=self.variant), allow_nan=False).encode()
        self.sock.sendto(data, self.peer)

    def receive(self, kind):
        for _ in range(128):
            try:
                data, source = self.sock.recvfrom(8192)
            except BlockingIOError:
                break
            if source != self.peer:
                continue
            try:
                item = json.loads(data)
                if not isinstance(item, dict) or item.get("variant") != self.variant or item.get("type") != kind:
                    continue
                if type(item["seq"]) != int or item["seq"] < 0 or not isinstance(item["session"], str):
                    continue
                if not 0 <= scalar(item["stamp"]) < 2**31:
                    continue
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                continue
            yield item

    def close(self):
        self.sock.close()

    def __exit__(self, *exc):
        self.close()


class SimEndpoint(Channel):
    """Create a new endpoint for each episode. Stamps are monotone simulation seconds."""

    def __init__(self, variant, state_port=STATE_PORT, reference_port=REFERENCE_PORT):
        super().__init__(variant, state_port, reference_port, sim=True)
        self.session = secrets.token_hex(12)
        self.seq = self.reference_seq = -1
        self.last_stamp = self.ref_stamp = -1.
        self.last_ref = None

    def send_state(self, *, stamp, position, orientation, linear_velocity, angular_velocity,
                   arm, gripper, tilt=None, joint_velocity=None):
        stamp = scalar(stamp)
        if not 0 <= stamp < 2**31 or stamp < self.last_stamp:
            raise ValueError("invalid simulation time; create a new endpoint for each reset")
        fingers = vector(gripper, 2) if hasattr(gripper, "__len__") else [scalar(gripper)] * 2
        grip = sum(fingers) / 2
        joints = vector(arm) + fingers
        if self.variant == "tilt":
            joints += vector(tilt, 4)
        elif tilt is not None:
            raise ValueError("quad has no tilt joints")
        self.send(dict(type="state", session=self.session, seq=self.seq + 1, stamp=stamp,
                       position=vector(position), orientation=quaternion(orientation),
                       linear_velocity=vector(linear_velocity), angular_velocity=vector(angular_velocity),
                       joint_position=joints, gripper=grip,
                       joint_velocity=[] if joint_velocity is None else vector(joint_velocity, len(joints))))
        self.seq += 1
        self.last_stamp = stamp

    def poll_reference(self, stamp):
        """Return the most recent valid reference until TTL, or None for local hold."""
        stamp = scalar(stamp)
        if stamp < self.last_stamp or stamp < 0:
            raise ValueError("simulation clock moved backwards")
        for packet in self.receive("reference"):
            if (packet["session"] != self.session or packet["seq"] <= self.reference_seq
                    or packet["stamp"] < self.ref_stamp or not -1e-8 <= stamp - packet["stamp"] <= TTL):
                continue
            try:
                ref = reference_fields(packet) if not packet.get("stop") else None
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            self.reference_seq, self.ref_stamp, self.last_ref = packet["seq"], packet["stamp"], ref
        if stamp - self.ref_stamp > TTL:
            self.last_ref = None
        return self.last_ref
