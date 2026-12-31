"""Publish ARC state topics and transport trajectory references to X650 simulation."""
import math

from .endpoint import (ARM, FINGERS, REFERENCE_PORT, STATE_PORT, TTL, Channel, quaternion,
                       reference_fields, scalar, validate_joints, vector)


def xyz(v):
    return [v.x, v.y, v.z]


def seconds(message):
    t = message.header.stamp
    if t.sec < 0 or not 0 <= t.nanosec < 10**9:
        raise ValueError("invalid ROS time")
    return t.sec + 1e-9 * t.nanosec


def _same_tick(a, b):
    # Match the integer nanoseconds actually published on the odometry topic.
    return abs(round(a * 1e9) - round(b * 1e9)) <= 10


def position_reference(message, mode):
    if message.header.frame_id != "world":
        raise ValueError("reference must be in world")
    if mode == "pose":
        q = message.pose.orientation
        w, x, y, z = quaternion([q.w, q.x, q.y, q.z])
        if math.hypot(x, y) > 1e-5:
            raise ValueError("goal_pose supports yaw only")
        return dict(position=vector(xyz(message.pose.position)), velocity=[0.] * 3,
                    acceleration=[0.] * 3, yaw=math.remainder(2 * math.atan2(z, w), 2 * math.pi),
                    yaw_dot=0.)
    if mode != "arc":
        raise ValueError("expected input_mode arc or pose")
    if message.trajectory_flag not in (message.TRAJECTORY_STATUS_READY, message.TRAJECTORY_STATUS_COMPLETED):
        return None
    return reference_fields(dict(position=xyz(message.position), velocity=xyz(message.velocity),
                                 acceleration=xyz(message.acceleration), yaw=message.yaw, yaw_dot=message.yaw_dot))


def joint_reference(msg):
    names = ARM + FINGERS
    if len(msg.name) != len(names) or set(msg.name) != set(names):
        raise ValueError("expected three X650 arm joints and both fingers")
    targets = dict(zip(msg.name, vector(msg.position, len(names))))
    if abs(targets[FINGERS[0]] - targets[FINGERS[1]]) > 1e-8:
        raise ValueError("finger targets must match")
    return validate_joints([targets[name] for name in ARM], targets[FINGERS[0]], target=True)


class RosSide(Channel):
    """Transport part testable without rclpy. Keep session and sequence at episode boundaries."""

    def __init__(self, variant, state_port=STATE_PORT, reference_port=REFERENCE_PORT, *,
                 require_synced_joints=False):
        super().__init__(variant, state_port, reference_port)
        self.require_synced_joints = require_synced_joints
        self._retired_sessions = set()
        self.session = None
        self.stamp = self.reference_stamp = self.arm_stamp = -1.
        self.seq = self.ref_seq = -1
        self.joints = None
        self._pending_position = None

    def latest_state(self):
        latest = None
        for item in self.receive("state"):
            if item["session"] in self._retired_sessions:
                continue
            stamp = scalar(item["stamp"])
            if item["session"] == self.session and (item["seq"] <= self.seq or stamp < self.stamp):
                continue
            try:
                item["orientation"] = quaternion(item["orientation"])
                for key in ("position", "linear_velocity", "angular_velocity"):
                    item[key] = vector(item[key])
                item["joint_position"] = vector(item["joint_position"], len(self.names))
                if item["joint_velocity"] != []:
                    item["joint_velocity"] = vector(item["joint_velocity"], len(self.names))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if item["session"] != self.session:
                if self.require_synced_joints and self.session is not None:
                    self._retired_sessions.add(self.session)
                self.session = item["session"]
                self.ref_seq = -1
                self.reference_stamp = self.arm_stamp = -1.
                self.joints = None
                self._pending_position = None
            elif self.require_synced_joints and stamp != self.stamp:
                # A repeat of this exact physics tick can still complete the pair.
                self._clear_pair()
            self.seq, self.stamp, latest = item["seq"], stamp, item
        return latest

    def fresh(self, stamp):
        if self.require_synced_joints:
            return self.session is not None and _same_tick(self.stamp, stamp)
        return self.session is not None and -1e-8 <= self.stamp - stamp <= TTL

    def _clear_pair(self):
        self.joints = self._pending_position = None
        self.arm_stamp = -1.

    def _send_pair(self):
        if self.joints is None or self._pending_position is None:
            return
        stamp, fields = self._pending_position
        if not _same_tick(stamp, self.arm_stamp):
            return
        fields.update(arm=self.joints[0], gripper=self.joints[1])
        self._clear_pair()
        self._send_reference(self.stamp, fields)

    def accept_joints(self, message):
        stamp = seconds(message)
        if self.fresh(stamp) and (self.require_synced_joints or stamp >= self.arm_stamp):
            self.joints = joint_reference(message)
            self.arm_stamp = stamp
            if self.require_synced_joints:
                self._send_pair()

    def accept_position(self, message, mode):
        stamp = seconds(message)
        if not self.fresh(stamp) or (not self.require_synced_joints and stamp < self.reference_stamp):
            return
        fields = position_reference(message, mode)
        if self.require_synced_joints:
            if fields is None:
                self._clear_pair()
                self._send_reference(self.stamp, {"stop": True})
            else:
                self._pending_position = stamp, fields
                self._send_pair()
            return
        if fields is None:
            fields = {"stop": True}
            self.joints = None
        elif self.joints is not None and self.fresh(self.arm_stamp):
            fields.update(arm=self.joints[0], gripper=self.joints[1])
        self._send_reference(stamp, fields)

    def _send_reference(self, stamp, fields):
        self.ref_seq += 1
        self.reference_stamp = stamp
        self.send(dict(type="reference", session=self.session, stamp=stamp, seq=self.ref_seq, **fields))


def main(args=None):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.clock import Clock as RclClock, ClockType
    from sensor_msgs.msg import JointState

    rclpy.init(args=args)
    node = rclpy.create_node("arc_x650_bridge")
    try:
        variant = node.declare_parameter("variant", "tilt").value
        mode = node.declare_parameter("input_mode", "arc").value
        if mode == "arc":
            from arcmsgs.msg import PositionCommand as Reference
            topic = "position_cmd"
        elif mode == "pose":
            from geometry_msgs.msg import PoseStamped as Reference
            topic = "goal_pose"
        else:
            raise ValueError("input_mode must be arc or pose")
        clock = None
        if node.declare_parameter("publish_clock", False).value:
            from rosgraph_msgs.msg import Clock
            clock = node.create_publisher(Clock, "/clock", 5)
        odom = node.create_publisher(Odometry, "odom_world", 5)
        joints = node.create_publisher(JointState, "joint_states", 5)
        state_port = node.declare_parameter("state_port", STATE_PORT).value
        ref_port = node.declare_parameter("reference_port", REFERENCE_PORT).value
        synced = node.declare_parameter("require_synced_joints", False).value

        with RosSide(variant, state_port, ref_port, require_synced_joints=synced) as io:
            def poll():
                state = io.latest_state()
                if state is None:
                    return
                msg = Odometry()
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(round(state["stamp"] * 1e9), 10**9)
                msg.header.frame_id, msg.child_frame_id = "world", "base_link"
                if clock:
                    clock.publish(Clock(clock=msg.header.stamp))
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                p.x, p.y, p.z = state["position"]
                q.w, q.x, q.y, q.z = state["orientation"]
                # ARC's Isaac bridge uses world linear velocity and FLU angular velocity.
                v, w = msg.twist.twist.linear, msg.twist.twist.angular
                v.x, v.y, v.z = state["linear_velocity"]
                w.x, w.y, w.z = state["angular_velocity"]
                odom.publish(msg)
                js = JointState()
                js.header.stamp = msg.header.stamp
                js.name = list(io.names)
                js.position = state["joint_position"]
                js.velocity = state["joint_velocity"]
                joints.publish(js)

            def on_reference(message):
                try:
                    if isinstance(message, JointState):
                        io.accept_joints(message)
                    else:
                        io.accept_position(message, mode)
                except (TypeError, ValueError, OverflowError) as error:
                    node.get_logger().warning(f"Dropped invalid reference: {error}", throttle_duration_sec=2.)

            node.create_subscription(Reference, topic, on_reference, 1)
            node.create_subscription(JointState, "joint_targets", on_reference, 1)
            # Receiving the first /clock tick must not depend on a running ROS time source.
            node.create_timer(0.002, poll, clock=RclClock(clock_type=ClockType.STEADY_TIME))
            node.get_logger().info(f"X650 {variant} simulation, {topic}, UDP {state_port}/{ref_port}")
            try:
                rclpy.spin(node)
            except (rclpy.executors.ExternalShutdownException, RuntimeError):
                # Humble can invalidate a pending wait set as it receives SIGTERM.
                if rclpy.ok():
                    raise
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
