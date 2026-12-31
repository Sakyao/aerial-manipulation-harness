"""ROS 2 simulation test client. Requires the separate X650 bridge and an isolated ROS domain."""
import argparse
import csv
import json
import math
import time

I1_HZ = 120
I1_TICKS = 42 * I1_HZ
I1_COLUMNS = ("t", "ref_x", "ref_y", "ref_z", "ref_vx", "ref_vy", "ref_vz",
              "ref_yaw", "ref_j1", "ref_j2", "ref_j3", "ref_finger")


def i1_plan(path):
    """Validate the current episode's reference-only trajectory before sending any commands."""
    rows = []
    with open(path, newline="", encoding="utf8") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, [])) != I1_COLUMNS:
            raise ValueError("Unexpected I1 reference columns")
        for i, values in enumerate(reader):
            row = list(map(float, values))
            if (len(row) != len(I1_COLUMNS) or not all(map(math.isfinite, row))
                    or abs(row[0] - i/I1_HZ) > 1e-6 or not 0. <= row[-1] <= .031):
                raise ValueError(f"Invalid I1 reference at tick {i}")
            rows.append(row)
    if len(rows) != I1_TICKS:
        raise ValueError(f"Expected {I1_TICKS} I1 references at {I1_HZ} Hz")
    return rows


def lift_plan(path):
    """Read only target columns from an isolated 10 s nominal lift run."""
    keys = ("t", "ref_x", "ref_y", "ref_z", "ref_yaw", "ref_j1", "ref_j2", "ref_j3", "ref_finger")
    with open(path, newline="", encoding="utf8") as stream:
        plan = [[float(row[k]) for k in keys] for row in csv.DictReader(stream)]
    if (len(plan) != 1200 or any(abs(row[0]-i/120) > 1e-6 or not all(map(math.isfinite, row))
                                  for i, row in enumerate(plan))):
        raise ValueError("Expected 10 seconds of continuous 120 Hz lift references")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=70.)
    parser.add_argument("--arc", action="store_true")
    plans = parser.add_mutually_exclusive_group()
    plans.add_argument("--lift-plan", help="Send only the reference columns of a stock-lift flight.csv")
    plans.add_argument("--i1-plan", help="Send the current I1 plan on each odometry tick (requires --arc)")
    args = parser.parse_args()
    if args.i1_plan and not args.arc:
        parser.error("--i1-plan requires --arc")
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from sensor_msgs.msg import JointState
    from nav_msgs.msg import Odometry

    plan = lift_plan(args.lift_plan) if args.lift_plan else None
    if args.arc:
        from arcmsgs.msg import PositionCommand
    rclpy.init()
    node = rclpy.create_node("x650_trajectory_probe", namespace="/x650")
    if args.arc:
        pub = node.create_publisher(PositionCommand, "position_cmd", 1)
    else:
        pub = node.create_publisher(PoseStamped, "goal_pose", 1)
    joints = node.create_publisher(JointState, "joint_targets", 1)
    stats = dict(odometry=0, joints=0, sent=0, monotone=True, last_t=-1., last_position=None)
    target = plan[-1][1:4] if plan else [.18, -.08, 1.3]
    end = 9.95 if plan else 5.9
    if args.i1_plan:
        stats["unique_ticks"] = 0
        end = I1_TICKS / I1_HZ

    def joint_read(msg):
        names = ["arm_j1_joint", "arm_j2_joint", "arm_j3_joint", "gripper_left_joint", "gripper_right_joint"]
        if all(name in msg.name for name in names):
            stats["joints"] += 1
            values = [msg.position[msg.name.index(name)] for name in names]
            stats["arm"] = values[:3]
            stats["fingers"] = values[3:]

    def pose_read(msg):
        nonlocal plan, target
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if msg.header.frame_id != "world" or msg.child_frame_id != "base_link":
            return
        stats["monotone"] &= t >= stats["last_t"]
        stats["last_t"] = t
        stats["odometry"] += 1
        p = msg.pose.pose.position
        stats["last_position"] = [p.x, p.y, p.z]
        velocity = [0., 0., 0.]
        if args.i1_plan:
            # The simulator creates the plan after its camera capture, just before tick 0.
            if plan is None:
                plan = i1_plan(args.i1_plan)
                target = plan[-1][1:4]
            tick = round(t * I1_HZ)
            if (not 0 <= tick <= I1_TICKS or abs(t - tick/I1_HZ) > 1.e-9
                    or (tick == I1_TICKS and t != end)
                    or tick not in (stats["unique_ticks"] - 1, stats["unique_ticks"])):
                raise ValueError(f"Unexpected I1 odometry stamp {t}")
            if tick == I1_TICKS:
                # Terminal state after the final physical step, no further command.
                return
            # A repeated stamp means physics is waiting for this exact command pair.
            stats["unique_ticks"] = tick + 1
            row = plan[tick]
            xyz, velocity, yaw, arm, grip = row[1:4], row[4:7], row[7], row[8:11], row[11]
        elif plan:
            row = plan[min(len(plan) - 1, round(t*120))]
            xyz, yaw, arm, grip = row[1:4], row[4], row[5:8], row[8]
        elif t < 1.:
            return
        else:
            xyz, yaw, arm, grip = target, .1, [-.3763, .3963, -.02], .026
        cmd = JointState()
        cmd.header = msg.header
        cmd.name = ["arm_j1_joint", "arm_j2_joint", "arm_j3_joint",
                    "gripper_left_joint", "gripper_right_joint"]
        cmd.position = [*arm, grip, grip]
        joints.publish(cmd)
        if args.arc:
            ref = PositionCommand()
            ref.trajectory_flag = ref.TRAJECTORY_STATUS_READY
            ref.trajectory_id = 1
            ref.position.x, ref.position.y, ref.position.z = xyz
            ref.velocity.x, ref.velocity.y, ref.velocity.z = velocity
            ref.yaw = yaw
        else:
            ref = PoseStamped()
            ref.pose.position.x, ref.pose.position.y, ref.pose.position.z = xyz
            ref.pose.orientation.w, ref.pose.orientation.z = math.cos(yaw/2), math.sin(yaw/2)
        ref.header = msg.header
        pub.publish(ref)
        stats["sent"] += 1

    node.create_subscription(Odometry, "odom_world", pose_read, 5)
    node.create_subscription(JointState, "joint_states", joint_read, 5)
    try:
        until = time.monotonic() + args.timeout
        while time.monotonic() < until and stats["last_t"] < end:
            rclpy.spin_once(node, timeout_sec=.2)
        stats["error_mm"] = (1000 * math.dist(target, stats["last_position"])
                             if stats["last_position"] is not None else None)
        print(json.dumps(stats), flush=True)
        if not (stats["monotone"] and stats["sent"] and stats["joints"] and stats["last_t"] >= end
                and math.dist(target, stats["last_position"]) < .03):
            raise SystemExit("ROS sim probe failed")
        arm_target = plan[-1][-4:-1] if plan else [-.3763, .3963, -.02]
        if max(abs(v-u) for v, u in zip(stats["arm"], arm_target)) >= .015:
            raise SystemExit("Arm did not reach its reference")
        # In the lift the block physically prevents full closure. Score in the simulator.
        grip_target = plan[-1][-1] if plan else .026
        if not args.lift_plan and max(abs(v-grip_target) for v in stats["fingers"]) >= .002:
            raise SystemExit("Fingers did not reach their references")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
