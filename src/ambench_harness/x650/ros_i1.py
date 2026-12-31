"""Lockstep ROS 2 transport check for the simulator's current visual plan."""
import time

import numpy as np
from scipy.spatial.transform import Rotation


HEADER = "t,ref_x,ref_y,ref_z,ref_vx,ref_vy,ref_vz,ref_yaw,ref_j1,ref_j2,ref_j3,ref_finger"


def plan(out, t, targets, velocities, yaw, arm, grip):
    """Only references cross the file boundary. Write them before publishing t=0."""
    rows = np.column_stack((t, targets, velocities, yaw, np.broadcast_to(arm, targets.shape), grip))
    np.savetxt(out / "ros_plan.csv", rows, delimiter=",", header=HEADER, comments="")
    return rows


def publish(endpoint, stamp, state):
    p, r, v, w, q, fingers, tilt = state
    endpoint.send_state(stamp=stamp, position=p, orientation=np.roll(Rotation.from_matrix(r).as_quat(), 1),
                        linear_velocity=v, angular_velocity=w, arm=q, gripper=fingers, tilt=tilt)


def exchange(endpoint, state, expected, *, timeout=5.):
    """Keep the physics clock fixed until both commands arrive for this tick.

    The bridge pairs joint and position messages with require_synced_joints.
    A fresh but older command is still invalid here, even within the ROS TTL.
    """
    stamp = float(expected[0])
    deadline = time.monotonic() + timeout
    next_send = 0.
    while time.monotonic() < deadline:
        if time.monotonic() >= next_send:
            publish(endpoint, stamp, state)
            next_send = time.monotonic() + .05
        ref = endpoint.poll_reference(stamp)
        if abs(endpoint.ref_stamp - stamp) <= 1.e-8:
            if ref is None or "arm" not in ref or "gripper" not in ref:
                raise RuntimeError(f"Stopped or incomplete ROS reference at {stamp}")
            row = np.r_[stamp, ref["position"], ref["velocity"], ref["yaw"], ref["arm"], ref["gripper"]]
            if not np.allclose(row, expected, atol=1.e-9, rtol=0.):
                raise RuntimeError(f"Received ROS reference differs from visual plan at {stamp}")
            return np.r_[row, endpoint.reference_seq, endpoint.ref_stamp]
        time.sleep(.0005)
    raise TimeoutError(f"Missing synchronous ROS reference at {stamp}")
