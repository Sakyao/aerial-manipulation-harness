"""A reference decision policy for commanded point-to-point translation."""
import numpy as np

POLICIES = ("continue", "feedback")
# A dimensionless fraction of measured progress per decision interval.
STALL_RATIO = .15


def decide(packet, policy):
    """Ask for a second observation when progress towards the public command stalls."""
    if policy not in POLICIES:
        raise ValueError("Unknown reference policy")
    onward = dict(diagnosis="normal", skill="continue")
    history = packet["previous"]
    if policy == "continue" or len(history) < 2:
        return onward
    now = np.array(packet["history"][-1]["tcp_xyz_xyzw"][:3], dtype=float)
    delta = np.array(packet["command_delta_m"], dtype=float)
    positions = np.array([r["tcp_m"] for r in history] + [now], dtype=float)
    if (delta.shape != (3,) or positions.shape != (len(history)+1, 3)
            or not np.isfinite(delta).all() or not np.isfinite(positions).all()):
        raise ValueError("Invalid translation measurements")
    distance = np.linalg.norm((positions-now)-delta, axis=1)
    progress = -np.diff(distance)
    # Ignore pauses and the current decision interval when estimating nominal
    # motion. Without a previous successful advance this policy is uncalibrated.
    strides = [p for p, action in zip(progress[:-1], history[:-1])
               if action["skill"] == "continue" and p > 0.]
    if not strides:
        return onward
    stride = float(np.percentile(strides, 75))
    if distance[-1] <= stride or progress[-1] > STALL_RATIO*stride:
        return onward
    previous = history[-1]
    if previous["skill"] == "continue":
        return dict(diagnosis="uncertain", skill="observe")
    if (previous["skill"] == "observe" and previous["diagnosis"] == "uncertain"
            and history[-2]["skill"] == "continue" and progress[-2] <= STALL_RATIO*stride):
        return dict(diagnosis="deviation", skill="replan")
    return onward
