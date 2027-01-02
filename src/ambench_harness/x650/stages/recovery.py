"""Verify an approach and expose the optional policy-owned replan."""
import math

from ...agent.harness import Stage, Tool, backend


STAGE = Stage(
    "recovery", "核验与恢复",
    "观测历史、执行反馈、剩余预算和合法动作", "继续、观察、重规划或停止", (
        Tool("recovery", "verify_arrival", (
            backend("inspect", "finish transit and inspect here. This commits to grasp from this position even if too far away", "odometry"),
            backend("replan", "request one new transit to correct the measured position error before inspecting", "odometry", "miss", "budget"))),
    ),
)


def verify_arrival(choose, request, packet, numerical):
    """Use odometry to offer only eligible decisions. No implicit correction."""
    from .. import tabletop_policy as camera
    error = math.dist(packet["base"], request["goal"])
    channels = {"odometry"}
    if error > camera.GOAL_TOLERANCE_M:
        channels.add("miss")
    if (request["response"] == "feedback" and request["issued"] < camera.MAX_COMMANDS
            and request["remaining"] > 0):
        channels.add("budget")
    def verify(key):
        # The worker independently checks the error and the budget.
        response = "feedback" if key == "replan" else "single"
        return numerical(dict(request, response=response), packet)
    return choose("verify_arrival", None, channels, verify,
        f"Use live odometry. Image is OLD. Distance to desired close-up is {error:.4f} m, "
        f"allowed {camera.GOAL_TOLERANCE_M} m. "
        f"{'IN POSITION.' if error <= camera.GOAL_TOLERANCE_M else 'OUT OF POSITION. Correct position before close-up if possible.'} "
        f"Time left {request['remaining']:.2f} s.")
