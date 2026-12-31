"""Replayable side-entry state machine for one observation, pickup and delivery.

The measured policies have a separate entry before any historical class lookup.
The remaining selectors reproduce earlier reference and shape-assisted runs.
"""
import numpy as np

from . import cloud_execution, cloud_grasp, side_plan as plan, side_vision, side_yaw
from .flight import HZ

SELECTORS = (*cloud_grasp.POLICIES, "nominal", "wrist", "adaptive")


def perception(selector):
    if selector in cloud_grasp.POLICIES:
        return cloud_execution.PERCEPTION
    return "privileged_reference" if selector == "nominal" else "wrist_depth_instance_mask_public_shape"


def cycle(model, case, report, index, selector, move, observe, *, replay_command=None):
    """Consume a timed motion sink and an exposure source. Never rewind the plant."""
    if selector not in SELECTORS:
        raise ValueError("Unknown side grasp selector")
    if selector in cloud_grasp.POLICIES:
        return cloud_execution.cycle(model, case, report, index, selector, move, observe, replay_command)
    return _historical_cycle(model, case, report, index, selector, move, observe, replay_command)


def _historical_cycle(model, case, report, index, selector, move, observe, replay_command):
    name = plan.targets(case)[index]
    shape = dict(A="fruit", K="can", I="lamp")[case["job"][0]]
    operation = "unseat" if name.endswith("old_lamp") else "lift" if shape == "lamp" else None
    adaptive = selector == "adaptive" and shape == "fruit"
    view = plan.station(case, report, index)
    view_yaw = yaw = 0.
    spent = 0
    if shape == "fruit":
        survey = plan.survey(view, adaptive=adaptive)
        move(survey)
        spent += len(survey)
        view = survey.tcp[-1]
    frame, record = observe(index, name, False)

    def refuse(reason):
        record["refusal"] = reason
        hold = plan.Route(view, yaw=view_yaw)
        hold.wait("pick", "refused", .5)
        move(hold.finish())
        return None, reason

    if selector == "nominal":
        point = plan.nominal_pick(case, report, index)
        record["nominal_center_m"] = point
    else:
        try:
            if adaptive:
                try:
                    decision = side_yaw.evaluate(model, frame)
                except ValueError as request:
                    if not str(request).startswith("side_yaw_needs_view:"):
                        raise
                    alternate = side_yaw.plan_view(model, frame)
                    shift = plan.side_view(view, alternate if replay_command is None
                                           else replay_command("reframe", alternate))
                    record.update(first_refusal=str(request), reframe=alternate)
                    move(shift)
                    spent += len(shift)
                    view, view_yaw = shift.tcp[-1], float(shift.heading[-1])
                    previous = frame
                    frame, record = observe(index, name, True)
                    decision = side_yaw.evaluate(model, frame, previous=previous)
            else:
                decision = side_vision.evaluate(model, frame, shape=shape, lamp_motion=operation)
        except ValueError as exc:
            if not str(exc).startswith(("side_vision_", "side_yaw_", "lamp_")):
                raise
            return refuse(str(exc))
        record["decision"] = decision
        if replay_command is not None:
            decision = replay_command("decision", decision)
        point, yaw = decision["center"], decision["yaw"]
    route = plan.transfer(case, view, point, index, view_yaw=view_yaw, yaw=yaw)
    if spent+np.count_nonzero(route.phases == "pick") > 18*HZ:
        return refuse("pick_time_budget")
    move(route)
    return route.tcp[-1], None
