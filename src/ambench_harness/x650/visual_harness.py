"""Shared public work-order selection for the X650 visual skills.

The caller owns scene construction and scoring. This module gets a public
instruction, measured robot/camera geometry and an image. No action may
be substituted following a refusal or incompatible selection.
"""
from functools import partial
from hashlib import sha256
import math

import numpy as np

from . import agent_tools, coupling_policy, mission_policy, side_motion, tabletop_policy as camera, view_tools, visual_roles

PROTOCOL = "x650-public-visual-harness"
MAX_CALLS = 6
MAX_VIEWS = 1+max(mission_policy.MAX_VIEWS, coupling_policy.MAX_VIEWS)


def prompt(instruction):
    if type(instruction) is not str or not 0 < len(instruction) <= 500:
        raise ValueError("Expected one public instruction")
    return (
        "Work order: "+instruction+" Choose a capability for the entire order, including prerequisites. "
        "B = disconnect, remove, install or replace a fitted part. Choose B whenever a fitted "
        "connection is involved, even if the final step is carrying the part elsewhere. "
        "A = ordinary pickup, harvesting or collection into an open container. This can include "
        "opening a sliding panel first. X = neither. Output just one letter, B, A or X.")


def inventory_prompt(order, *, after_slide=False):
    """Keep pickup verbs independent of the number of requested objects."""
    if type(order) is not str or not 0 < len(order) <= 500:
        raise ValueError("Expected one public instruction")
    heading = ("Robot wrist image. Work order: "+order+
               " Ignore the red robot fingers. Use integer coordinates 0 to 1000 from the top left. ")
    if after_slide:
        heading += "A slide was already attempted. Only locate objects and their destination. "
    else:
        heading += ('First check for an access action in the work order. If it requires sliding a '
                    'panel, locate its handle even when all contents are hidden. In that case reply '
                    'only ["slide",handle_x,handle_y,direction] where direction is "left" or '
                    '"right" towards open space. If the handle is absent, return []. ')
    return heading+(
        'For pickup, point at the center of each requested object exactly once. Check small objects '
        'and match the requested color. Use ONE point for a singular item. Next point inside the '
        'destination. Finish with "pull" for attached items or "lift" for items resting on a surface. '
        'Reply only [item_x,item_y,dest_x,dest_y,"lift"] or use "pull" as appropriate. '
        'For multiple requested items prepend their extra x,y pairs. If none are visible return [].')


def posture(model, sensor):
    """Test capabilities using the measured direction of the tool, never the map origin."""
    fk = model.fk()
    optical = fk["wrist_camera_optical_link"][:3, :3]
    forward = fk["gripper_tcp_link"][:3, 0]
    world = sensor["camera_to_world"][:3, :3] @ optical.T @ forward
    if -world[2] >= math.cos(math.radians(10.)):
        return "overhead"
    if abs(world[2]) <= math.sin(math.radians(10.)):
        return "forward"
    return "unsupported"


def select(model, instruction, sensor, ask):
    observation = camera.public_frame(sensor)
    facing = posture(model, observation)
    rgb = observation["rgb"]
    question = prompt(instruction)
    raw = ask("selection", question, rgb)
    if type(raw) is not str:
        raise ValueError("Missing model selection")
    answer = raw.strip()
    skill, reason = "stop", None
    if answer not in ("A", "B", "X"):
        reason = "invalid_selection"
    elif answer == "X":
        reason = "declined_selection"
    elif facing == "unsupported" or (answer == "B" and facing != "forward"):
        reason = "incompatible_wrist_posture"
    elif answer == "B":
        skill = "guided_transfer"
    else:
        skill = "overhead_transfer" if facing == "overhead" else "front_transfer"
    return dict(raw=raw, posture=facing, skill=skill, reason=reason,
                rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                prompt_sha256=sha256(question.encode()).hexdigest())


def budget(grounding):
    if grounding == "dynamic":
        return agent_tools.MAX_CALLS
    if grounding not in ("joint", "roles"):
        raise ValueError("Unknown visual grounding method")
    return MAX_CALLS if grounding == "joint" else visual_roles.MAX_CALLS


def count_requests(events):
    return 1+len(events[0].get("selection", {}).get("tools", []))+sum(len(e["resolution"]["calls"]) if "resolution" in e else int("raw" in e)
                 for e in events)


def front(model, instruction, sense, ask, act, decode, fingers, *, open_tool, guide_tool,
          grounding="joint", arc=False):
    """One exposure, separate selection and localization calls, one skill budget."""
    limit = budget(grounding)
    packet = sense("overview", 0)
    if set(packet) != camera.FIELDS | {"tcp"}:
        raise ValueError("Unexpected sensor channel")
    choice = select(model, instruction, {k:packet[k] for k in camera.FIELDS}, ask)
    if choice["skill"] == "stop":
        return [dict(kind="overview", tick=0, slot=0, selection=choice,
                     action=dict(skill="stop", reason=choice["reason"]))], 0, []

    router, prefix, begin = None, [], 0
    if grounding == "dynamic":
        router = agent_tools.Router(choice["skill"], instruction, ask, arc=arc)
        choice["tools"] = router.trace
        arm = side_motion.posture(model)[1]
        decision, path = view_tools.survey(model, router, packet, arm=arm)
        choice["initial_view"] = decision
        if decision["skill"] == "stop":
            return [dict(kind="overview", tick=0, slot=0, selection=choice, action=decision)], 0, []
        if path is not None:
            checked = decode(vars(path), packet["tcp"], contact=False)
            if choice["skill"] == "guided_transfer":
                act(0, checked, None, 0, np.tile(arm,(len(checked),1)))
            else:
                act(0, checked, None, 0)
            begin = len(checked)
            prefix.append(dict(kind="overview", slot=0, tick=0, stop_tick=begin, action=decision,
                               rgb_sha256=choice["rgb_sha256"]))
        open_tool = partial(router.invoke, open_tool)
        guide_tool = partial(router.invoke, guide_tool)
    first = True
    def capture(label, tick):
        nonlocal first
        if first:
            if tick != begin:
                raise ValueError("Skipped the registered initial exposure")
            first = False
            if not begin:
                return packet
        return sense(label, tick)

    def no_segment(*args):
        raise ValueError("Unregistered segmentation call")

    resolutions = {}
    def point(label, text, rgb):
        if grounding == "joint" or label.startswith("contact_"):
            return ask(label, text, rgb)
        if label in resolutions or label == "overhead":
            raise ValueError("Unexpected grounding stage")
        def roles():
            return visual_roles.bind(instruction, label, rgb, ask)
        if router is None:
            result = roles()
        else:
            try:
                result = router.localize(rgb, lambda: None, roles)
            except agent_tools.Declined as exc:
                result = dict(stage=label, calls=[], resolved="[]", reason=str(exc))
            if result is None:
                return ask(label, text, rgb)
        resolutions[label] = result
        return result["resolved"]

    if choice["skill"] == "guided_transfer":
        events, ticks = coupling_policy.execute(model, "surface", instruction, capture, point, no_segment,
                                                guide_tool, act, fingers=fingers, initial_tick=begin)
        # Record the intended source before any later scoring association.
        plan = events[0]["action"].get("agenda", [])
        contacts = [e for e in events if e["kind"].startswith("contact_")]
        starts = [dict(slot=e["slot"], input=plan[e["slot"]]["item"], start=e["tick"],
                       stop=e.get("stop_tick", e["tick"]), issued="stop_tick" in e)
                  for e in contacts]
    elif choice["skill"] == "front_transfer":
        events, ticks, starts = mission_policy.execute(
            "surface", instruction, capture, point, no_segment, open_tool, act,
            decode=decode, fingers=fingers, make_prompt=inventory_prompt, initial_tick=begin)
    else:
        raise ValueError("Sensor adapter does not match measured posture")
    for event in events:
        record = resolutions.pop(event["kind"], None)
        if record is not None:
            if event.pop("raw") != record["resolved"]:
                raise ValueError("Different resolved coordinates")
            event["resolution"] = record
    if first or not events or resolutions:
        raise ValueError("Unexpected selection or action budget")
    events = prefix+events
    events[0]["selection"] = choice
    if count_requests(events) > limit:
        raise ValueError("Unexpected model budget")
    return events, ticks, starts
