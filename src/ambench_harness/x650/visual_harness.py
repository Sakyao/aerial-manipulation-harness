"""Shared public work-order selection for the X650 visual skills.

The caller owns scene construction and scoring. This module gets a public
instruction, measured robot/camera geometry and an image. No action may
be substituted following a refusal or incompatible selection.
"""
from hashlib import sha256
import math

import numpy as np

from . import coupling_policy, mission_policy, tabletop_policy as camera

PROTOCOL = "x650-public-visual-harness"
MAX_CALLS = 6
MAX_VIEWS = max(mission_policy.MAX_VIEWS, coupling_policy.MAX_VIEWS)


def prompt(instruction):
    if type(instruction) is not str or not 0 < len(instruction) <= 500:
        raise ValueError("Expected one public instruction")
    return (
        "Select one robot skill family for the entire work order using the wrist image. "
        "A = collect and transport one or more objects to an open container. "
        "It can move a sliding panel first and can detach an item from its support. "
        "B = manipulate a fitted connection, remove or insert a part along its axis. "
        "It can also move parts to and from supporting rails. "
        "X = decline if neither capability applies. "
        "Work order: "+instruction+" Reply with just A, B, or X.")


def inventory_prompt(order, *, after_slide=False):
    """Keep pickup verbs independent of the number of requested objects."""
    heading = ("Wrist image. Work order: "+order+
               " Ignore the red robot fingers. Use integer image coordinates x,y "
               "from 0 to 1000, origin top left. ")
    if after_slide:
        heading += "A slide was already attempted. Only locate objects and their destination. "
    else:
        heading += ('If a panel must slide first, reply only ["slide",handle_x,handle_y,direction] '
                    'where direction is "left" or "right" towards open space. Point on its handle. ')
    return heading+(
        'Otherwise return one flat JSON list. Start with one x,y pair per visible requested object '
        '(one to three distinct objects), then one x,y pair inside the destination, then a verb. '
        'The verb is "pull" to detach from the front or "lift" to lift from below. '
        'If you cannot see any requested objects, return [].')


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


def front(model, instruction, sense, ask, act, decode, fingers, *, open_tool, guide_tool):
    """One exposure, separate selection and localization calls, one skill budget."""
    packet = sense("overview", 0)
    if set(packet) != camera.FIELDS | {"tcp"}:
        raise ValueError("Unexpected sensor channel")
    choice = select(model, instruction, {k:packet[k] for k in camera.FIELDS}, ask)
    if choice["skill"] == "stop":
        return [dict(kind="overview", tick=0, slot=0, selection=choice,
                     action=dict(skill="stop", reason=choice["reason"]))], 0, []

    first = True
    def capture(label, tick):
        nonlocal first
        if first:
            if tick != 0:
                raise ValueError("Skipped the registered initial exposure")
            first = False
            return packet
        return sense(label, tick)

    def no_segment(*args):
        raise ValueError("Unregistered segmentation call")

    if choice["skill"] == "guided_transfer":
        events, ticks = coupling_policy.execute(model, "surface", instruction, capture, ask, no_segment,
                                                guide_tool, act, fingers=fingers)
        # Record the intended source before any later scoring association.
        plan = events[0]["action"].get("agenda", [])
        contacts = [e for e in events if e["kind"].startswith("contact_")]
        starts = [dict(slot=e["slot"], input=plan[e["slot"]]["item"], start=e["tick"],
                       stop=e.get("stop_tick", e["tick"]), issued="stop_tick" in e)
                  for e in contacts]
    elif choice["skill"] == "front_transfer":
        events, ticks, starts = mission_policy.execute(
            "surface", instruction, capture, ask, no_segment, open_tool, act,
            decode=decode, fingers=fingers, make_prompt=inventory_prompt)
    else:
        raise ValueError("Sensor adapter does not match measured posture")
    if first or not events or 1+sum("raw" in e for e in events) > MAX_CALLS:
        raise ValueError("Unexpected selection or action budget")
    events[0]["selection"] = choice
    return events, ticks, starts
