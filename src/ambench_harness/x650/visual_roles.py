"""Separate public action selection and visual pointing.

Each request uses one unchanged RGB exposure and a public instruction. The
model decides which operations are required. The binder translates the
answers into the existing skill input grammar. No action is attempted here.
"""
import json

from . import point_object, tabletop_policy as camera

COLLECT = ("Classify the pickup operation in the written order. L = lift a free item resting on a "
           "support. P = harvest, detach or pick from a plant or other attachment. "
           "S = first slide a panel open for access. X = none. Reply only L, P, S or X.")
SERVICE = ("Classify the written work order. D = remove a fitted part and put it down. "
           "I = install a part in a vacant site. R = replace a part by removing it and installing "
           "another. X = none. Reply only D, I, R or X.")
ROLES = {
    "item": "the object to pick up or remove first. If several are requested, include each one",
    "targets": "the centers of ALL requested items to pick. Match their color and number. Return one [x,y] per item",
    "handle": "the grip of the panel to slide, before accessing the contents",
    "spare": "the small free part sitting on its support. Mark its body, not the center of the entire support",
    "attached": "the small part mounted in the connector, at the center of its visible body",
}
STAGES = ("overhead", "inventory", "after_slide", "overview_wrist")
MAX_CALLS = 10  # selection, intent + handle + direction, new intent + two roles, three contacts


def coordinates(text, *, multiple=False):
    """Accept complete integer pairs only, with no clipping or truncation."""
    state, pair = point_object.parse(text, 1001, 1001)
    if state == "point":
        return pair
    values = camera.coordinate_list(text, "invalid_role_point")
    camera.require(values, "empty_role")
    camera.require(len(values) in ((2, 4, 6) if multiple else (2,))
                   and all(type(c) is int and 0 <= c <= 1000 for c in values), "invalid_role_point")
    pairs = list(zip(values[::2], values[1::2]))
    camera.require(len(set(pairs)) == len(pairs), "duplicate_role_point")
    return values


def bind(order, stage, rgb, ask):
    """Resolve a public plan once. A refusal is terminal for this exposure."""
    if type(order) is not str or not 0 < len(order.strip()) <= 500 or stage not in STAGES:
        raise ValueError("Expected a public order and a registered observation")
    calls = []

    def query(role, prompt):
        key = stage+"_"+role
        if key in calls:
            raise ValueError("Duplicate role request")
        calls.append(key)
        return ask(key, prompt, rgb)

    def point(role, *, multiple=False):
        if role == "landing":
            text = ("The red robot fingers are not targets. "+order+
                    " Point to the center of the destination for the first transfer. "
                    "Use [x,y] from 0 to 1000. Return only one point.")
        else:
            text = (order+" Point to "+ROLES[role]+". Use [x,y] normalized to 0-1000, top left origin. "
                    "Return only coordinates or [] if invisible.")
        return coordinates(query(role, text), multiple=multiple)

    def program():
        if stage == "overhead":
            return point("item")+point("landing")
        prefix = "Order: "+order+" "
        if stage == "after_slide":
            prefix += "The access action has already been performed. Classify only the remaining transfer. "
        op = query("intent", prefix+(SERVICE if stage == "overview_wrist" else COLLECT)).strip()
        if stage == "overview_wrist":
            camera.require(op in ("D", "I", "R"), "incompatible_connection_action")
            if op == "I":
                return point("spare")+point("landing")+["lift", "insert"]
            source = point("attached")
            steps = source+point("landing")+["pull", "lower"]
            if op == "R":
                # Reuse the explicitly chosen site, not a simulator pose.
                steps += point("spare")+source+["lift", "insert"]
            return steps
        if op == "S" and stage == "inventory":
            handle = point("handle")
            text = (prefix+"Which way should the panel slide to uncover the space behind it? "
                    "Reply only left, right or unknown.")
            direction = query("direction", text).strip().lower()
            camera.require(direction in ("left", "right"), "invalid_access_direction")
            return ["slide", *handle, direction]
        camera.require(op in ("L", "P"), "incompatible_collection_action")
        points = point("targets" if op == "P" else "item", multiple=True)
        return points+point("landing")+["pull" if op == "P" else "lift"]

    try:
        result, reason = program(), None
    except camera.Abstain as exc:
        result, reason = [], str(exc)
    return dict(stage=stage, calls=calls, resolved=json.dumps(result, separators=(",", ":")), reason=reason)
