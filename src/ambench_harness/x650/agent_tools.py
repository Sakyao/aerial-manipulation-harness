"""Executable public tool bindings for the X650. No task, seed or actor inputs.

A backend binds one validated argument to a continuation. Expensive geometry
and safety run in a separate numerical process using only the public packet.
"""
from functools import partial

from ..agent.harness import Declined, Harness, Registry, Skill
from .stages import TOOLS, navigation, operation, perception, recovery, search
from .stages.navigation import SPEED_FACTORS
from .stages.operation import GRASP_METHODS

# One extra view at most, up to three distinct source inspections. Count
# both tool choices and visual questions against the total model budget.
MAX_CALLS = 28
MAX_CHOICES = 18

VISUAL = ("next_view", "localize", "approach", "segment", "grasp_pose")
REGISTRY = Registry(TOOLS, (
    Skill("find_view", ("next_view",)),
    Skill("overhead_transfer", ("next_view", "localize", "approach", "verify_arrival", "grasp_pose")),
    Skill("front_transfer", VISUAL),
    Skill("guided_transfer", VISUAL),
    Skill("inspect_site", ("approach",)),
))


def unpack(request, *, transit=(), contact=()):
    """Strict second check inside a numerical worker, including on offline replay."""
    if "tools" not in request:
        return request, "nominal", "stable"
    fields = request["tools"]
    kind = request["kind"]
    if not isinstance(fields, dict) or not fields or not (
            (kind in transit and set(fields) == {"approach"}) or
            (kind in contact and set(fields) == {"grasp_pose"})):
        raise ValueError("Unexpected tool override")
    route = fields.get("approach", "nominal")
    method = fields.get("grasp_pose", "geometry")
    if route not in (*SPEED_FACTORS, "arc_astar", "arc_spline") or method not in GRASP_METHODS:
        raise ValueError("Unknown numerical tool")
    return ({k: v for k, v in request.items() if k != "tools"},
            route, GRASP_METHODS[method])


class Router:
    """Bind the same skill to live tools or to independently replayed tools."""

    def __init__(self, skill, instruction, ask, *, arc=False):
        self.arc = arc
        self.harness = Harness(REGISTRY, skill, instruction, ask, budget=MAX_CHOICES)
        self._last_rgb = None

    @property
    def trace(self):
        return self.harness.trace

    def choose(self, tool, rgb, channels, execute, evidence=""):
        if rgb is not None:
            self._last_rgb = rgb
        if self._last_rgb is None:
            raise ValueError("Missing observation")
        return self.harness.dispatch(tool, self._last_rgb, channels=channels, evidence=evidence, execute=execute)

    def next_view(self, rgb, execute, *, scanning=False, loss=None):
        return search.next_view(self.choose, rgb, execute, arc=self.arc, scanning=scanning, loss=loss)

    def approach(self, rgb, execute):
        return navigation.approach(self.choose, rgb, execute, arc=self.arc)

    def localize(self, rgb, joint, roles):
        return perception.localize(self.choose, rgb, joint, roles)

    def invoke(self, numerical, request, packet):
        """Only controllable bindings cross the wire. A refusal emits no movement."""
        kind, rgb = request["kind"], packet.get("rgb")

        def run(tool, value, **extra):
            return numerical(dict(request, tools={tool: value}, **extra), packet)

        def approach():
            return self.approach(rgb, partial(run, "approach"))

        def grasp(**extra):
            # The isolated worker re-derives this deterministic region from
            # the public image and click. A model cannot substitute a mask.
            from . import tabletop_policy
            try:
                patch = perception.measure_region(request, packet, extra.get("mode"))
            except tabletop_policy.Abstain as exc:
                return dict(skill="stop", reason=str(exc)), {}
            return operation.grasp(self.choose, self.trace, rgb, patch, partial(run, "grasp_pose", **extra))

        try:
            if self.harness.stopped:
                raise Declined(self.trace[-1].get("reason", "policy_already_stopped")
                               if self.trace else "policy_already_stopped")
            if kind == "feedback":
                return recovery.verify_arrival(self.choose, request, packet, numerical)
            if kind == "acquire":
                return grasp()
            if kind == "contact":
                return perception.segment(self.choose, rgb, grasp)
            if navigation.needs_transit(request, packet):
                return approach()
            return numerical(request, packet)
        except Declined as exc:
            return dict(skill="stop", reason=str(exc)), {}
