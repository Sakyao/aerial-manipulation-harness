"""Horizontal X650 expert routes. Segments are references, never writes to a body.

The expert takes an explicit pick location. A visual selector may supply that
point instead. After the pick all destinations are public fixtures.
"""
from dataclasses import dataclass
import random

import numpy as np

from ..unified import missions
from .flight import HZ
from .side_reach import _dock, solve

JOBS = ("K2", "K3", "A2", "A3", "I2", "I3")
OPEN = .031
CLOSE = 0.
VERSION = "horizontal-v3"
# Grasp above the can centre to seat its base while the wrist clears the rim.
# A 9.3 mm half-pad still fits below the 32 mm half-height with 2.7 mm spare.
CAN_RAISE = .020


def posture(model):
    """One level, horizontal arm for side entry, including the lamps."""
    offset = _dock(model) + [.015, 0., 0.]
    return offset, solve(model, offset)


def targets(case):
    if case["job"].startswith("I"):
        return (["/World/old_lamp"] if case["job"] == "I3" else []) + ["/World/new_lamp"]
    return case.get("targets", [case["target"]])


def _handle(initial):
    x, y, z = missions.DOOR_ORIGIN
    # Open finger exterior, handle half width and offset from door centre.
    return np.array([x-.065, y+initial-.175-.013-.0377, z])


def lamp_station_offset(seed, name):
    """Observation perturbation only. The lamps and socket remain fixed."""
    rng = random.Random(f"lamp-station-v1:{name}:{seed}")
    return np.array([rng.uniform(-r, r) for r in (.020, .015, .015)])


def station(case, report, index):
    """Commanded wrist station. Fruit bays and cabinet geometry are public."""
    job = case["job"]
    if job.startswith("A"):
        return np.asarray(missions.observation_station(case["inspection_lanes"][index]))
    if job.startswith("I"):
        name = targets(case)[index]
        goal = np.asarray(case["seat" if name.endswith("old_lamp") else "supply"]) - [.36, 0., 0.]
        return goal + (lamp_station_offset(case["seed"], name) if case.get("station_jitter") else 0.)
    if job == "K3":
        return np.array([missions.CAN_X-.44, missions.BAY_Y, missions.SHELF_TOP+.04])
    return np.asarray(report["objects"][case["target"]]) + case["tool_offset_m"]


def start(case, report):
    if case["job"] == "K3":
        return _handle(case["initial_open_m"]) - [.27, .062, 0.]
    return station(case, report, 0)


def nominal_pick(case, report, index):
    """Explicit privileged geometric reference for feasibility experiments."""
    name = targets(case)[index]
    if case["job"].startswith("I"):
        return np.asarray(case["seat" if name.endswith("old_lamp") else "supply"])
    center = np.array(report["objects"][name])
    if case["job"].startswith("K"):
        center[2] += CAN_RAISE - .002  # remove the spawn gap
    return center


@dataclass(frozen=True)
class Schedule:
    tcp: np.ndarray
    grip: np.ndarray
    phases: np.ndarray
    segments: np.ndarray
    heading: np.ndarray

    def __len__(self):
        return len(self.tcp)

    @property
    def velocity(self):
        return np.gradient(self.tcp, axis=0) * HZ

    def base(self, offset):
        # Turning around the pads requires translating the vehicle.
        if not np.any(self.heading):
            return self.tcp-offset, self.velocity
        x, y, z = offset
        c, s = np.cos(self.heading), np.sin(self.heading)
        pos = self.tcp - np.column_stack((c*x-s*y, s*x+c*y, np.full(len(c), z)))
        return pos, np.gradient(pos, axis=0)*HZ


class Route:
    """120 Hz translation with half-cosine velocity ramps, zero end speeds."""
    def __init__(self, point, grip=OPEN, yaw=0.):
        self.point = np.array(point, float)
        self.grip = grip
        self.yaw = float(yaw)
        self.parts = []

    def move(self, phase, label, dest, speed=.10, *, hold=.25, ramp=1.):
        dest = np.array(dest, float)
        delta = dest - self.point
        distance = np.linalg.norm(delta)
        if dest.shape != (3,) or not np.isfinite(distance) or min(speed, ramp) <= 0:
            raise ValueError("Invalid motion")
        if distance > 1e-9:
            r = min(ramp, max(.45, distance/speed))
            n = int(np.ceil(HZ * max(2*r, distance/speed+r)))
            duration = n/HZ
            t = np.arange(n)/HZ
            def tail(u):
                return .5 * (u - r/np.pi*np.sin(np.pi*u/r))
            path = np.where(t < r, tail(t), np.where(t > duration-r,
                duration-r-tail(duration-t), t-r/2)) / (duration-r)
            self._part(phase, label, self.point + path[:, None]*delta, np.full(n, self.grip))
            self.point = dest
        self.wait(phase, label, hold)

    def wait(self, phase, label, seconds, grip=None):
        n = round(seconds*HZ)
        if not n:
            return
        value = self.grip if grip is None else grip
        u = np.clip(np.arange(n)/(.50*HZ), 0., 1.)
        fingers = self.grip + (value-self.grip)*u**3*(10+u*(-15.+6.*u))
        self._part(phase, label, np.tile(self.point, (n, 1)), fingers)
        self.grip = value

    def _part(self, phase, label, points, fingers):
        self.parts.append((points, fingers, np.repeat(phase, len(points)), np.repeat(label, len(points)),
                           np.full(len(points), self.yaw)))

    def turn(self, phase, label, yaw, *, hold=.5):
        delta = yaw-self.yaw
        if abs(delta) < 1.e-9:
            return
        n = int(np.ceil(HZ*max(.6, abs(delta)*1.875/.55)))
        self.wait(phase, label, n/HZ)
        x = np.arange(n)/n
        self.parts[-1][-1][:] += delta*x**3*(10+x*(-15+6*x))
        self.yaw = yaw
        self.wait(phase, label, hold)

    def finish(self):
        path = Schedule(*(np.concatenate(items) for items in zip(*self.parts)))
        if (not np.isfinite(path.heading).all() or np.max(abs(path.heading)) > np.deg2rad(40)+1.e-8
                or np.max(abs(np.diff(path.heading)))*HZ > .60+1.e-8):
            raise ValueError("Invalid side motion heading")
        return path


def access(case, report, index, previous):
    route = Route(previous)
    job = case["job"]
    goal = station(case, report, index)
    if job == "K3":
        contact = _handle(case["initial_open_m"])
        route.move("access", "reach_handle", contact-[0., .062, 0.])
        route.move("access", "push", _handle(.48), speed=.065, hold=.45)
        route.move("access", "clear_door", _handle(.48)-[.30, 0., 0.])
        route.move("access", "front_view", goal, hold=1.)
        limit = case["access_budget_s"]
    elif index:
        if job == "A3":
            route.move("return", "clear_bin", [.78, .78, 1.26], .15)
            route.move("return", "next_lane", [.78, goal[1], 1.26], .15)
        elif job != "I3":
            raise ValueError("Unexpected next target")
        route.move("return", "next_view", goal, .15, hold=1.)
        limit = case.get("return_budget_s", 25.)
    else:
        return None
    plan = route.finish()
    if len(plan) > limit * HZ:
        raise ValueError("Route exceeds access budget")
    return plan


def survey(view, *, adaptive=False):
    """Raise the front-facing wrist to account for its fixed 25 degree down angle."""
    route = Route(view)
    route.move("pick", "survey", view+[0., 0., .09], .10, hold=.45 if adaptive else .55,
               ramp=.50 if adaptive else 1.)
    return route.finish()


def observation_prefix(case, view):
    """Reference motion to reach the first exposure, outside the grasp policy."""
    return survey(view, adaptive=True) if case.get("inspection_lanes") else None


def withdrawal_direction(case, index):
    """Translate the public work order into a unit pull/lift direction.

    A socket's public axis points *into* the fixture. Disassembly pulls
    against it and picking a spare lifts it. Other orders give the outward
    direction directly. No grasp point or object pose is supplied.
    """
    axis = np.asarray(case["axis"], dtype=float)
    if "socket" in case:
        return -axis if targets(case)[index].endswith("/old_lamp") else np.array([0., 0., 1.])
    return axis


def side_view(view, reframe):
    """One continuous, pre-closure lateral observation at a measured yaw."""
    route = Route(view)
    route.move("pick", "reframe", reframe["tcp"], .13, ramp=.70)
    if len(route.parts) < 2:
        raise ValueError("side_yaw_insufficient_displacement")
    n = len(route.parts[0][-1])
    yaw = reframe["yaw"]
    if n/HZ < 1.875*abs(yaw)/.60:
        raise ValueError("side_yaw_motion_too_fast")
    x = np.arange(n)/n
    route.parts[0][-1][:] = yaw*x**3*(10+x*(-15+6*x))
    route.parts[1][-1][:] = yaw
    route.yaw = yaw
    route.wait("pick", "reframe", .50)
    return route.finish()


def transfer(case, view, point, index=0, *, view_yaw=0., yaw=0., shelf_release=(.06, .055), pickup=None):
    """One grasp per target and one release, no resets or corrective attempts."""
    route = Route(view, yaw=view_yaw) if pickup is None else pickup
    job = case["job"]
    point = np.asarray(point, dtype=float)
    if job.startswith("I"):
        return _lamp(route, case, point, index)
    x, y, z = case["destination"]
    shelf = job.startswith("K")
    if pickup is None:
        _historical_side_pick(route, point, case["axis"], shelf, view_yaw, yaw)
    if shelf:
        back = route.point.copy()
        back[0] = missions.SHELF_FRONT-.318
        route.move("carry", "back", back, .15)
        route.move("carry", "across", [back[0], y, back[2]], .15)
        route.move("carry", "below_shelf", [back[0], y, z+.18], .15)
        # Leave clearance for the skids at the near edge of the worktop.
        inset, raise_m = shelf_release
        x -= inset
        route.move("carry", "arrive", [x, y, z+.18], .15, hold=.45)
        height = z+raise_m
    else:
        route.move("carry", "clear_fruit", [1.25, point[1], point[2]], .15)
        # For three deliveries, split the public bin into three drop zones.
        if job == "A3":
            y += (-.083, .083, 0.)[index]
        height = z+missions.order_for(case).rim+.07
        route.move("carry", "arrive", [x, y, max(point[2], height+.08)], .15, hold=.45)
    route.move("lower", "lower", [x, y, height], .09, hold=.6)
    # Allow passive rocking on the floor to settle before retreat starts.
    # This remains inside the original 36 s delivery budget.
    route.wait("open", "open", 5.75 if shelf else 2.65, OPEN)
    route.move("retreat", "retreat", [x-.25, y, height], hold=1.2)
    route.turn("retreat", "level_heading", 0.)
    plan = route.finish()
    npick = np.count_nonzero(plan.phases == "pick")
    if npick > 18*HZ or len(plan)-npick >= case["carry_budget_s"]*HZ:
        raise ValueError("Transfer exceeds the V5 time budget")
    return plan


def _lamp(route, case, point, index):
    old = targets(case)[index].endswith("old_lamp")
    if not route.parts:
        _historical_lamp_pick(route, point, old)
    to_tray = old or case["job"] == "I1"
    goal = np.asarray(case["recycle" if to_tray else "seat"])
    bench = case.get("version") == "lamp-v3"
    lane = case["supply"][0]-.16 if bench else -.46
    route.move("carry", "back", [lane, point[1], route.point[2]], .13)
    z = goal[2] + (.13 if to_tray else .003)
    route.move("carry", "across", [lane, goal[1], z], .15, hold=.65)
    route.move("carry", "arrive", [goal[0]-.09, goal[1], z], .10, hold=.5)
    route.move("lower", "over_tray" if bench and to_tray else "insert",
               [goal[0], goal[1], z], .04, hold=.55)
    route.move("lower", "seat", goal+[0., 0., .001], .065 if to_tray else .008, hold=.65)
    route.wait("open", "open", 2.5, OPEN)
    route.move("retreat", "retreat", goal+[-.36, 0., .001], hold=1.15)
    return route.finish()


def _historical_lamp_pick(route, point, old):
    """Only for archived selectors and explicit privileged references."""
    route.move("pick", "align", point-[.12, 0., 0.])
    route.move("pick", "enter", point, .055, hold=.65)
    route.wait("pick", "close", 1.6, CLOSE)
    if old:
        route.move("pick", "unload", point+[0., 0., .003], .008, hold=.4)
        route.move("pick", "extract", point+[-.16, 0., .003], .05, hold=.85)
    else:
        route.move("pick", "extract", point+[0., 0., .14], .08, hold=.85)



def _historical_side_pick(route, point, axis, shelf, view_yaw, yaw):
    """Retain the original fixed and yaw-search references for archived runs."""
    if view_yaw or yaw:
        if shelf:
            raise ValueError("Shelf entry requires horizontal alignment")
        route.turn("pick", "align_yaw", yaw)
        pregrasp = point-.14*np.array([np.cos(yaw), np.sin(yaw), 0.])
        route.move("pick", "align", pregrasp, .13, ramp=.65)
        route.move("pick", "enter", point, .085, hold=.45, ramp=.75)
        route.wait("pick", "close", 1.50, CLOSE)
        route.move("pick", "extract", point + .14*np.asarray(axis), .10, hold=1., ramp=.75)
    else:
        route.move("pick", "align", point-[.14, 0., 0.], .10)
        route.move("pick", "enter", point, .065, hold=.55)
        route.wait("pick", "close", 1.8, CLOSE)
        route.move("pick", "extract", point + .14*np.asarray(axis), .085, hold=1.25)
