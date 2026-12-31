"""Offline, level-body X650 side reach. No flight, commands or score changes.

From a checkout with the X650 dependencies:
  PYTHONPATH=src python -m ambench_harness.x650.side_reach --jobs lamp A2 A3 --seed 101
  PYTHONPATH=src python -m ambench_harness.x650.side_reach --jobs K2 K3 --seed 101
  PYTHONPATH=src python -m ambench_harness.x650.side_reach --jobs K3 --shelf-raise-mm 10 --shelf-back-mm 15

Both kitchen commands also need pxr (OpenUSD) and the AM-Bench can asset.
Coordinates are nominal task geometry, including privileged target centres.
The samples test reach, not grasp selection, stable flight or contact.
"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..unified import missions
from .delivery import HZ, _blend
from .model import ARM_JOINTS, X650Model, _origin
from .targets import finger_travel


# The current benchmark command is 140 mm along case["axis"] (StationTrial._extraction_goal).
# Its 100 mm scoring gate concerns measured object travel, not a TCP command.
EXTRACTION = .140
JOBS = ("lamp", "K2", "K3", "A2", "A3")


def solve(model, tcp):
    """Positive-elbow IK for horizontal +X, in the level base frame, metres."""
    tcp = np.asarray(tcp, float)
    if (tcp.ndim not in (1, 2) or tcp.shape[-1] != 3 or not tcp.size
            or not np.isfinite(tcp).all() or np.any(np.abs(tcp[..., 1]) > 1.e-9)):
        raise ValueError("Expected finite TCP points in the base XZ plane")
    neutral = model.fk(arm=np.zeros(3))
    shoulder, elbow, wrist, pad = (neutral[k][:3, 3] for k in
        ("arm_link1", "arm_link2", "arm_wrist_link", "gripper_tcp_link"))
    a, b = elbow[0] - shoulder[0], wrist[0] - elbow[0]
    x, _, z = np.moveaxis(tcp - shoulder - (pad - wrist), -1, 0)
    cosine = (x*x + z*z - a*a - b*b) / (2*a*b)
    if np.any(np.abs(cosine) > 1. + 1.e-12):
        raise ValueError("Outside two-link radial reach at horizontal pitch")
    q2 = np.arccos(np.clip(cosine, -1., 1.))
    q1 = np.arctan2(z, x) - np.arctan2(b * np.sin(q2), a + b * np.cos(q2))
    q = np.stack([q1, q2, -q1 - q2], axis=-1)
    for name, angle in zip(ARM_JOINTS, np.moveaxis(q, -1, 0)):
        stop = model.limits[name]
        if np.any((angle < stop.lower - 1.e-12) | (angle > stop.upper + 1.e-12)):
            raise ValueError(f"Positive-elbow solution exceeds {name} limits")
    return q


def _dock(model):
    # Same level TCP offset at seated lamp, can centre and each fruit centre.
    return model.fk(arm=np.deg2rad([-50., 70., -20.]))["gripper_tcp_link"][:3, 3] + [.05, 0., 0.]


def _segment(model, start, end, base, seconds, *, fly=False, grip=.031):
    """Sample quintic TCP translation. If flying, the base follows the same delta."""
    if not np.isfinite(seconds) or seconds <= 0 or not float(seconds * HZ).is_integer():
        raise ValueError("Duration must comprise whole positive physics ticks")
    t = np.arange(round(seconds * HZ) + 1) / HZ
    delta = _blend(t, 0., seconds)[:, None] * (np.asarray(end) - start)
    points = start + delta
    bases = base + (delta if fly else np.zeros_like(delta))
    q = solve(model, points - bases)
    speed = np.max(np.abs(np.diff(q, axis=0)), axis=0) * HZ
    if np.any(speed > [model.limits[name].velocity for name in ARM_JOINTS]):
        raise ValueError("Segment exceeds URDF joint speed limits")
    frames = [model.fk(arm=angles, grip=grip) for angles in q]
    tcp = np.stack([frame["gripper_tcp_link"] for frame in frames])
    error = np.linalg.norm(tcp[:, :3, 3] + bases - points, axis=1)
    if error.max() > 1.e-9 or not np.allclose(tcp[:, :3, :3], np.eye(3), atol=1.e-9, rtol=0):
        raise ValueError("FK disagrees with requested horizontal TCP path")
    row = dict(samples=len(t), seconds=seconds, delta_m=delta[-1].tolist(),
               base_delta_m=(bases[-1]-bases[0]).tolist(),
               start_deg=np.rad2deg(q[0]).tolist(), end_deg=np.rad2deg(q[-1]).tolist(),
               peak_tcp_speed_m_s=float(HZ * np.linalg.norm(np.diff(points, axis=0), axis=1).max()),
               max_speed_rad_s=speed.tolist(), max_fk_error_m=float(error.max()))
    return row, frames, bases


def _envelopes(model, frames, bases):
    """URDF primitive world AABBs at each sample with rotors at zero tilt."""
    for link in ET.parse(model.path).findall("link"):
        name = link.get("name")
        for part in link.findall("collision"):
            transform = np.stack([f[name] for f in frames]) @ _origin(part)
            center = transform[:, :3, 3] + bases
            rotation = transform[:, :3, :3]
            shape = part.find("geometry")[0]
            label = part.get("name", name)
            if shape.tag == "box":
                half = np.abs(rotation) @ (np.fromstring(shape.get("size"), sep=" ") / 2)
                if name.startswith("gripper_finger"):
                    # Enclose all closing positions, including both stops.
                    center[:, 1] = bases[:, 1]
                    half[:, 1] += np.abs(transform[:, 1, 3])
                yield label, center, half
            elif shape.tag == "cylinder":
                # Split long oblique arms to avoid filling the empty corners
                # of a single bounding box beside the lower sliding rail.
                count = 16 if name in ("arm_link1", "arm_link2") else 1
                direction = rotation[:, :, 2]
                step = direction * (float(shape.get("length")) / count)
                radial = np.sqrt(np.maximum(0., 1. - direction**2)) * float(shape.get("radius"))
                for i in range(count):
                    yield label, center + (i - (count-1)/2)*step, np.abs(step)/2 + radial
            else:
                raise ValueError(f"Unsupported X650 collision primitive {shape.tag}")


def lamp(model):
    """Example socket in the x=0 plane. The 60 mm plug offset is hypothetical."""
    pre, seated, removed = (np.array([x, 0., 2.4]) for x in (-.080, -.030, -.150))
    base = seated - _dock(model)
    grip = finger_travel(model, .044)
    insert, frames, bases = _segment(model, pre, seated, base, 2., grip=grip)
    withdraw, _, _ = _segment(model, seated, removed, base, 3., grip=grip)
    gaps = {label: float(-(p[:, 0] + h[:, 0]).max())
            for label, p, h in _envelopes(model, frames, bases)
            if label.startswith(("gripper_finger", "rotor_"))}
    return dict(socket_m=[0., 0., 2.4], base_m=base.tolist(), plug_offset_m=.060,
                insertion_depth_m=.030, grip_m=grip, insert=insert, withdraw=withdraw,
                finger_to_plane_m=min(v for k, v in gaps.items() if k.startswith("gripper")),
                rotor_to_plane_m=min(v for k, v in gaps.items() if k.startswith("rotor")),
                scope="Hypothetical flat socket face only. No housing, gravity retention or axial rotation.")


def _kitchen_geometry(case, opening):
    """Build actual benchmark fixtures in memory and read the can's USD bounds."""
    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError as exc:
        raise ImportError("K2/K3 require OpenUSD (pxr). Other jobs: --jobs lamp A2 A3") from exc
    from ..unified import interiors, kitchen

    objects = Path(__file__).resolve().parents[3] / "benchmarks/ambench/source/ambench/ambench/assets/objects"
    stage = Usd.Stage.CreateInMemory()
    kit = interiors.Set(stage)
    kitchen.kitchen(kit, objects / "configuration/materials/light-wood.png",
                    job=case["job"], initial=opening)
    missions.build_receiver(kit, missions.order_for(case))
    cache = UsdGeom.BBoxCache(0, ["default", "render"])
    fixtures = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            fixtures[prim.GetName()] = np.array([box.GetMidpoint(), box.GetSize()/2])
    asset = Usd.Stage.Open(str(objects / "cabinet_can/can.usd"))
    bounds = cache.ComputeWorldBound(asset.GetPrimAtPath("/can")).ComputeAlignedRange()
    return fixtures, float(bounds.GetSize()[2])


def _screen(model, frames, bases, fixtures):
    # A positive max-axis gap is a lower bound on distance. An overlap
    # is a flag for inspection, never a measured penetration or contact.
    centers, half = np.stack(list(fixtures.values()), axis=1)
    closest = (float("inf"), "", "", 0)
    for label, p, h in _envelopes(model, frames, bases):
        gap = (np.abs(p[:, None] - centers) - half - h[:, None]).max(axis=2)
        tick, box = np.unravel_index(gap.argmin(), gap.shape)
        closest = min(closest, (float(gap[tick, box]), label, list(fixtures)[box], int(tick)))
    gap, label, fixture, tick = closest
    return dict(min_axis_gap_m=gap, robot=label, fixture=fixture, tick=tick, possible_overlap=gap <= 0.)


def shelf(model, case, *, raise_mm=0., back_mm=0.):
    """Check the final approach, vertical extraction and benchmark aisle waypoint."""
    opening = missions.MIN_OPEN if case["job"] == "K3" else 0.
    fixtures, height = _kitchen_geometry(case, opening)
    center = np.array(case["layout"]["cabinet_can"][:3])
    center[2] += height / 2  # Resting on the shelf, after the nominal 2 mm spawn gap.
    pad = ET.parse(model.path).find("link[@name='gripper_finger_left']/collision")
    size = np.fromstring(pad.find("geometry/box").get("size"), sep=" ")
    if abs(raise_mm) / 1000 + size[2] / 2 > height / 2:
        raise ValueError("Finger pads extend beyond can height")
    grasp = center + [0., 0., raise_mm / 1000]
    base = grasp - _dock(model) - [back_mm / 1000, 0., 0.]
    pre = grasp - [EXTRACTION, 0., 0.]
    up = grasp + EXTRACTION * np.asarray(case["axis"])
    f = model.fk(arm=solve(model, grasp-base))
    tip = (f["gripper_finger_left"] @ _origin(pad))[0, 3] - f["gripper_tcp_link"][0, 3] + size[0]/2
    aisle = missions.motion(case, "carry", np.r_[up, 1., 0., 0., 0., -1.], [tip, 0., 0.])[0][:3]
    try:
        solve(model, aisle-base)
    except ValueError as exc:
        fixed_error = str(exc)
    else:
        fixed_error = None
    back = up - [EXTRACTION, 0., 0.]
    segments = {}
    initial = None
    for name, a, b, seconds in (("enter", pre, grasp, 4.), ("lift", grasp, up, 4.),
                                 ("retract", up, back, 4.), ("back_away", back, aisle, 6.5)):
        row, frames, bases = _segment(model, a, b, base, seconds, fly=name == "back_away")
        row["screen"] = _screen(model, frames, bases, fixtures)
        if name == "enter" and opening:
            closed, _ = _kitchen_geometry(case, case["initial_open_m"])
            initial = _screen(model, frames, bases, closed)
        segments[name] = row
    return dict(center_m=center.tolist(), grasp_tcp_m=grasp.tolist(), base_m=base.tolist(), can_height_m=height,
                front_depth_m=float(center[0]-missions.SHELF_FRONT), initial_open_m=case.get("initial_open_m"),
                initial_door_screen=initial, assumed_open_m=opening or None, tip_offset_m=tip,
                aisle_tcp_m=aisle.tolist(), withdrawal_m=float(up[0]-aisle[0]),
                fixed_base_aisle_error=fixed_error, segments=segments,
                scope="Sampled robot vs static kitchen and tray AABBs. No carried can, door motion, "
                      "self-collision, insertion contact or delivery after the aisle waypoint.")


def orchard(model, case):
    """Repeat one nominal reach at every specified fruit, without changing the scene."""
    fruits = []
    for target, lane in zip(case["targets"], case["inspection_lanes"], strict=True):
        name = target.split("/")[-1]
        center = np.array(case["layout"][name][:3])
        base = center - _dock(model)
        out = center + EXTRACTION * np.asarray(case["axis"])
        station = np.array(missions.observation_station(lane))
        row, _, _ = _segment(model, center, out, base, 4.)
        neighbor = min(abs(center[1] - xyz[1]) for key, xyz in case["layout"].items() if key != name)
        fruits.append(dict(target=target, center_m=center.tolist(), base_m=base.tolist(),
                           station_to_center_m=(center-station).tolist(),
                           nearest_other_center_y_m=float(neighbor), extract=row))
    return dict(fruits=fruits, scope="Independent nominal positions. No transit from observation stations, "
                "fruit or branch collision, detachment force, grip, prior harvest state or delivery.")


def calibrate(jobs, seed, *, shelf_raise_mm=0., shelf_back_mm=0.):
    if (not jobs or len(jobs) != len(set(jobs)) or not set(jobs).issubset(JOBS)
            or type(seed) is not int or seed < 0 or not np.isfinite([shelf_raise_mm, shelf_back_mm]).all()):
        raise ValueError("Expected distinct side tasks, nonnegative seed and finite offsets")
    model = X650Model("tilt")
    report = dict(seed=seed, hz=HZ, evidence="offline_kinematics_only",
                  shelf_raise_mm=shelf_raise_mm, shelf_back_mm=shelf_back_mm,
                  assumptions="Level +X, positive elbow, known centres, zero rotor tilt", jobs={})
    if "lamp" in jobs:
        report["jobs"]["lamp"] = lamp(model)
    tasks = [name for name in jobs if name != "lamp"]
    if tasks:
        for case in missions.suite(dict(mission="work_order", jobs=tasks, seeds=[seed])):
            if case["job"].startswith("K"):
                row = shelf(model, case, raise_mm=shelf_raise_mm, back_mm=shelf_back_mm)
            else:
                row = orchard(model, case)
            report["jobs"][case["job"]] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--jobs", choices=JOBS, nargs="+", default=JOBS)
    parser.add_argument("--shelf-raise-mm", type=float, default=0., help="Shift grasp above the can centre")
    parser.add_argument("--shelf-back-mm", type=float, default=0., help="Shift the base back from the shelf")
    args = parser.parse_args()
    data = calibrate(args.jobs, args.seed, shelf_raise_mm=args.shelf_raise_mm, shelf_back_mm=args.shelf_back_mm)
    print(json.dumps(data, indent=2, allow_nan=False))
