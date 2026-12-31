"""Experimental X650 L1 transport intervention, applied to reference commands only.

Call apply(delivery.trajectory(...), offset_m=.08) after a grasp has been planned.
The helper never reads observations. The CLI separately audits archived nominal
commands offline. It does not run, score or certify the safety of the new path.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import delivery
from .delivery import HZ, TICKS


OFFSET_M = .08
START_S, END_S = 19., 30.25
MAX_SPEED_M_S = .15


def _basis(plan):
    """Require the nominal level, straight, fixed-yaw quintic transport."""
    t, phase, p, velocity, yaw, grip = plan
    shapes = ((TICKS,), (TICKS,), (TICKS, 3), (TICKS, 3), (TICKS,), (TICKS,))
    if any(not isinstance(a, np.ndarray) or a.shape != shape or not np.isfinite(a).all()
           for a, shape in zip(plan, shapes, strict=True)):
        raise ValueError("Expected a complete finite X650 L1 reference")
    if (not np.array_equal(t, np.arange(TICKS)/HZ)
            or not np.array_equal(phase, np.searchsorted(delivery.BOUNDS, t, side="right"))
            or not np.allclose(velocity, np.gradient(p, 1./HZ, axis=0), rtol=0., atol=1e-10)):
        raise ValueError("Invalid time, phase or velocity in nominal trajectory")
    carry = phase == delivery.PHASES.index("carry")
    origin, arrival = p[carry][[0, -1]]
    vector = arrival-origin
    length = np.linalg.norm(vector[:2])
    straight = origin + delivery._blend(t[carry], 17.5, 31.75)[:, None]*vector
    if (length < 1e-6 or abs(vector[2]) > 1e-10 or np.ptp(yaw[carry]) > 1e-10
            or np.any(grip[carry] != 0.) or not np.allclose(p[carry], straight, rtol=0., atol=1e-10)):
        raise ValueError("Expected a completed nominal grasp plan and straight horizontal carry")
    return carry, vector[:2]/length, length


def apply(plan, *, offset_m=OFFSET_M):
    """Return a new six-array plan. Positive offsets point left in world XY.

    The displacement is 64*u^3*(1-u)^3, zero outside [0,1]. Its first two
    derivatives vanish at both ends. Tangency means projection onto the original
    travel direction. The speed norm may increase, so check its bound as well.
    """
    if (isinstance(offset_m, (bool, np.bool_)) or not isinstance(offset_m, (int, float, np.floating))
            or not np.isfinite(offset_m) or abs(offset_m) > OFFSET_M):
        raise ValueError("Expected a signed transport offset within 80 mm")
    carry, direction, length = _basis(plan)
    t, phase, p, velocity, yaw, grip = (a.copy() for a in plan)
    # The maxima of the quintic and bump derivatives are 15/8 and
    # 192/(25*sqrt(5)) respectively. Orthogonal components give a conservative
    # continuous speed bound even though the maxima occur at different times.
    vt = length * (15./8.) / (31.75-17.5)
    vn = abs(offset_m) * 192. / (25.*np.sqrt(5.)*(END_S-START_S))
    if np.hypot(vt, vn) > MAX_SPEED_M_S:
        raise ValueError("Transport exceeds the nominal benchmark speed budget")
    u = np.clip((t-START_S)/(END_S-START_S), 0., 1.)
    bump = offset_m * (4.*u*(1.-u))**3
    active = (t >= START_S) & (t <= END_S)
    if not np.all(carry[active]):
        raise ValueError("Invalid detour interval")
    normal = np.array([-direction[1], direction[0]])
    p[active, :2] += bump[active, None]*normal
    # Keep the original finite-difference convention, including the tiny
    # one-sample velocity at each endpoint of the bump's support.
    velocity[active, :2] = np.gradient(p[:, :2], 1./HZ, axis=0)[active]
    if (not np.allclose(velocity, np.gradient(p, 1./HZ, axis=0), rtol=0., atol=1e-10)
            or np.max(np.linalg.norm(velocity[carry], axis=1)) > MAX_SPEED_M_S
            or not np.allclose((velocity[:, :2]-plan[3][:, :2]) @ direction, 0., rtol=0., atol=1e-10)):
        raise ValueError("Unexpected speed or tangential change in transport")
    return t, phase, p, velocity, yaw, grip


def geometry(plan, *, offset_m=OFFSET_M):
    """Audit one nominal reference against the candidate, without a physics run."""
    changed = apply(plan, offset_m=offset_m)
    carry, tangent, _ = _basis(plan)
    t, _, p, v, _, _ = plan
    before = (t < START_S) | (t > END_S)
    if (any(not np.array_equal(a[before], b[before]) for a, b in zip(plan, changed, strict=True))
            or any(not np.array_equal(plan[i], changed[i]) for i in (0, 1, 4, 5))
            or any(not np.array_equal(plan[i][:, 2], changed[i][:, 2]) for i in (2, 3))):
        raise ValueError("Unexpected change outside the horizontal intervention")
    dp = changed[2][:, :2]-p[:, :2]
    dv = changed[3][:, :2]-v[:, :2]
    middle = round((START_S+END_S)*HZ/2.)
    displacement = dp[middle] @ [-tangent[1], tangent[0]]
    if not np.isclose(displacement, offset_m, atol=1e-10, rtol=0.):
        raise ValueError("Unexpected midpoint displacement")
    return dict(midpoint_offset_m=float(displacement), unchanged_prefix_ticks=int(round(START_S*HZ)),
                max_tangent_delta_m_s=float(np.max(abs(dv @ tangent))),
                baseline_peak_speed_m_s=float(np.linalg.norm(v[carry], axis=1).max()),
                variant_peak_speed_m_s=float(np.linalg.norm(changed[3][carry], axis=1).max()),
                max_velocity_delta_m_s=float(np.linalg.norm(dv, axis=1).max()))


def verify(root, *, seeds=None, offset_m=OFFSET_M):
    """Reconstruct nominal commands from checked archives, including active views."""
    from . import check_l1, stage_trace
    from .model import X650Model

    model = X650Model("tilt")
    records = []
    for (job, seed), path in stage_trace._paths(Path(root), seeds).items():
        info = check_l1.check_episode(path)
        if info.get("carry_offset_m", 0.) != 0.:
            raise ValueError("Offline intervention requires a nominal baseline")
        item = dict(job=job, seed=seed, view_tick=info["viewpoint_tick"], geometry=None)
        records.append(item)
        if info["outcome"] == "no_grasp":
            item["excluded"] = "no_grasp_plan"
            continue
        case = json.loads((path/"case.json").read_text())
        grasp = json.loads((path/"grasp.json").read_text())
        view = (json.loads((path/"viewpoint.json").read_text())["plan"]
                if info["viewpoint_tick"] is not None else None)
        nominal = delivery.trajectory(model, np.asarray(case["base_init_m"]), delivery.ARM,
                                      grasp, case["destination"], view=view)
        flight = np.loadtxt(path/"flight.csv", delimiter=",", skiprows=1)
        refs = np.column_stack((nominal[2], nominal[4], nominal[5]))
        check_l1._timeline("nominal XYZ/yaw/grip", flight[:, 16:21], refs, 1e-9)
        item["geometry"] = geometry(nominal, offset_m=offset_m)
    return dict(mode="offline_reference_geometry", variant_physically_tested=False,
                offset_m=offset_m, interval_s=[START_S, END_S], records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", dest="seeds")
    parser.add_argument("--offset-m", type=float, default=OFFSET_M)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2, allow_nan=False))
