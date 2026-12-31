"""Independent X650 motion evidence for one pick through release.

No contact pairs, forces or object dimensions are available in the two logs.
Even perfectly rigid co-motion cannot prove contact, distinguish a kinematic
attachment or certify placement. The benchmark judge and its scores are unchanged.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ..tools.gripper import JAW_STOP_MARGIN_M

from .delivery import HZ, PHASES
from .model import X650Model
from .search import calibrated_hand


def _first(mask, seconds=.05):
    """Start of the first uninterrupted interval, measured between timestamps."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    starts, stops = edges[::2], edges[1::2]
    sustained = starts[stops - starts >= 1 + round(seconds * HZ)]
    return int(sustained[0]) if len(sustained) else None


def conflicts(verified, motion):
    """Check only claims made by the judge, without changing any score.

    An extraction can have passed before a later loss. The I1 whole-transfer
    audit, continuous hold through lowering and separation after release cover
    more than the grasp stage. A rejected observation has no motion evidence.
    """
    flags = []
    success = verified["success"] is True
    if verified.get("nmpc", {}).get("failures"):
        flags.append("nmpc_failures")
    if motion and motion.get("jaw_stop_conflict"):
        flags.append("jaw_stop_conflict")
    if success or verified.get("stages", {}).get("grasp") is True:
        if not motion or motion.get("extraction_100mm") is not True:
            flags.append("extraction_100mm")
    if success:
        if verified.get("audit_passed") is False:
            flags.append("audit_passed")
        for key in ("hold_consistent", "release_consistent"):
            if not motion or motion.get(key) is not True:
                flags.append(key)
    return flags


def _validate(a, b, phases, anchor, axis):
    if (a.ndim != 2 or a.shape[1] != 17 or len(a) < 2 or b.shape != (len(a), 29)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected finite paired states.csv and flight.csv rows")
    t = np.arange(len(a)) / HZ
    if (not np.allclose(a[:, 0], t, rtol=0, atol=1.e-6)
            or not np.allclose(b[:, 0], t, rtol=0, atol=1.e-6)):
        raise ValueError("Expected synchronized consecutive 120 Hz ticks")
    code = b[:, 1]
    if (code[0] != 0 or code[-1] >= len(PHASES) or not np.isin(np.diff(code), [0, 1]).all()
            or not np.array_equal(phases, np.asarray(PHASES)[code.astype(int)])):
        raise ValueError("Missing, out-of-order or mismatched phases")
    for q in (a[:, 4:8], a[:, 11:15]):
        if not np.allclose(np.linalg.norm(q, axis=1), 1., atol=1.e-4, rtol=0):
            raise ValueError("Expected unit object and TCP xyzw quaternions")
    if (anchor.shape != (3,) or axis.shape != (3,) or not np.isfinite(anchor).all()
            or not np.isclose(np.linalg.norm(axis), 1.)):
        raise ValueError("Expected a finite object anchor and unit extraction axis")


def audit(states, flight, phases, *, anchor=(0., 0., 0.), axis=(0., 0., 1.)):
    """Read one synchronized X650 transfer, with a local anchor and world axis.

    The per-finger reference is a command, not a force measurement. Compare
    it to the observed gap only after settling. A loss pattern must last
    50 ms, co-motion for 0.5 s. Keep 100 mm extraction separate from holding.
    Null verdicts mean unavailable evidence or an unmet prerequisite.
    """
    a, b, anchor, axis = (np.asarray(x, dtype=float) for x in (states, flight, anchor, axis))
    _validate(a, b, phases, anchor, axis)
    phase = np.asarray(phases)
    hand = calibrated_hand(X650Model("tilt"))
    residual = hand.aperture(-1.) - hand.closed_width
    closed, opened = hand.closed_width + residual, hand.open_width + residual
    if (np.any(b[:, 20] * 2 < hand.closed_width - 1.e-6)
            or np.any(b[:, 20] * 2 > hand.open_width + 1.e-6)
            or np.any(a[:, 15:] < hand.closed_width / 2 - .0005)
            or np.any(a[:, 15:] > hand.open_width / 2 + .0005)):
        raise ValueError("Finger reference or measurement outside X650 stops")
    travel = a[:, 15:].sum(axis=1)
    gap = travel + residual
    command = 2 * b[:, 20] + residual
    pick = phase == "pick"
    transit = np.isin(phase, ["carry", "lower"])
    at_open_limit = transit & (travel >= hand.open_width - JAW_STOP_MARGIN_M)
    events = {}
    metrics = dict(open_limit_gap_mm=float(1000 * (opened - JAW_STOP_MARGIN_M)),
                   open_limit_ticks=int(at_open_limit.sum()))
    result = dict(status="not_attempted", hold_consistent=None, release_consistent=None,
                  extraction_100mm=None, jaw_stop_conflict=False, contact_verified=None,
                  evidence="kinematics_only", events_s=events, measurements=metrics)

    def mark(name, tick):
        events[name] = None if tick is None else float(a[tick, 0])

    # Find the first settled closing reference, including legacy partial
    # closure. Never re-anchor on a later re-close or at phase boundaries.
    settled = np.r_[False, np.abs(np.diff(command)) < .0001]
    start = _first(pick & settled & (command < opened - .002))
    if start is None:
        if np.any(command < opened - .002):
            result["status"] = "unsettled_command"
        return result
    mark("close", start)
    n = round(.05 * HZ) + 1
    baseline = float(np.median(gap[start:start+n]))
    ticks = np.arange(len(a))
    after = ticks >= start
    # A release is expected only inside the scheduled open phase. A wide
    # part can exceed the old benchmark limit under a sustained closing command.
    holding = after & (pick | transit)
    opening = command >= max(baseline - .001, command[start] + .001)
    full = gap >= opened - .001
    empty = gap <= closed + .002
    blocked = ~(empty | full) & (gap >= command + .002)
    changed = np.abs(gap - baseline) > .004
    obj = Rotation.from_quat(a[:, 4:8])
    tool = Rotation.from_quat(a[:, 11:15])
    center = a[:, 1:4] + obj.apply(anchor)
    tcp = a[:, 8:11]
    relative = tool.inv().apply(center - tcp)
    rotation = tool.inv() * obj
    drift = np.linalg.norm(relative - relative[start], axis=1)
    turn = (rotation[start].inv() * rotation).magnitude()
    # The 20 mm translation bound follows benchmark extraction. A 0.1 rad change
    # moves a point 100 mm away by about 10 mm. Both are diagnostic limits.
    slip = (drift > .020) | (turn > .1)
    near = np.linalg.norm(relative - hand.tip_offset, axis=1) < .10
    lift = (center - center[start]) @ axis
    motion = (tcp - tcp[start]) @ axis
    stable = holding & blocked & ~changed & ~slip & near
    moving = stable & pick & (lift >= .020) & (motion >= .020)
    followed = _first(moving)
    carried = _first(moving, .5)
    extracted = _first(moving & (lift >= .100), .5)
    # Compensate for deliberate lowering and wrist rotation. A stationary
    # object left on its support cannot count as an observed fall.
    falling = np.maximum.accumulate(center[start:, 2]) - center[start:, 2] > .030
    below = tcp[:, 2] + tool.apply(relative[start])[:, 2] - center[:, 2] > .030
    drop = holding & below
    drop[start:] &= falling
    faults = dict(early_open_command=opening, measured_open=full, empty=empty,
                  gap_change=changed, pose_slip=slip, fall=drop, unsupported=~blocked | ~near)
    times = {name: _first(holding & mask) for name, mask in faults.items()}
    for name, tick in dict(times, co_motion=carried, extraction_100mm=extracted).items():
        mark(name, tick)
    metrics.update(close_command_gap_mm=float(1000 * command[start]),
                   initial_gap_mm=1000 * baseline,
                   min_gap_mm=float(1000 * gap[holding].min()),
                   max_gap_mm=float(1000 * gap[holding].max()),
                   max_pick_extraction_mm=float(1000 * lift[holding & pick].max()),
                   max_relative_drift_mm=float(1000 * drift[holding].max()),
                   max_relative_turn_rad=float(turn[holding].max()))
    result["extraction_100mm"] = extracted is not None
    if not transit.any():
        result["status"] = "incomplete"
        return result
    result["hold_consistent"] = False
    # Preserve chronology. A later open command does not explain a fall
    # already in progress. A wider gap alone does not imply separation.
    early = times["early_open_command"]
    fell = times["fall"]
    if (fell is not None and followed is not None and followed < fell
            and (early is None or fell < early)):
        result["status"] = "drop_pattern"
    elif early is not None:
        response = _first(holding & (ticks >= early) & (gap > baseline + .001))
        detached = response is not None and _first(holding & (ticks >= response) & (drift > .020)) is not None
        result["status"] = "premature_release" if detached else "premature_open_command"
    elif carried is None:
        if baseline <= closed + .002 and times["empty"] is not None:
            result["status"] = "empty_closure"
        elif times["pose_slip"] is not None and _first(holding & blocked) is not None:
            result["status"] = "slip_before_lift"
        else:
            result["status"] = "no_co_motion"
    elif times["measured_open"] is not None:
        result["status"] = "opened_without_command"
    elif times["pose_slip"] is not None:
        result["status"] = "pose_slip"
    elif _first(holding & ~stable) is not None:
        result["status"] = "gap_or_proximity_inconsistent"
    elif not (phase == "open").any():
        result.update(status="incomplete", hold_consistent=None)
    else:
        result.update(status="hold_consistent", hold_consistent=True, jaw_stop_conflict=bool(at_open_limit.any()))
        # Require actual jaw opening, then separation during withdrawal.
        # Width alone cannot prove release of a wide object.
        commanded = command >= opened - .001
        intent = _first((phase == "open") & opening)
        premature = _first((phase == "open") & (ticks < (len(a) if intent is None else intent))
                           & (full | slip | empty))
        released = _first((phase == "open") & commanded & full & (gap > baseline + .001))
        clear = (phase == "retreat") & commanded & full & (drift > .05)
        separated = _first(clear, .5)
        # Keep the first confirmed opening as the anchor. A later reopening
        # cannot erase a sustained reclosure, even before withdrawal starts.
        interrupted = (_first((ticks >= released) & ~(commanded & full))
                       if released is not None else None)
        returned = _first((ticks >= separated) & ~clear) if separated is not None else None
        mark("loss_before_release_command", premature)
        mark("opened", released)
        mark("opening_interrupted", interrupted)
        mark("separated", separated)
        mark("separation_interrupted", returned)
        if (phase == "retreat").any():
            result["release_consistent"] = (premature is None and released is not None and interrupted is None
                                            and separated is not None and returned is None and bool(clear[-n:].all()))
            if not result["release_consistent"]:
                result["status"] = "release_unverified"
    return result
