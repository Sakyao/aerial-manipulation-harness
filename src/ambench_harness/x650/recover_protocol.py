"""Single decision near the end of a physical X650 K1 transport.

Only observation() crosses the policy boundary. Private labels describe what
the evaluator requested and require separate confirmation from measured poses.
"""
import base64
import io

import numpy as np
from scipy.spatial.transform import Rotation

from . import delivery, workcell
from .delivery import HZ, PHASES

PROTOCOL = "x650-k1-carry-recovery-v1"
CONDITIONS = ("nominal", "short")
AGENTS = ("continue", "feedback")
START = round(delivery.BOUNDS[0]*HZ)
HANDOFF = round(delivery.BOUNDS[1]*HZ)
EXTRA = round(4.5*HZ)
LENGTH = delivery.TICKS+EXTRA
SHORT_M = .26
MAX_SHIFT = .30
MOVE_S = 4.
PHASE_INDEX = np.searchsorted(np.asarray(delivery.BOUNDS)+[0., 4.5, 4.5, 4.5],
                              np.arange(LENGTH)/HZ, side="right")
PHASE_NAMES = np.asarray(PHASES)[PHASE_INDEX].tolist()


def path(plan, condition, delta=(0., 0.)):
    """Shorten the horizontal leg only. Future lowering is relative to arrival.

    Both arms of the experiment have the same 4.5 s slot. A new command can
    translate the remaining path, never warp a physical body or skip a frame.
    """
    delta = np.asarray(delta, dtype=float)
    if (condition not in CONDITIONS or delta.shape != (2,) or not np.isfinite(delta).all()
            or np.linalg.norm(delta) > MAX_SHIFT):
        raise ValueError("Invalid intervention or correction")
    t, phase, pos, vel, yaw, grip = plan
    if (len(t) != delivery.TICKS or not np.array_equal(t, np.arange(len(t))/HZ)
            or not np.array_equal(phase, np.searchsorted(delivery.BOUNDS, t, side="right"))):
        raise ValueError("Expected the unmodified 120 Hz L1 schedule")
    seconds = np.arange(LENGTH)/HZ
    index = np.r_[np.arange(HANDOFF), np.full(EXTRA, HANDOFF), np.arange(HANDOFF, len(t))]
    p = pos[index].copy()
    if condition == "short":
        p[:, 1] -= SHORT_M*delivery._blend(seconds, START/HZ, 31.75)
    p[:, :2] += delivery._blend(seconds, HANDOFF/HZ, HANDOFF/HZ+MOVE_S)[:, None]*delta
    # Preserve the exact original reference, including velocity, until carry.
    velocity = vel[index].copy()
    velocity[START:HANDOFF+EXTRA] = np.gradient(p, 1/HZ, axis=0)[START:HANDOFF+EXTRA]
    return seconds, PHASE_INDEX, p, velocity, yaw[index], grip[index]


def _png(array):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def observation(states, wrist, destination):
    """Fresh RGB-D plus FK and finger sensors. Exclude masks and scene poses."""
    if len(states) != HANDOFF+1:
        raise ValueError("A decision requires a complete, causal observation history")
    depth = np.asarray(wrist["depth"])
    valid = np.isfinite(depth) & (depth > 0.) & (depth <= 65.535)
    mm = np.rint(np.where(valid, depth, 0.)*1000).astype(np.uint16)
    if not mm.any() or wrist["rgb"].shape != (*depth.shape, 3):
        raise ValueError("Missing synchronized wrist RGB-D")
    camera = dict(rgb_png=_png(wrist["rgb"]), depth_mm_png=_png(mm),
                  K=wrist["K"].tolist(), camera_to_world=wrist["camera_to_world"].tolist())
    samples = [dict(ago_s=(HANDOFF-k)/HZ, tcp_xyz_xyzw=states[k, 8:15].tolist(),
                    finger_travel_m=states[k, 15:17].tolist())
               for k in range(HANDOFF-HZ, HANDOFF+1, HZ//10)]
    return dict(instruction="Place the carried can in the green tray, release and withdraw.",
                next_skill="lower", destination_m=list(destination), wrist=camera, history=samples,
                max_shift_m=MAX_SHIFT, budget_s=EXTRA/HZ)


def decide(packet, agent):
    """Stateless harness. Replacement policies need only JSON in, JSON out."""
    if agent not in AGENTS:
        raise ValueError("Unknown policy")
    action = dict(diagnosis="normal", skill="continue", delta_xy_m=[0., 0.])
    if agent == "continue":
        return action
    recent = packet["history"][-3:]
    gaps = [sum(r["finger_travel_m"]) for r in recent]
    if min(gaps) <= .002 or max(gaps) >= .060:
        return dict(action, diagnosis="uncertain")
    xy = np.median([r["tcp_xyz_xyzw"][:2] for r in recent], axis=0)
    delta = np.asarray(packet["destination_m"][:2])-xy
    if .05 < np.linalg.norm(delta) <= packet["max_shift_m"]:
        return dict(diagnosis="misaligned", skill="translate", delta_xy_m=delta.tolist())
    return action


def validate(action):
    if (not isinstance(action, dict) or set(action) != {"diagnosis", "skill", "delta_xy_m"}
            or action["diagnosis"] not in ("normal", "misaligned", "uncertain")
            or action["skill"] not in ("continue", "translate")
            or not isinstance(action["delta_xy_m"], list) or len(action["delta_xy_m"]) != 2
            or not all(type(v) in (float, int) for v in action["delta_xy_m"])):
        raise ValueError("Invalid recovery decision")
    norm = np.linalg.norm(action["delta_xy_m"])
    if not np.isfinite(norm) or norm > MAX_SHIFT or (norm == 0.) != (action["skill"] == "continue"):
        raise ValueError("Invalid translation")
    return action


def classify(case, report, states, condition):
    """Inspect the first transport before any policy action. Use the benchmark judge.

    The last observation is a boundary sample. Temporarily label it lower
    to close the first transport in workcell.score. No lower command runs.
    """
    if len(states) != HANDOFF+1 or condition not in CONDITIONS:
        raise ValueError("Invalid handoff")
    first = workcell.score(case, report, states, PHASE_NAMES[:HANDOFF]+["lower"])
    pos = np.array([workcell.measured_center(report, case["target"], row[1:8])
                    for row in states[-13:]])
    origin = workcell.measured_center(report, case["target"], states[0, 1:8])
    gap = states[-13:, 15:].sum(axis=1)
    offset = pos[:, :2]-case["destination"][:2]
    tcp = states[-13:, 8:11]
    rel = Rotation.from_quat(states[-13:, 11:15]).inv().apply(pos-tcp)
    held = bool(first["eligible_starts"].get("transport") and not first["dropped_in_transit"]
                and (pos[:, 2]-origin[2] >= .100).all() and ((gap > .002) & (gap < .060)).all()
                and np.linalg.norm(rel, axis=1).max() < .10
                and np.linalg.norm(rel-rel[0], axis=1).max() <= .020)
    arrived = first["stages"]["transport"]
    normal = held and arrived is True and np.linalg.norm(offset, axis=1).max() < .05
    short = (held and arrived is False and np.all(np.abs(offset[:, 0]) < .05)
             and np.all((offset[:, 1] < -.20) & (offset[:, 1] > -.32)))
    return dict(verified=bool(normal if condition == "nominal" else short), held=held,
                grasp=first["stages"]["grasp"], transport=arrived, offset_xy_m=offset[-1].tolist(),
                finger_travel_m=float(gap[-1]), lift_m=float(pos[-1, 2]-origin[2]))


def compare(a, b, through):
    """Compare entire pre-intervention or handoff prefixes at 120 Hz.

    States include the handoff measurement. Commands stop one sample earlier.
    """
    x, y = a["states"][:through+1], b["states"][:through+1]
    u, v = a["flight"][:through+1], b["flight"][:through+1]
    if through not in (START, HANDOFF) or min(map(len, (x, y, u, v))) <= through:
        raise ValueError("Incomplete physical prefix")

    def distance(left, right):
        return float(np.linalg.norm(left-right, axis=1).max())

    def turn(left, right):
        return float((Rotation.from_quat(left).inv()*Rotation.from_quat(right)).magnitude().max())

    errors = dict(reference=float(np.max(abs(u[:-1, 16:21]-v[:-1, 16:21]))),
                  reference_m_s=distance(a["velocities"][:through], b["velocities"][:through]),
                  base_m=distance(u[:, 2:5], v[:, 2:5]), tcp_m=distance(x[:, 8:11], y[:, 8:11]),
                  body_m=distance(x[:, 1:4], y[:, 1:4]), finger_m=float(np.max(abs(x[:, 15:]-y[:, 15:]))),
                  joint_rad=float(np.max(abs(u[:, 9:16]-v[:, 9:16]))),
                  base_rad=turn(u[:, 5:9], v[:, 5:9]), tcp_rad=turn(x[:, 11:15], y[:, 11:15]),
                  body_rad=turn(x[:, 4:8], y[:, 4:8]))
    limits = dict(reference=1e-6, reference_m_s=1e-6, base_m=.005, tcp_m=.005, body_m=.003, finger_m=.002,
                  joint_rad=.02, base_rad=.02, tcp_rad=.02, body_rad=.035)
    return dict(through=through, maxima=errors, limits=limits,
                violations=[k for k, v in limits.items() if not errors[k] <= v],
                passed=all(errors[k] <= v for k, v in limits.items()))


def score(case, report, states, action):
    verdict = workcell.score(case, report, states, PHASE_NAMES, expected_ticks=LENGTH)
    return dict(success=verdict["success"], outcome=verdict["outcome"], stages=verdict["stages"],
                recovered=verdict["stages"]["transport"] is True,
                intervened=action["skill"] != "continue",
                detected=action["diagnosis"] == "misaligned")


def aggregate(groups):
    """Use only complete, matched quadruples. Keep gains and regressions separate."""
    eligible = [g["cases"] for g in groups if g["matched"]]
    metrics = {}
    for condition in CONDITIONS:
        pairs = [tuple(group[condition][a]["final"] for a in AGENTS) for group in eligible]
        gains = sum(not a["success"] and b["success"] for a, b in pairs)
        losses = sum(a["success"] and not b["success"] for a, b in pairs)
        metrics[condition] = dict(n=len(pairs), continue_completed=sum(a["success"] for a, _ in pairs),
            feedback_completed=sum(b["success"] for _, b in pairs), gained=gains, lost=losses,
            both_failed=sum(not a["success"] and not b["success"] for a, b in pairs),
            feedback_failed=sum(not b["success"] for _, b in pairs),
            intervened_but_failed=sum(b["intervened"] and not b["success"] for _, b in pairs),
            net_gain=(gains-losses)/len(pairs) if pairs else None,
            feedback_interventions=sum(b["intervened"] for _, b in pairs),
            feedback_alerts=sum(b["detected"] for _, b in pairs),
            feedback_in_zone=sum(b["recovered"] for _, b in pairs))
    return dict(planned_seeds=len(groups), matched_seeds=len(eligible),
                excluded_seeds=[g["seed"] for g in groups if not g["matched"]], by_condition=metrics)
