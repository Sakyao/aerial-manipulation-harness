"""Mine recorded X650 L1 handoffs. Operator-only output, no simulator or policy.

python -m ambench_harness.x650.recovery_candidates ROOT [ROOT ...] [--export NEW_DIR]
Only the anonymized observations/ subdirectory is for a policy input adapter.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import secrets

import numpy as np

from ..tools.gripper import JAW_STOP_MARGIN_M
from scipy.spatial.transform import Rotation

from ..airvla_grasp import HOLD_S, LIFT_M
from ..unified.stages import digest
from . import check_l1, delivery, hold_audit, l1, ros_i1, stage_trace
from .delivery import ARM, HZ
from .model import X650Model
from .search import calibrated_hand

# Match stage_trace: last pick observation, *before* issuing this tick's command.
HANDOFF = round(delivery.BOUNDS[0]*HZ)-1
WINDOW = round(HOLD_S*HZ)+1
SETTINGS = ("controller", "solver_interface", "finger_slew_from", "compensation_limit_n",
            "observation_policy", "surface_profile", "viewpoint_mode", "viewpoint_tick")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _signature(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def screen(states, flight, anchor, axis, *, grasp, eligible):
    """Private diagnostic screen on a pick prefix. No carry or release evidence.

    grasp and eligible are the benchmark grasp and transport-start verdicts recomputed
    by check_l1. They concern the observed pick, not the final task result.
    """
    if len(states) != HANDOFF+1 or len(flight) != len(states):
        raise ValueError("Expected exactly the pick observations through handoff")
    a, b = states, flight.copy()
    # The plan at the handoff has not been acted on. Only use past references.
    b[-1, 16:21] = b[-2, 16:21]
    audit = hold_audit.audit(a, b, ["pick"]*len(a), anchor=anchor, axis=axis)
    events = audit["events_s"]
    hand = calibrated_hand(X650Model("tilt"))
    close = hand.closed_width+JAW_STOP_MARGIN_M
    width = a[-WINDOW:, 15:].sum(axis=1)
    gap = width + hand.aperture(-1.) - hand.closed_width
    obj = Rotation.from_quat(a[:, 4:8])
    center = a[:, 1:4]+obj.apply(anchor)
    delta = center-center[0]
    lift = delta @ axis
    tool = Rotation.from_quat(a[-WINDOW:, 11:15]).inv()
    rel = tool.apply(center[-WINDOW:]-a[-WINDOW:, 8:11])
    orient = tool*obj[-WINDOW:]
    turn = (orient[0].inv()*orient).magnitude().max()
    drift = np.linalg.norm(rel-rel[0], axis=1).max()
    distance = np.linalg.norm(rel-hand.tip_offset, axis=1)
    displacement = np.linalg.norm(delta[-WINDOW:], axis=1).max()
    closed = events.get("close") is not None and np.all(2*b[-WINDOW-1:-1, 20] <= close)
    stable = (events.get("co_motion") is not None and drift <= .020 and turn <= .1
              and np.all((width > close) & (width < hand.open_width-JAW_STOP_MARGIN_M) & (distance < .10)))
    measurements = dict(max_lift_mm=float(1000*lift.max()), handoff_lift_mm=float(1000*lift[-1]),
                        gap_mm=float(1000*gap[-1]), drift_mm=float(1000*drift),
                        turn_rad=float(turn), max_displacement_mm=float(1000*displacement),
                        first_empty_s=events.get("empty"), first_co_motion_s=events.get("co_motion"),
                        grasp=grasp, transport_eligible=eligible)
    # Keep ambiguous closures, falls and interrupted holds out of all three classes.
    label, reason = None, "ambiguous_pick"
    if not closed:
        reason = "no_sustained_close"
    elif grasp and eligible and stable and np.all(lift[-WINDOW:] >= LIFT_M):
        label = "normal"
    elif not grasp and not eligible:
        if (lift.max() < .020 and displacement < .025 and events.get("empty") is not None
                and np.all((width <= close) & (distance >= .10))):
            label = "empty_at_handoff"
        elif stable and lift.max() < LIFT_M and np.all(lift[-WINDOW:] >= .020):
            label = "underlift"
    return dict(label=label, excluded=None if label else reason, measurements=measurements)


def observation(states, flight):
    """Sensor-history-only probe. No task IDs, scene truth, labels, paths or future plan."""
    history = []
    for i in range(HANDOFF-HZ, HANDOFF+1, HZ//10):
        a, b = states[i], flight[i]
        history.append(dict(ago_s=(HANDOFF-i)/HZ, base_xyz_xyzw=b[2:9].tolist(),
                            arm_rad=b[9:12].tolist(), tcp_xyz_xyzw=a[8:15].tolist(),
                            finger_m=a[15:17].tolist(),
                            previous_ref_xyz_yaw_finger=flight[i-1, 16:21].tolist()))
    return dict(next_planned_skill="transport", history=history)


def _prefix(folder, case, flight):
    """Rebuild original references including settle. Never reset to a recorded pose."""
    home = np.asarray(case["base_init_m"])
    view = _read(folder/"viewpoint.json")["plan"] if (folder/"viewpoint.json").exists() else None
    t, _, targets, v, yaw, grip = delivery.trajectory(
        X650Model("tilt"), home, ARM, _read(folder/"grasp.json"), case["destination"], view=view)
    refs = np.column_stack((t, targets, v, yaw, np.broadcast_to(ARM, targets.shape), grip))[:HANDOFF]
    check_l1._timeline("pre-handoff references", refs[:, [1, 2, 3, 7, 11]], flight[:HANDOFF, 16:21])
    settle = np.column_stack((np.arange(-HZ, 0)/HZ,
                              np.tile(np.r_[home, np.zeros(3), 0., ARM, l1.OPEN], (HZ, 1))))
    return np.vstack((settle, refs))


def extract(folder):
    """Verify the entire archive before considering a handoff. Fail closed on corruption."""
    folder = Path(folder).resolve()
    verified = check_l1.check_episode(folder)
    case = _read(folder/"case.json")
    scene_name = case["scene"]+".json"
    scene = _read(folder/scene_name)
    config = {k: verified[k] for k in SETTINGS}
    config["ros"] = "ros_reference_ticks" in verified
    files = ("case.json", scene_name, "result.json", "states.csv", "flight.csv", "grasp.json",
             "settle.json", "wrist.npz", "wrist_initial.npz", "viewpoint.json")
    row = dict(source=str(folder), job=case["job"], seed=case["seed"], settings=config,
               scene_key=_signature([case, scene]), setup_key=_signature([case, scene, config]),
               sha256={k: digest(folder/k) for k in files if (folder/k).is_file()},
               label=None, physical_start_verified=False, scored=False)
    if verified["outcome"] == "no_grasp":
        # This also excludes a camera move followed by another search rejection.
        return dict(row, excluded="no_grasp"), None, None
    states, flight = (np.loadtxt(folder/name, delimiter=",", skiprows=1, max_rows=HANDOFF+1)
                      for name in ("states.csv", "flight.csv"))
    result = _read(folder/"result.json")
    row.update(screen(states, flight, scene["anchors"][case["target"]], case["axis"],
                      grasp=verified["stages"]["grasp"], eligible=result["eligible_starts"]["transport"]))
    if not row["label"]:
        return row, None, None
    refs = _prefix(folder, case, flight)
    # Retain the full scored half-second and its preceding command history privately.
    witness = dict(references=refs, states=states[-WINDOW:], robot=flight[-WINDOW:, :16])
    row["reference_sha256"] = sha256(refs.astype("<f8").tobytes()).hexdigest()
    return row, observation(states, flight), witness


def analyze(roots, *, export=None):
    roots = list(roots)
    if not roots:
        raise ValueError("Expected at least one L1 recording")
    rows, outputs, seen = [], [], set()
    for root in roots:
        for folder in stage_trace._paths(root, None).values():
            row, packet, witness = extract(folder)
            key = (row["scene_key"], row["sha256"].get("states.csv", row["sha256"]["result.json"]),
                   row["sha256"].get("flight.csv"))
            if key in seen:
                raise ValueError(f"Duplicate recording: {folder}")
            seen.add(key)
            rows.append(row)
            if packet is not None:
                outputs.append((row, packet, witness))
    normal = {r["setup_key"] for r in rows if r["label"] == "normal"}
    report = dict(mode="private_offline_x650_l1_candidates", hz=HZ, handoff_tick=HANDOFF,
                  reference_columns=ros_i1.HEADER.split(","), settle_ticks=HZ, window_samples=WINDOW,
                  physical_replay_performed=False, policy_called=False, verified_starts=0,
                  episodes=len(rows), candidates=dict(Counter(r["label"] for r in rows if r["label"])),
                  exclusions=dict(Counter(r["excluded"] for r in rows if r["excluded"])),
                  deviations_with_same_setup_normal=sum(
                      r["label"] in ("underlift", "empty_at_handoff") and r["setup_key"] in normal
                      for r in rows), records=rows)
    if export is not None:
        root = Path(export)
        root.mkdir(parents=True, exist_ok=False, mode=0o700)
        private, public = root/"operator", root/"observations"
        private.mkdir(mode=0o700)
        public.mkdir(mode=0o700)
        secrets.SystemRandom().shuffle(outputs)
        for row, packet, witness in outputs:
            name = secrets.token_hex(16)
            row["item"] = name
            np.savez_compressed(private/(name+".npz"), **witness)
            path = public/(name+".json")
            path.write_text(json.dumps(packet, allow_nan=False))
            row.update(witness_sha256=digest(private/(name+".npz")), observation_sha256=digest(path))
        (private/"manifest.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--export", type=Path, help="New private directory for replay references and probes")
    print(json.dumps(analyze(**vars(parser.parse_args(argv))), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
