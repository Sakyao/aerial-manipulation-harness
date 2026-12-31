"""H2 verification. Recompute both policies, physical judge and within-policy matches."""
from collections import Counter
import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..unified import stages
from . import arc_ocp, check_l1, compare_carry as carry, control_replay, delivery, l1, l1_diagnostics
from . import hold_audit, feedback_observation, stage_trace, workcell
from .cross_study import PROTOCOL, UPSTREAM, CARRY, HANDOFF, CENTER_POLICY, center_grasp, schedule, load
from .delivery import ARM, HZ, TICKS, PHASES
from .model import X650Model

_match = check_l1._match
_timeline = check_l1._timeline
STATES = "t,x,y,z,qx,qy,qz,qw,tcp_x,tcp_y,tcp_z,tcp_qx,tcp_qy,tcp_qz,tcp_qw,left,right"
FLIGHT = ("t,phase,base_x,base_y,base_z,qx,qy,qz,qw,j1,j2,j3,tilt0,tilt1,tilt2,tilt3,"
          "ref_x,ref_y,ref_z,ref_yaw,ref_grip,skid_z,thrust0,thrust1,thrust2,thrust3,fz,mx,my")


def _expert(path, case, scene, result, a, b, video):
    """Privileged selection is explicitly separate from the Geometry Search verifier."""
    model = X650Model("tilt")
    native = workcell.make_case(case["seed"], case["job"])
    home = l1.start_position(model, native, scene)
    _match("case", case, dict(native, arm_init_deg=np.rad2deg(ARM), base_init_m=home,
           platform="x650_tilt", reset_link="gripper_tcp_link", finger_init_m=l1.OPEN))
    _match("scene", scene, dict(seed=case["seed"], receiver=case["receiver"], destination=case["destination"]))
    initial = check_l1._settle(path, case, scene, result)
    _timeline("pre-action pose", a[0, 1:8], initial)
    if (path/"viewpoint.json").exists() or (path/"wrist_initial.npz").exists():
        raise ValueError("Unexpected extra exposure for known-center policy")
    check_l1._check_wrist_pose("initial", model, check_l1._wrist(path/"wrist.npz"), b[0, 2:12])
    grasp = center_grasp(case, scene, initial)
    _match("expert proposal", load(path/"grasp.json"), grasp)
    check_l1._check_tcp(model, a, b)
    check_l1._nmpc(path, "arc_nmpc", result, TICKS)
    phases = np.asarray(PHASES)[np.searchsorted(delivery.BOUNDS, np.arange(TICKS)/HZ, side="right")].tolist()
    score = workcell.score(case, scene, a, phases, expected_ticks=TICKS)
    if case["job"] == "I1":
        score["audit"] = workcell.audit(case, scene, a, phases)
    else:
        score["diagnostics"] = l1_diagnostics.metrics(case, scene, a, phases)
    _match("expert result", result, dict(score, ticks=TICKS, seconds=TICKS/HZ, observation_count=1,
           phase_start_s=dict(zip(PHASES,(0.,*delivery.BOUNDS))), surface_profile="known_geometry",
           perception="privileged_settled_pose_and_authored_axis", viewpoint_mode="single",
           method="center_expert", observation_policy=CENTER_POLICY,
           video_frames=TICKS*delivery.FPS//HZ if video else 0, video_fps=delivery.FPS if video else None,
           min_skid_z_m=float(b[:, 21].min()),
           max_stock_step_m=float(np.linalg.norm(np.diff(a[:, 1:4], axis=0), axis=1).max())))
    if video:
        check_l1._video(path, TICKS)


def _check_warm(path, row):
    """Only logged primal, observer and pre-command measurements. Not full PhysX/RTI state."""
    with np.load(path/"handoff.npz", allow_pickle=False) as raw:
        warm = dict(raw)
    u = (arc_ocp.N+1)*arc_ocp.NX
    sizes = dict(tick=(), primal=(u+arc_ocp.N*arc_ocp.NU,), bias=(3,), observer=(8,),
                 finger=(), stock=(7,), tcp=(7,))
    if set(warm) != set(sizes) or any(warm[k].shape != shape or not np.isfinite(warm[k]).all()
                                       for k, shape in sizes.items()) or warm["tick"] != HANDOFF:
        raise ValueError("Invalid pre-command state")
    k = HANDOFF-1
    inputs = row["inputs"][k]
    alloc = row["allocation"][k]
    _timeline("prior NMPC wrench", warm["primal"][u:u+6], alloc[:6], 1.e-9)
    _timeline("observer bias", warm["bias"], row["flight"][k, 26:], 1.e-9)
    (p, r, v, w, q, fingers, tilt), *_ = control_replay.unpack(inputs)
    _, com, _ = X650Model("tilt").inertial(q, np.mean(fingers), tilt)
    _timeline("observer vertical speed", warm["observer"][:1], (v+r @ np.cross(w, com))[2:], 1.e-9)
    _timeline("observer omega", warm["observer"][1:4], inputs[15:18], 1.e-9)
    _timeline("observer wrench", warm["observer"][4:], np.r_[inputs[9:12] @ alloc[-6:-3], alloc[-3:]], 1.e-9)
    _timeline("last finger target", warm["finger"], np.array(0.), 1.e-9)
    _timeline("handoff stock", warm["stock"], row["states"][HANDOFF, 1:8])
    _timeline("handoff TCP", warm["tcp"], row["states"][HANDOFF, 8:15])
    return warm


def _window(row):
    """Exactly 13 measured states ending at the last pick sample, before the first carry."""
    sl = slice(HANDOFF-13, HANDOFF)
    a, b = row["states"][sl], row["flight"][sl]
    return dict(base_m=b[:,2:5], base_quat=b[:,[8,5,6,7]], arm_rad=b[:,9:12],
                tool_pose=a[:,[8,9,10,14,11,12,13]], jaw_m=a[:,15:].sum(axis=1),
                object_m=row["object"][sl], object_quat=a[:,[7,4,5,6]])


def _placement(center, destination, events):
    """Use the actual receiver XY. Arriving above the tray has no target rest height."""
    def measurement(index):
        if index is None:
            return None
        xy = (center[index,:2]-destination[:2])*1000.
        return dict(tick=index, error_xy_mm=xy.tolist(), radius_mm=float(np.linalg.norm(xy)),
                    height_over_support_mm=float((center[index,2]-destination[2])*1000.))
    return dict(carry_end=measurement(round(delivery.BOUNDS[1]*HZ)-1),
                arrived=measurement(events.get("place_handoff")),
                stable=measurement(events.get("place_confirmed")),
                retreat_stable=measurement(events.get("retreat_confirmed")),
                final=measurement(TICKS-1))


def _physical(row, case, scene, result):
    a, b = row["states"], row["flight"]
    # The state at tick 2100 is observed before its command. It only closes pick for the judge.
    cutoff = HANDOFF+1
    prefix = workcell.score(case, scene, a[:cutoff], ["pick"]*HANDOFF+["carry"])
    eligible = prefix["eligible_starts"]["transport"]
    _match("first hold", result, dict(eligible_starts=dict(transport=eligible),
                                     stages=dict(grasp=prefix["stages"]["grasp"])))
    phases = np.asarray(PHASES)[b[:,1].astype(int)]
    events, starts = stage_trace._judged_events(case, scene, a, phases.tolist(), result)
    if events.get("transport_handoff") != (HANDOFF-1 if eligible else None):
        raise ValueError("Prefix eligibility disagrees with the full stage trace")
    motion = hold_audit.audit(a, b, phases, anchor=scene["anchors"][case["target"]], axis=case["axis"])
    window = _window(row)
    snap = stage_trace.snapshot(HANDOFF-1, a, b, scene, case["target"])
    r = Rotation.from_quat(a[HANDOFF-1,4:8])*Rotation.from_quat(a[0,4:8]).inv()
    snap["tilt_from_settled_rad"] = float(np.arccos(np.clip(r.as_matrix()[2,2], -1., 1.)))
    snap.update(tilt_rad=b[HANDOFF-1,12:16].tolist(), base_omega_rad_s=row["inputs"][HANDOFF-1,15:18].tolist(),
                object_speed_m_s=float(np.linalg.norm(np.diff(window["object_m"],axis=0)[-1])*HZ))
    verdict = dict(result, audit_passed=result.get("audit",{}).get("audit_passed"))
    evidence = dict(eligible=eligible, grasp=prefix["stages"]["grasp"], at_pick_end=snap,
                    hold_evidence=motion["status"], dropped=result["dropped_in_transit"],
                    conflicts=hold_audit.conflicts(verdict, motion), event_ticks=events,
                    open_gap_ticks=motion["measurements"]["open_limit_ticks"],
                    placement=_placement(row["object"], case["destination"], events))
    row["events"] = {"transport_handoff":snap} if eligible else {}
    row["segments"] = stage_trace.segments(starts, events, TICKS)
    evidence["relative_drift"] = carry._drift(row)
    return evidence


def _episode(path, item, video):
    case, result = load(path/"case.json"), load(path/"result.json")
    scene = load(path/(case["scene"]+".json"))
    expert = item["upstream"] == "center"
    if (path/"failure.txt").exists() or "ros_reference_ticks" in result:
        raise ValueError("Missing direct physical flight")
    _match("case", case, dict(job=item["job"], seed=item["seed"]))
    _match("frozen settings", result, dict(job=item["job"], seed=item["seed"], controller="arc_nmpc",
           carry_offset_m=CARRY[item["carry"]], fast_control=True, engine="isaac_lab_physx", platform="x650_tilt",
           device="cpu", finger_slew_from="reference", compensation_limit_n=6., retries=0, hz=HZ,
           nmpc=dict(interface="native", solver="acados", algorithm="SQP_RTI", qp="PARTIAL_CONDENSING_HPIPM",
                     horizon_steps=arc_ocp.N, horizon_s=arc_ocp.TF)))
    if not expert:
        _match("visual settings", result, dict(observation_policy=feedback_observation.POLICY, viewpoint_mode="on_rejection"))
        check_l1.check_episode(path, video=True)
    n = result.get("ticks", 0)
    if ((path/"overview.mp4").is_file() != bool(video and n)
            or (path/"video_ticks.csv").is_file() != bool(video and n)):
        raise ValueError("Video treatment differs across study cells")
    frames = carry._camera(path, dict(viewpoint_tick=delivery.VIEW_TICK if (path/"viewpoint.json").exists() else None))
    with np.load(path/"control_inputs.npz", allow_pickle=False) as src:
        inputs = src["data"]
    if inputs.shape != (HZ+n, 38) or not np.isfinite(inputs).all():
        raise ValueError("Invalid measured controller inputs")
    _timeline("settling", inputs[:HZ,27:], np.tile(np.r_[case["base_init_m"],0.,ARM,l1.OPEN,np.zeros(3)], (HZ,1)))
    mass = result["object_mass_kg"]
    if not isinstance(mass, (float,int)) or not 0 < mass < np.inf:
        raise ValueError("Missing physical object mass")
    row = dict(frames=frames, mass=mass, reset=inputs[:HZ], settle=load(path/"settle.json"),
               case=case, scene=scene, verified=result)
    evidence = dict(upstream=item["upstream"], carry=item["carry"], file=item["directory"],
                    success=result["success"], outcome=result["outcome"], stages=result["stages"],
                    eligible=False, grasp=False, exposures=len(frames), conflicts=[])
    row["record"] = evidence
    if result["outcome"] == "no_grasp":
        if expert or (path/"handoff.npz").exists():
            raise ValueError("Unexpected handoff after refusal")
        evidence["refusal"] = result["detail"]
        return row
    if n != TICKS:
        raise ValueError("Expected a complete 42 s flight")
    a = check_l1._csv(path/"states.csv", STATES)
    b = check_l1._csv(path/"flight.csv", FLIGHT)
    if expert:
        _expert(path, case, scene, result, a, b, video)
    control_replay.validate_trace(path, inputs, TICKS)
    view = load(path/"viewpoint.json")["plan"] if (path/"viewpoint.json").is_file() else None
    grasp = load(path/"grasp.json")
    evidence["planned_grasp"] = dict(center_m=grasp["center"], yaw_rad=grasp["yaw"])
    t, phase, position, velocity, yaw, finger = delivery.trajectory(
        X650Model("tilt"), np.array(case["base_init_m"]), ARM, grasp, case["destination"], view=view,
        carry_offset_m=CARRY[item["carry"]])
    _timeline("recorded references", np.c_[b[:,:2],b[:,16:21]], np.c_[t,phase,position,yaw,finger], 1.e-9)
    _timeline("actual feedforward velocity", inputs[HZ:,35:38], velocity, 1.e-9)
    if np.any(np.abs(b[:,26:]) > np.array([6.,3.,3.])+1.e-8):
        raise ValueError("Unfrozen disturbance limits")
    center = a[:,1:4]+Rotation.from_quat(a[:,4:8]).apply(scene["anchors"][case["target"]])
    row.update(states=a, flight=b, inputs=inputs[HZ:], object=center, velocity=velocity,
               allocation=check_l1._csv(path/"allocation.csv", carry.ALLOC, HZ+TICKS)[HZ:])
    row["warm"] = _check_warm(path, row)
    evidence.update(_physical(row,case,scene,result))
    return row


def _peaks(row):
    """Finite differences of the measured landmark may include contact impulses."""
    ids = row["flight"][:,1] == 1
    result = {}
    for label,speed in (("reference",row["velocity"]), ("object",np.gradient(row["object"], 1./HZ, axis=0))):
        accel = np.gradient(speed, 1./HZ, axis=0)
        result[label+"_peak_m_s"] = float(np.linalg.norm(speed[ids],axis=1).max())
        result[label+"_peak_m_s2"] = float(np.linalg.norm(accel[ids],axis=1).max())
    return result


def _pair(first, second):
    if not all(row["record"]["eligible"] for row in (first,second)):
        return dict(matched=False, reason="no_common_transport_start")
    prefix = carry._prefix(first,second)
    motion = carry._motion(first,second)
    window = stages.compare(_window(first), _window(second))
    camera = carry._compare_frames(first["frames"], second["frames"])
    # A previous measurement stream fed to two controllers can match the prefix
    # perfectly but never demonstrates two physical continuations. Do not impose
    # an effect threshold on the object, which can legitimately have been lost.
    post = slice(carry.START+1, round(delivery.BOUNDS[1]*HZ))
    plant_response = not np.array_equal(first["flight"][post,2:16],second["flight"][post,2:16])
    same_warm = all(np.array_equal(first["warm"][k],second["warm"][k]) for k in first["warm"])
    commands = motion["command_error"]
    measured = dict(standard=_peaks(first), bend=_peaks(second))
    measured["bend_minus_standard"] = {k:v-measured["standard"][k] for k,v in measured["bend"].items()}
    passed = (prefix["status"] == "exact_logged" and prefix["state_at_start"]["exact"] and window["passed"]
              and same_warm and plant_response and camera["policy_inputs_exact"] and commands["max_abs"] <= carry.ATOL
              and commands["velocity_max_abs_m_s"] <= carry.ATOL
              and abs(motion["reference"]["midpoint_change_mm"]-80.) <= .001)
    return dict(matched=bool(passed), reason=None if passed else "prefix_or_motion_mismatch",
                prefix=prefix, measured_window=window, same_logged_warm_state=same_warm,
                motion=motion, speeds=measured, camera=camera, plant_traces_differ=plant_response)


def _contrast(first, second):
    """Signed feedback minus expert metrics, with no imputation for unreachable events."""
    left,right = first["record"],second["record"]
    result = dict(handoff=stage_trace.delta(left["at_pick_end"],right["at_pick_end"]),
                  delivery_delta=int(left["success"])-int(right["success"]),
                  max_drift_delta_mm=left["relative_drift"]["max_mm"]-right["relative_drift"]["max_mm"])
    for name in ("carry_end","arrived","stable","retreat_stable","final"):
        a,b = left["placement"][name], right["placement"][name]
        result[name+"_radius_delta_mm"] = a["radius_mm"]-b["radius_mm"] if a and b else None
    return result


def _group(job, seed, cells):
    rows = list(cells.values())
    group = dict(job=job,seed=seed,complete=len(rows)==4,matched=False,
                 cells={u+"-"+c:r["record"] for (u,c),r in cells.items()}, pairs={})
    if rows:
        base = rows[0]
        for peer in rows[1:]:
            if (any(base[k] != peer[k] for k in ("case","scene","mass"))
                    or not np.array_equal(base["frames"][0]["K"],peer["frames"][0]["K"])):
                raise ValueError("Mismatch in scene, mass or camera calibration")
        group["same_reset"] = all(base["settle"]==r["settle"] and np.array_equal(base["reset"],r["reset"])
                                  for r in rows)
    for u in UPSTREAM:
        if (u,"standard") in cells and (u,"bend") in cells:
            group["pairs"][u] = _pair(cells[u,"standard"],cells[u,"bend"])
    if group["complete"]:
        group["matched"] = group["same_reset"] and all(m["matched"] for m in group["pairs"].values())
        if group["matched"]:
            group["between_upstream"] = {c:_contrast(cells["feedback",c], cells["center",c]) for c in CARRY}
        elif not all(r["record"]["eligible"] for r in rows):
            group["excluded"] = "upstream_failed"
        elif not group["same_reset"]:
            group["excluded"] = "reset_mismatch"
        else:
            group["excluded"] = "prefix_or_motion_mismatch"
    else:
        group["excluded"] = "incomplete"
    return group


def summarize(groups):
    """Main paired contrasts only on complete common handoffs. All valid starts are separate."""
    matched = [row["cells"] for row in groups if row["matched"]]
    def rate(value,n):
        return value/n if n else None
    all_starts, conditional = {}, {}
    for u,c in itertools.product(UPSTREAM,CARRY):
        key = u+"-"+c
        rows = [g["cells"][key] for g in groups if key in g["cells"]]
        n = len(rows)
        grasps = sum(r["grasp"] for r in rows)
        complete = sum(r["success"] for r in rows)
        all_starts[key] = dict(n=n, grasps=grasps, GSR=rate(grasps,n), successful=complete, TSR=rate(complete,n),
                               transport_eligible=sum(r["eligible"] for r in rows),
                               conflicts=sum(bool(r["conflicts"]) for r in rows),
                               outcomes=dict(Counter(r["outcome"] for r in rows)))
        passed = sum(group[key]["success"] for group in matched)
        conditional[key] = dict(n=len(matched), successful=passed, delivery_rate=rate(passed,len(matched)))
    def contrast(carry_name):
        difference = sum(int(g["feedback-"+carry_name]["success"])-int(g["center-"+carry_name]["success"])
                         for g in matched)
        return rate(difference,len(matched))
    standard, bend = contrast("standard"), contrast("bend")
    by_upstream = {}
    for u in UPSTREAM:
        pairs = [r["pairs"][u] for r in groups if r["matched"]]
        by_upstream[u] = dict(
            midpoint_object_change_mm=carry._range([p["motion"]["object"]["midpoint_change_mm"] for p in pairs]),
            midpoint_tcp_change_mm=carry._range([p["motion"]["tcp"]["midpoint_change_mm"] for p in pairs]))
    process = {}
    for c in CARRY:
        diffs = [r["between_upstream"][c] for r in groups if r["matched"]]
        process[c] = dict(feedback_only=sum(row["delivery_delta"]==1 for row in diffs),
                          center_only=sum(row["delivery_delta"]==-1 for row in diffs),
                          object_in_tcp_distance_mm=carry._range([r["handoff"]["object_in_tcp_mm"] for r in diffs]))
        for k in ("max_drift_delta_mm","carry_end_radius_delta_mm","arrived_radius_delta_mm",
                  "stable_radius_delta_mm","retreat_stable_radius_delta_mm","final_radius_delta_mm"):
            process[c][k] = carry._range([r[k] for r in diffs if r[k] is not None])
    return dict(planned=len(groups), complete=sum(g["complete"] for g in groups), matched=len(matched),
                excluded=dict(Counter(g["excluded"] for g in groups if not g["matched"])),
                matched_bend_minus_standard=by_upstream, matched_feedback_minus_center=process,
                all_starts=all_starts, conditional=conditional, feedback_minus_center_standard=standard,
                feedback_minus_center_bend=bend, interaction=bend-standard if matched else None)


def verify(root, *, partial=False):
    root = Path(root)
    plan = load(root/"schedule.json")
    jobs, seeds = plan["jobs"], plan["seeds"]
    items = schedule(jobs, seeds)
    if (plan["protocol"] != PROTOCOL or plan["items"] != items or plan["hz"] != HZ
            or plan["handoff_tick"] != HANDOFF or plan["observation_policy"] != feedback_observation.POLICY
            or type(plan["video"]) is not bool):
        raise ValueError("Unrecognized or incomplete H2 schedule")
    schedule_hash = stages.digest(root/"schedule.json")
    results, missing, pids = [], [], set()
    for job,seed in itertools.product(jobs,seeds):
        cells = {}
        for i,item in enumerate(items):
            if (item["job"],item["seed"]) != (job,seed):
                continue
            path = root/item["directory"]
            if not (path/"cross.json").exists() and partial:
                missing.append(item["directory"])
                continue
            receipt = load(path/"cross.json")
            files = {f.name:stages.digest(f) for f in path.iterdir() if f.is_file() and f.name != "cross.json"
                     and f.suffix in (".npz",".csv",".json",".mp4")}
            if (receipt["index"] != i or receipt["item"] != item or receipt["files"] != files
                    or receipt["schedule_sha256"] != schedule_hash or receipt["pid"] in pids):
                raise ValueError("Inconsistent H2 run, schedule or archive checksum")
            pids.add(receipt["pid"])
            row = _episode(path,item,plan["video"])
            row["record"]["receipt_sha256"] = stages.digest(path/"cross.json")
            cells[item["upstream"],item["carry"]] = row
        results.append(_group(job,seed,cells))
    return dict(protocol=PROTOCOL, complete=not missing, missing=missing, schedule_sha256=schedule_hash,
                verifier_sha256=stages.digest(Path(__file__)),
                groups=results, summary={job:summarize([r for r in results if r["job"] == job]) for job in jobs})
