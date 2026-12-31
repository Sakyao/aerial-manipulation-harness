"""Audit FA-Hexa V5 recovery records and exercise the protocol without a simulator.

The built-in kinematic fixture deliberately uses no physics, VLM, or network.
Its assertions test the evaluator. It never contributes rows to archive metrics.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from ambench_harness import unified
from ambench_harness.recovery import PROTOCOL, agent, cli, skills
from ambench_harness.recovery.cases import Cycle, Scenario, read, revision, trace
from ambench_harness.recovery.metrics import summarize
from ambench_harness.recovery.trial import RecoveryTrial
from ambench_harness.unified import HZ, missions, stages

Q = np.array([1., 0., 0., 0.])
TIP = np.array([.18, 0., 0.])
PRIVATE = "PRIVATE_FIELD_MUST_NOT_CROSS"
PAIRS = (("after_pick", "missed_pick"), ("after_transport", "off_target"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def _source(root):
    """Kinematic unit-test work order. The arm starts over a 4 cm cube."""
    case, = unified.build_cases(dict(mission="work_order", jobs=["K1"], seeds=[1]))
    target = case["target"]
    start = np.array([-.51, -.52, .952])
    scene = dict(objects={target: start.tolist()}, sizes={target: [.04]*3}, rotations={target: Q.tolist()},
                 anchors={target: [0.]*3}, receiver=case["receiver"], destination=case["destination"])
    folder = root/case["id"]/"geometry"
    folder.mkdir(parents=True)
    save(root/"manifest.json", dict(benchmark="unified", platform="fa_hexa", controller="mpc",
         methods=["geometry"], cases=[case], physics_hz=HZ, grasp_mpc_hz=HZ,
         stage_eval=dict(stages=list(stages.STAGES), grasp_retries=0),
         task_catalogue=unified.fingerprint(), success_protocol=missions.PROTOCOL,
         run_type="single_attempt", room=dict(scenes={case["scene"]: scene}, sources={})))
    phases = dict(pick=0, carry=240, lower=720, open=780, retreat=880, finished=1080)
    k = np.arange(phases["finished"]+1)
    path = np.tile(start, (len(k), 1))
    path[:, 2] += np.interp(k, [50, 125, 720, 770, 880, 975], [0., .14, .14, 0., 0., .16])
    path[:, 1] += np.interp(k, [245, 670], [0., 1.05])
    quat = np.tile(Q, (len(k), 1))
    command = np.c_[path-TIP, quat, np.where((k >= 35) & (k < 780), -1., 1.)]
    # Observation at tick k follows the command at k-1.
    prior = command[np.maximum(k-1, 0)]
    point = prior[:, :3] + TIP
    point[781:] = point[780]
    np.savez(folder/"trajectory.npz", time_s=k/HZ, object_m=point, tool_pose=prior[:, :7],
             jaw_m=np.where(prior[:, -1] < 0, .04, .09), command=command, object_quat=quat,
             base_m=np.zeros((len(k), 3)), base_quat=quat, arm_rad=np.zeros((len(k), 4)))
    save(folder/"grasp.json", dict(target=target, case_id=case["id"], method="geometry",
         protocol=missions.PROTOCOL, returncode=0, success=True,
         eligible_starts=dict.fromkeys(stages.STAGES[1:], True),
         trajectory_sha256=stages.digest(folder/"trajectory.npz"),
         phase_events=[dict(phase=phase, time_s=tick/HZ) for phase, tick in phases.items()]))


def _exercise(source, out, kind, policy, peer=None, *, empty_gap=.002):
    """Drive the real evaluator with deterministic synthetic proprioception.

    The fixture sees only the last command when deciding attachment. It cannot
    inspect the intended disturbance, policy or diagnosis to force a verdict.
    """
    spec = dict(source=str(source), kind=kind)
    s = Scenario(**spec)
    folder = cli.worker_folder(out)
    folder.mkdir(parents=True)
    opts = dict(scenario=spec, key=s.key, agent=policy, verify_start=peer)
    request = cli.request_for(s, opts, out, False)
    trial = RecoveryTrial(request)
    save(folder/"request.json", request)
    trial.start_task({}, s.scene)
    trial.adapter = SimpleNamespace(gripper=SimpleNamespace(open_width=.09, closed_width=.002, tip_offset=TIP))
    robot = dict(base_pos=np.zeros(3), base_quat_wxyz=Q, arm_joint_pos=np.zeros(4), object_m=PRIVATE)
    camera = dict(rgb=np.zeros((8, 8, 3), np.uint8), depth_m=np.ones((8, 8)), intrinsics=np.eye(3),
                  position_m=np.zeros(3), optical_quat_wxyz=Q, mask=PRIVATE, ground_truth=PRIVATE)
    cmd = s.prefix[0]
    obj = s.cycles[0].data["object_m"][0].copy()
    held = False
    for k in range(s.handoff+s.budget+1):
        tool = cmd[:7].copy()
        tip = tool[:3]+TIP
        held = cmd[-1] < 0 and (held or np.linalg.norm(obj-tip) < .015)
        if held:
            obj = tip
        width = .04 if held else empty_gap if cmd[-1] < 0 else .09
        robot["gripper_finger_m"] = width/2
        obs = dict(time_s=k/HZ, robot=robot, cameras=dict(wrist=camera), outcome=PRIVATE)
        cmd = trial.update(obs, None, lambda _: (obj, Q), cmd, tool[:3], tool[3:])
        trial.log_tick(k/HZ, SimpleNamespace(pose=tool, jaw_width=width), robot["base_pos"],
                       cmd, robot["arm_joint_pos"], Q)
        if trial.done:
            break
    row = trial.report("time_limit")
    save(folder/"result.json", dict(grasp_trial=row))
    save(out/"manifest.json", dict(s.describe(), agent=policy, agent_id=policy))
    save(out/"score.json", dict(row, agent_id=policy))
    return row


def check_packet(packet, prior):
    """Enforce exact nested allowlists at both public boundaries, without inference."""
    require(set(packet) == {"instruction", "next_planned_skill", "planned_ee_wxyz", "remaining_s",
                            "target_number", "target_count", "wrist", "robot", "history", "prior_actions",
                            "skills", "diagnoses"}, "Unexpected public fields")
    require(set(packet["robot"]) == {"base_pos", "base_quat_wxyz", "arm_joint_pos"}
            and set(packet["wrist"]) == {"rgb_png", "depth_mm_png", "intrinsics", "position_m",
                                         "optical_quat_wxyz"}, "Unexpected sensor fields")
    require(0 < len(packet["history"]) <= 11 and all(
        set(h) == {"ago_s", "tool_wxyz", "jaw_m", "command"} and 0 <= h["ago_s"] <= 1.
        for h in packet["history"]), "Unexpected history fields")
    require(packet["prior_actions"] == prior and packet["skills"] == list(skills.SKILLS)
            and packet["diagnoses"] == list(skills.DIAGNOSES), "Changed history or action vocabulary")
    require(PRIVATE not in json.dumps(packet, allow_nan=False), "Leaked private sentinel")

    class ProbeComplete(Exception):
        pass

    class Capture:
        def decide(self, context, images, purpose):
            require(set(context) == set(packet) | {"tools", "view", "wrist_depth_mm_4x4", "objective"}
                    and set(context["wrist"]) == {"intrinsics", "position_m", "optical_quat_wxyz"}
                    and images == {"wrist": packet["wrist"]["rgb_png"]} and purpose == "recovery"
                    and PRIVATE not in json.dumps(context, allow_nan=False), "Unexpected model input")
            raise ProbeComplete  # deliberately return no policy action

    try:
        agent.vision_action(Capture(), packet)
    except ProbeComplete:
        return
    raise ValueError("Vision adapter did not reach the input probe")


def public_plan(packet):
    """Matched first observations may differ only in measured sensor feedback."""
    return {k: v for k, v in packet.items() if k not in ("history", "robot", "wrist")}


def inspect_episode(root):
    """Check the simulator copy and trajectory even for excluded prepare records."""
    row = read(root/"score.json")
    folder = cli.worker_folder(root)
    manifest = read(root/"manifest.json")
    require(row == dict(read(folder/"result.json")["grasp_trial"], agent_id=manifest["agent_id"])
            and row["protocol"] == PROTOCOL and row["physics_hz"] == HZ,
            "Inconsistent recovery result")
    data = trace(folder/"trajectory.npz", row["trajectory_sha256"])
    prior = []

    def check_view(name, tick):
        packet = read(folder/name)
        check_packet(packet, prior)
        require(row["prefix_ticks"] <= tick < len(data["time_s"])
                and packet["remaining_s"] == (row["prefix_ticks"]+row["budget_ticks"]-tick)/HZ,
                "Unmatched decision clock")
        for field, key in (("base_pos", "base_m"), ("base_quat_wxyz", "base_quat"),
                           ("arm_joint_pos", "arm_rad")):
            require(np.array_equal(packet["robot"][field], data[key][tick]), "Unmatched robot observation")
        for h in packet["history"]:
            k = tick-round(h["ago_s"]*HZ)
            require(0 <= k <= tick and np.array_equal(h["tool_wxyz"], data["tool_pose"][k])
                    and h["jaw_m"] == data["jaw_m"][k]
                    and (k == 0 or np.array_equal(h["command"], data["command"][k-1])),
                    "History contains an unobserved state or command")

    for i, decision in enumerate(row["decisions"]):
        name = f"view_{i:02}.json"
        require(decision["observation"] == name, "Unexpected decision order")
        check_view(name, decision["tick"])
        prior.append(skills.validate(decision["action"]))
    require(row["scored"] == (row["physical_start_verified"] and row["agent"] != "prepare"),
            "Incorrect trial eligibility")
    if not row["scored"]:
        require(row["success"] is None and not prior, "Unscored record contains results or actions")
    # A verified prepare and an invalid response can both leave an unanswered observation.
    views = sorted(folder.glob("view_*.json"))
    unanswered = row["outcome"] in ("start_verified", "invalid_agent_response")
    require(len(views) == len(prior)+int(unanswered), "Missing or unaccounted public observations")
    if unanswered:
        check_view(f"view_{len(prior):02}.json", len(data["time_s"])-1)
    if row["success"]:
        require(row["outcome"] == "mission_complete" and len(row["cycles"]) == row["targets"]
                and all(c["success"] and all(c["stages"].values()) for c in row["cycles"]),
                "Incomplete multi-target delivery")
    peer_checked = bool(row["verified_against_peer"] and row["checks"].get("peer", {}).get("passed"))
    if row["scored"] and row["verified_against_peer"]:
        require(peer_checked, "Scored without passing requested handoff comparison")
    tick = row["prefix_ticks"]
    reached = tick < len(data["time_s"])
    return dict(case=row["case"], kind=row["kind"], agent=row["agent_id"], outcome=row["outcome"],
                current_revision=row["revision"] == revision(), verified=row["physical_start_verified"],
                scored=row["scored"], peer_checked=peer_checked,
                samples=len(data["time_s"]), actions=len(prior),
                handoff_jaw_mm=float(data["jaw_m"][tick]*1000) if reached else None,
                handoff_displacement_mm=float(np.linalg.norm(
                    data["object_m"][tick]-data["object_m"][0])*1000) if reached else None)


def scheduled_runs(suites):
    """A paired comparison needs every scheduled item, including failed and invalid attempts."""
    seen, keys, runs, plans = set(), None, [], {}
    for suite in suites:
        schedule = read(suite/"schedule.json")
        paths = [suite/f"item_{i:04}" for i in range(len(schedule))]
        require(schedule and len(set(schedule)) == len(schedule)
                and set(suite.glob("item_*")) == set(paths), "Incomplete or duplicated schedule")
        require(keys is None or keys == set(schedule), "Different scheduled starts")
        keys = set(schedule)
        rows = [read(p/"score.json") for p in paths]
        require([r["key"] for r in rows] == schedule, "Wrong item order")
        name = rows[0]["agent_id"]
        require(name not in seen and all(r["agent_id"] == name and r["agent"] != "prepare"
                and r["verified_against_peer"] for r in rows), "Expected one distinct agent with prepared starts")
        seen.add(name)
        normal = {r["pair"] for r in rows if r["ground_truth"] == "normal"}
        require(normal == {r["pair"] for r in rows if r["ground_truth"] != "normal"},
                "Missing paired controls")
        for path, row in zip(paths, rows, strict=True):
            if row["scored"]:
                plan = public_plan(read(cli.worker_folder(path)/"view_00.json"))
                require(plan == plans.setdefault(row["pair"], plan), "Paired public plans differ")
        runs.extend(paths)
    return runs


def inspect_expert(source):
    """Check a recorded nominal sequence without impersonating a new simulator run."""
    manifest = read(source/"manifest.json")
    case, = manifest["cases"]
    method, = manifest["methods"]
    require(manifest["platform"] == "fa_hexa" and manifest["physics_hz"] == HZ
            and manifest["grasp_mpc_hz"] == HZ and not manifest["stage_eval"].get("grasp_retries"),
            "Expected FA-Hexa 120 Hz without retries")
    base = source/case["id"]/method
    row = read(base/"grasp.json")
    require(row["success"] and row["returncode"] == 0 and row["case_id"] == case["id"]
            and row["method"] == method, "Incomplete nominal sequence")
    targets = case.get("assembly_steps", case.get("targets", [case["target"]]))
    cycles, joins = [], []
    elapsed = 0
    for i, (target, record) in enumerate(zip(targets, row.get("cycles", [row]), strict=True)):
        cycle = Cycle.load(base if i == 0 else base/f"cycle_{i+1}", target, record)
        if i:
            previous = cycles[-1].data
            first = cycle.data
            joins.append(dict(
                start_tick=elapsed,
                base_step_mm=float(np.linalg.norm(first["base_m"][0]-previous["base_m"][-1])*1000),
                tool_step_mm=float(np.linalg.norm(first["tool_pose"][0, :3]-previous["tool_pose"][-1, :3])*1000)))
        if len(targets) > 1:
            require(abs(record["start_s"]*HZ-elapsed) < 1.e-6, "Missing or repeated transition tick")
        elapsed += len(cycle.data["time_s"])
        if len(targets) > 1:
            require(abs(record["end_s"]*HZ-(elapsed-1)) < 1.e-6, "Inconsistent cycle duration")
        cycles.append(cycle)
    # Reconstruct both skill suffixes using the previous command at every boundary.
    expected = np.vstack([c.data["command"] for c in cycles])
    for phase, initial in (("carry", "transport"), ("lower", "place")):
        k = cycles[0].ticks[phase]
        current = expected[k-1]
        for i, cycle in enumerate(cycles):
            names = ["transport", "place", "withdraw"]
            if i:
                names = ["next", "pick", *names]
            else:
                names = names[names.index(initial):]
            for name in names:
                previous = cycles[i-1].data["command"][-1] if name == "next" else None
                segment = np.array([v for _, v in skills.commands(cycle, dict(skill=name), current,
                                                                   previous=previous)])
                require(np.allclose(segment, expected[k:k+len(segment)], atol=1.e-8, rtol=0.),
                        "Reconstructed skill commands diverged")
                k += len(segment)
                current = segment[-1]
        require(k == elapsed-1 and np.allclose(current, expected[-1], atol=1.e-8, rtol=0.),
                "Incomplete nominal suffix")
    compatible = manifest["task_catalogue"] == unified.fingerprint()
    if compatible:
        for kind in ("after_pick", "after_transport"):
            Scenario(source, kind)
    return dict(case=case["id"], targets=targets, samples=elapsed, transitions=joins,
                catalogue_matches=compatible, nominal_command_suffixes_checked=2)


def protocol_check():
    """Verify closed-loop branching, paired handoffs and denominators on a toy stream."""
    with tempfile.TemporaryDirectory(prefix="v5-protocol-") as tmp:
        base = Path(tmp)
        source = base/"source"
        _source(source)
        prepared, runs = [], []
        for pair in PAIRS:
            first = []
            for kind in pair:
                prep = base/("prepare-"+kind)
                _exercise(source, prep, kind, "prepare")
                require(inspect_episode(prep)["verified"], f"Did not construct {kind}")
                prepared.append(prep)
                first.append(read(cli.worker_folder(prep)/"view_00.json"))
                for name in ("continue", "feedback"):
                    run = base/(kind+"-"+name)
                    row = _exercise(source, run, kind, name, str(cli.worker_folder(prep)))
                    inspect_episode(run)
                    require(row["checks"]["peer"]["passed"] and row["scored"], "Unmatched handoff")
                    require(row["success"] == (kind == pair[0] or name == "feedback"),
                            f"Unexpected {kind} / {name} branch")
                    runs.append(run)
            require(public_plan(first[0]) == public_plan(first[1]), "Paired public plans differ")
        with redirect_stdout(io.StringIO()):
            cli.main(["suite", "--dry-run", "--agent", "continue", "--starts", *map(str, prepared)])
        # A delayed jaw command need not produce the intended physical state.
        invalid = base/"unrealized"
        _exercise(source, invalid, "missed_pick", "feedback", empty_gap=.01127)
        bad = inspect_episode(invalid)
        require(bad["outcome"] == "disturbance_not_realized" and not bad["scored"]
                and not bad["actions"], "Unverified deviation sent to policy or scored")
        report = summarize(prepared+runs+[invalid])
        require(report["common_starts"] == 4 and report["excluded"] == {
            "start_verified": 4, "disturbance_not_realized": 1}, "Wrong common start or exclusion counts")
        for name, group in report["by_agent"].items():
            r = group["common"]
            require(r["nominal"] == 2 and r["deviations"] == 2 and r["false_alarm"]["count"] == 0
                    and r["detected_recovered_completed"]["count"] == (2 if name == "feedback" else 0),
                    "Incorrect scoring population")
        return dict(input="synthetic_kinematic_protocol_test", physics=False, model_called=False,
                    paired_handoffs=True, packet_allowlist=True, model_input_probe=True,
                    action_and_scoring_checks=True, prepares_excluded=True, unrealized_excluded=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, nargs="+", default=[], help="Single-case FA-Hexa expert directories")
    records = parser.add_mutually_exclusive_group()
    records.add_argument("--episode", type=Path, nargs="+", help="Individual records, no schedule coverage check")
    records.add_argument("--suite", type=Path, nargs="+", help="Complete, paired agent suite directories")
    args = parser.parse_args(argv)
    result = dict(protocol_test=protocol_check(), model_inference_performed=False,
                  simulator_launched=False, archive_command_checks=[inspect_expert(p) for p in args.expert])
    runs = scheduled_runs(args.suite) if args.suite else args.episode
    if runs:
        result["schedules_checked"] = bool(args.suite)
        result["archive_episodes"] = [inspect_episode(p) for p in runs]
        result["archive_scores"] = summarize(runs)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
