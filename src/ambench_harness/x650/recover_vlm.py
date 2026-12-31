"""Blind K1 sensor-to-skill policies, for archived questions or live execution."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from . import recover_protocol as p, recover_run as runner
from .recover_vlm_worker import MODEL, Worker, validate_info

VERSION = "x650-k1-carry-vlm-v1"
PREVIEW_VERSION = "x650-k1-carry-vlm-preview-v1"
AGENTS = ("direct", "harness")
GOAL = "Place the carried can in the green tray, release and withdraw."


def _fingerprint(packet):
    return hashlib.sha256(json.dumps(packet, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _vector(values, n):
    if (not isinstance(values, list) or len(values) != n or
            any(type(v) not in (int, float) or not np.isfinite(v) for v in values)):
        raise ValueError("Expected finite public sensor numbers")
    return np.array(values, float)


def _check_public(packet):
    """Reject extra keys at every level, free text, arbitrary labels and PNG metadata."""
    if (set(packet) != {"instruction", "next_skill", "destination_m", "wrist", "history", "max_shift_m", "budget_s"}
            or packet["instruction"] != GOAL or packet["next_skill"] != "lower"
            or packet["max_shift_m"] != p.MAX_SHIFT or packet["budget_s"] != p.EXTRA/p.HZ
            or len(packet["history"]) != 11):
        raise ValueError("Unexpected public handoff")
    _vector(packet["destination_m"], 3)
    for i, row in enumerate(packet["history"]):
        if set(row) != {"ago_s", "tcp_xyz_xyzw", "finger_travel_m"} or row["ago_s"] != (10-i)/10:
            raise ValueError("Unexpected sensor history")
        pose = _vector(row["tcp_xyz_xyzw"], 7)
        _vector(row["finger_travel_m"], 2)
        if abs(np.linalg.norm(pose[3:])-1.) > 1.e-4:
            raise ValueError("Invalid measured TCP orientation")
    camera = packet["wrist"]
    if set(camera) != {"rgb_png", "depth_mm_png", "K", "camera_to_world"}:
        raise ValueError("Unexpected wrist observation")
    for key, n in (("K", 3), ("camera_to_world", 4)):
        if len(camera[key]) != n:
            raise ValueError("Unexpected camera dimensions")
        for row in camera[key]:
            _vector(row, n)
    size = None
    for field in ("rgb_png", "depth_mm_png"):
        data = base64.b64decode(camera[field], validate=True)
        with Image.open(io.BytesIO(data)) as im:
            if (im.format != "PNG" or im.info or max(im.size) > 1536 or
                    (field == "rgb_png" and im.mode != "RGB") or
                    (field == "depth_mm_png" and (im.mode not in ("I;16", "I") or im.size != size))):
                raise ValueError("Unexpected image format, metadata or dimensions")
            im.load()
            size = im.size
    return size


def _preview(shift, residual):
    """Kinematic prediction from public TCP measurements. No object poses or task judge."""
    lines = ["Skill preview. Assume a horizontal command shifts the gripper by the requested amount.",
             "Prefer a final horizontal error within 50 mm. Among choices within that margin prefer less movement.",
             "Columns: skill, movement mm, predicted remaining horizontal error mm."]
    for skill, command in (("continue", np.zeros(2)), ("translate", shift)):
        distance = np.linalg.norm(command)
        if skill == "translate" and not 0 < distance <= p.MAX_SHIFT:
            lines.append("translate unavailable (move outside its range)")
            continue
        predicted = np.median(np.linalg.norm(residual[-3:] - command, axis=1))
        lines.append(f"{skill} {distance*1000:.1f} {predicted*1000:.1f}")
    return lines


def _request(packet, agent):
    if agent not in (*AGENTS, "preview"):
        raise ValueError("Unknown VLM policy")
    pixels = _check_public(packet)
    goal = np.array(packet["destination_m"][:2])
    rows = packet["history"]
    xyz = np.asarray([r["tcp_xyz_xyzw"][:3] for r in rows])
    opening = np.array([sum(r["finger_travel_m"]) for r in rows])
    residual = goal-xyz[:, :2]
    # The same tool computes parameters for BOTH arms, never chooses a skill.
    shift = np.median(residual[-3:], axis=0)
    lines = [
        GOAL,
        "You have a wrist camera image and measured gripper data. The next planned motion is straight down.",
        "Center the carried can over the tray before lowering. Avoid unnecessary moves for small positioning noise.",
        "Choose one skill. continue lowers from the current XY. translate shifts horizontally toward the tray "
        "center, then lowers. Both release and withdraw. Maximum shift 300 mm.",
        f"Tray center world XY in mm = ({goal[0]*1000:.1f}, {goal[1]*1000:.1f}).",
        "Measurements oldest to newest. Columns are seconds ago, gripper center world X Y Z in mm, "
        "sum of finger joint travel in mm.",
    ]
    for row, point, gap in zip(rows, xyz, opening):
        lines.append(f'{row["ago_s"]:.1f} ' + " ".join(f"{v*1000:.1f}" for v in (*point, gap)))
    if agent in ("harness", "preview"):
        lines.append("Geometry tool measurements in mm. Same row order. Columns are tray minus gripper "
                     "X, Y, and horizontal distance.")
        lines.extend(f"{x*1000:.1f} {y*1000:.1f} {np.hypot(x, y)*1000:.1f}" for x, y in residual)
        lines.append(f"Median of the last three XY differences in mm = ({shift[0]*1000:.1f}, {shift[1]*1000:.1f}).")
        if agent == "preview":
            lines.extend(_preview(shift, residual))
    lines.append("Reply with exactly one lowercase word, either continue or translate.")
    # Re-encode decoded pixels so no filenames, ancillary chunks or hidden trailing data cross the pipe.
    with Image.open(io.BytesIO(base64.b64decode(packet["wrist"]["rgb_png"]))) as rgb:
        encoded = p._png(np.asarray(rgb))
    return dict(prompt="\n".join(lines), rgb_png=encoded), shift, pixels


def _interpret(raw, shift):
    choice = raw.strip()
    reason = None
    if choice not in ("translate", "continue"):
        reason = "invalid_text"
    elif choice == "translate" and not 0 < np.linalg.norm(shift) <= p.MAX_SHIFT:
        reason = "unexecutable_shift"
    if reason is not None:
        # Abstention: no new movement. Never choose the correction on the model's behalf.
        action = dict(diagnosis="uncertain", skill="continue", delta_xy_m=[0., 0.])
    elif choice == "translate":
        action = dict(diagnosis="misaligned", skill="translate", delta_xy_m=shift.tolist())
    else:
        action = dict(diagnosis="normal", skill="continue", delta_xy_m=[0., 0.])
    return dict(choice=choice if reason != "invalid_text" else None, valid=reason is None,
                invalid_reason=reason, action=p.validate(action))


def _receipt(info, agent, packet, request, shift, size, response):
    if (set(response) != {"raw", "inference_s", "model_px"} or not isinstance(response["raw"], str)
            or not 0 < response["inference_s"] < float("inf") or len(response["model_px"]) != 2
            or not all(type(n) is int and n > 0 for n in response["model_px"])):
        raise ValueError("Invalid inference receipt")
    return dict(protocol=VERSION, model=info, agent=agent, public_sha256=_fingerprint(packet),
                source_px=list(size), rgb_sha256=hashlib.sha256(base64.b64decode(packet["wrist"]["rgb_png"])).hexdigest(),
                prompt=request["prompt"], response=response, **_interpret(response["raw"], shift))


class Experiment:
    agents = AGENTS
    version = VERSION

    def __init__(self, info, worker=None):
        self.info = validate_info(info)
        self.worker = worker

    def configure(self, base):
        return dict(base, protocol=self.version, physics_protocol=p.PROTOCOL, model=self.info)

    def decide(self, packet, agent):
        if agent not in self.agents:
            raise ValueError("Unknown VLM policy")
        request, shift, size = _request(packet, agent)
        if self.worker is None:
            raise RuntimeError("Replay may not generate new decisions")
        response = self.worker.ask(request)
        record = _receipt(self.info, agent, packet, request, shift, size, response)
        record["protocol"] = self.version
        return record["action"], record

    def replay(self, packet, agent, record):
        if agent not in self.agents:
            raise ValueError("Unknown VLM policy")
        request, shift, size = _request(packet, agent)
        expected = _receipt(self.info, agent, packet, request, shift, size, record["response"])
        expected["protocol"] = self.version
        if expected != record:
            raise ValueError("Model prompt, public input, raw answer or action mismatch")
        details = {k: record[k] for k in ("choice", "valid", "invalid_reason", "response")}
        return record["action"], details

    @classmethod
    def aggregate(cls, groups):
        """Invalid decisions stay in the denominator, even on successful passive delivery."""
        selected = [g for g in groups if g["matched"]]
        table = {}
        for condition in p.CONDITIONS:
            pairs = [g["cases"][condition] for g in selected]
            expected = "translate" if condition == "short" else "continue"
            def success(row):
                return bool(row["decision"]["valid"] and row["final"]["success"])
            columns = {}
            for agent in cls.agents:
                rows = [pair[agent] for pair in pairs]
                columns[agent] = dict(
                    correct_skill=sum(r["decision"]["valid"] and r["decision"]["choice"] == expected for r in rows),
                    invalid=sum(not r["decision"]["valid"] for r in rows),
                    interventions=sum(r["final"]["intervened"] for r in rows),
                    physical_completed=sum(r["final"]["success"] for r in rows),
                    valid_completed=sum(success(r) for r in rows),
                    mean_inference_s=(sum(r["decision"]["response"]["inference_s"] for r in rows)/len(rows)
                                      if rows else None))
            gained = sum(success(row["harness"]) and not success(row["direct"]) for row in pairs)
            lost = sum(success(row["direct"]) and not success(row["harness"]) for row in pairs)
            table[condition] = dict(n=len(pairs), **columns, gained=gained, lost=lost,
                                    net_gain=(gained-lost)/len(pairs) if pairs else None)
            if "preview" in cls.agents:
                gains = sum(success(r["preview"]) and not success(r["harness"]) for r in pairs)
                losses = sum(success(r["harness"]) and not success(r["preview"]) for r in pairs)
                table[condition]["preview_vs_harness"] = dict(gained=gains, lost=losses,
                    net_gain=(gains-losses)/len(pairs) if pairs else None)
        return dict(planned_seeds=len(groups), matched_seeds=len(selected),
                    excluded_seeds=[g["seed"] for g in groups if not g["matched"]], by_condition=table)


class PreviewExperiment(Experiment):
    """Keep the original two prompts and add a predeclared action-preview condition."""
    agents = (*AGENTS, "preview")
    version = PREVIEW_VERSION


def _experiment(record):
    classes = {x.version: x for x in (Experiment, PreviewExperiment)}
    if record["protocol"] not in classes:
        raise ValueError("Unknown model protocol")
    return classes[record["protocol"]](record["model"])


def offline(root, packets, experiment):
    root.mkdir(parents=True, exist_ok=False)
    answers = []
    for i, packet in enumerate(packets):
        runner.save_json(root/f"public_{i:04d}.json", packet)
        for agent in experiment.agents:
            _, receipt = experiment.decide(packet, agent)
            answers.append(dict(index=i, receipt=receipt))
            runner.save_json(root/f"answer_{i:04d}_{agent}.json", receipt)
            print("offline", i, agent, repr(receipt["response"]["raw"]), receipt["invalid_reason"], flush=True)
    runner.save_json(root/"answers.json", dict(protocol=experiment.version, model=experiment.info, count=len(packets),
                                               physical_execution=False, answers=answers))
    return verify(root)


def verify(root):
    if (root/"schedule.json").exists():
        cfg = runner.load(root/"schedule.json")["config"]
        return runner.verify(root, experiment=_experiment(cfg))
    report = runner.load(root/"answers.json")
    experiment = _experiment(report)
    arms = experiment.agents
    n = report["count"]
    if (report["physical_execution"] is not False or type(n) is not int
            or n < 1 or len(report["answers"]) != len(arms)*n):
        raise ValueError("Incomplete offline questions")
    rows = []
    for i in range(n):
        packet = runner.load(root/f"public_{i:04d}.json")
        for j, agent in enumerate(arms):
            entry = report["answers"][len(arms)*i+j]
            receipt = runner.load(root/f"answer_{i:04d}_{agent}.json")
            if entry != dict(index=i, receipt=receipt):
                raise ValueError("Offline receipt mismatch")
            _, details = experiment.replay(packet, agent, receipt)
            rows.append(dict(index=i, agent=agent, **details))
    return dict(protocol=experiment.version, physical_execution=False, packets=n, answers=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("offline", "live"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--public", type=Path, nargs="+", required=mode == "offline",
                         help="Public packets only. In live mode first queries them with the same worker.")
        cmd.add_argument("--model-python", default=sys.executable)
        cmd.add_argument("--model", type=Path, default=MODEL)
        cmd.add_argument("--threads", type=int, default=12)
        cmd.add_argument("--preview-skills", action="store_true",
                         help="Add an independent two-skill kinematic preview condition")
        if mode == "live":
            cmd.add_argument("--seed", type=int, nargs="+", default=[201])
            cmd.add_argument("--arc-solver", type=Path, required=True)
            cmd.add_argument("--arc-native", action="store_true")
            cmd.add_argument("--device", default="cpu")
            cmd.add_argument("--kit-root", type=Path)
            cmd.add_argument("--video", action="store_true")
            cmd.add_argument("--isolated", action="store_true", help="Restart Isaac per episode, keep Qwen loaded")
    commands.add_parser("verify").add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "verify":
        print(json.dumps(verify(args.input), indent=2, ensure_ascii=False, allow_nan=False))
        return
    if args.mode == "live" and (min(args.seed) < 0 or len(set(args.seed)) != len(args.seed)):
        parser.error("Expected unique nonnegative seeds")
    if not (args.model/"config.json").is_file() or args.threads < 1:
        parser.error("Provide a local Qwen3-VL checkpoint and a positive CPU thread count")
    offline_root = (args.output if args.mode == "offline"
                    else args.output.with_name(args.output.name+"-offline"))
    if args.output.exists() or (args.public and offline_root.exists()):
        parser.error("Use new output directories")
    packets = [runner.load(path) for path in (args.public or [])]
    for packet in packets:
        _check_public(packet)
    print("Starting isolated CPU model", args.model.name, flush=True)
    with Worker(args.model_python, args.model, args.threads) as worker:
        print("Ready", worker.info, flush=True)
        cls = PreviewExperiment if args.preview_skills else Experiment
        exp = cls(worker.info, worker)
        if packets:
            offline(offline_root, packets, exp)
        if args.mode == "live":
            runner.run(args, experiment=exp)
