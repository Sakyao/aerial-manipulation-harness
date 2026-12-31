"""A real L1 grasp using a fresh Qwen RGB point, a depth component and Geometry Search.

run --jobs K1 A1 I1 --seed 801 ... --arc-solver BUILD --kit-root KIT --output NEW
verify --input RUN [RUN ...] --output NEW

A separate experiment. The historical mask arm and v2 main arm reject this edition.
"""
import argparse
import base64
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import x650_benchmark as batch, x650_pointing as pointing
from ambench_harness.unified import missions
from ambench_harness.x650 import benchmark_v2, check_l1, l1, recover_isolated as ipc, rgbd
from ambench_harness.x650.recover_vlm_worker import MODEL, Worker, validate_info

# The L1 episode layout (checked by check_l1) is unchanged. The batch protocol
# additionally binds a local checkpoint and requires a successful child exit.
EPISODE = "x650-point-l1-v1"
VERSION = "x650-point-l1-v2"
JOBS = ("K1", "A1", "I1")
SHAPE = (384, 384, 3)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _read(path):
    _require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(data):
    return sha256(data).hexdigest()


def _identity(info):
    item = dict(validate_info(info))
    del item["startup_s"]
    return item


def _checkpoint_files(root):
    """Select local Qwen inference assets only. Support HF snapshot symlinks."""
    files = {}
    for pattern in ("*.safetensors", "pytorch_model*.bin", "*.safetensors.index.json",
                    "pytorch_model.bin.index.json", "config.json", "generation_config.json",
                    "*processor_config.json", "tokenizer*.json", "tokenizer.model", "vocab.json",
                    "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.json",
                    "chat_template.jinja", "chat_templates/*.jinja", "additional_chat_templates/*.jinja"):
        for path in root.glob(pattern):
            _require(path.is_file(), "Missing checkpoint file")
            stat = path.stat()
            files[path.relative_to(root).as_posix()] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    weights = {k for k in files if k.endswith((".safetensors", ".bin"))}
    _require("config.json" in files and weights and
             {"preprocessor_config.json", "processor_config.json", "image_processor_config.json"}.intersection(files)
             and {"tokenizer.json", "tokenizer.model", "vocab.json"}.intersection(files),
             "Expected local model weights, config, image processor and tokenizer")
    for name in files:
        if name.endswith(".index.json"):
            index = json.loads((root/name).read_bytes())
            shards = set(index["weight_map"].values())
            _require(shards and shards <= weights, "Missing or unsupported checkpoint shard")
    return files


def _file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint(root, files):
    # Stream each shard once per run/resume, before launching any simulation.
    # Only aggregate digests and counts leave this process, never paths or weights.
    groups = {"weights": {}, "processor": {}}
    for name in sorted(files):
        if name == "config.json":
            continue
        role = "weights" if name.endswith((".bin", ".safetensors", ".index.json")) else "processor"
        groups[role][name] = _file_digest(root/name)
    return dict(config_sha256=_file_digest(root/"config.json"),
                **{k: dict(files=len(v), sha256=pointing._hash(v)) for k, v in groups.items()})


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _protocol(model, checkpoint):
    from ambench_harness.x650 import point_region
    _require("startup_s" not in model and _identity(dict(model, startup_s=1.)) == model, "Invalid model identity")
    plan = dict(version=EPISODE, physical=benchmark_v2.VERSIONS["geometry"], policy="depth_evidence_v4",
                model=model, video="all", retries=0, prompts={j: _prompt(j) for j in JOBS},
                segmentation_sha256=_digest(Path(point_region.__file__).read_bytes()))
    if checkpoint is None:
        return plan  # Read-only compatibility with the original manifest.
    _require(set(checkpoint) == {"config_sha256", "weights", "processor"}
             and _is_digest(checkpoint["config_sha256"]) and checkpoint["config_sha256"] == model["config_sha256"],
             "Checkpoint and loaded model disagree")
    for key in ("weights", "processor"):
        group = checkpoint[key]
        _require(set(group) == {"files", "sha256"} and type(group["files"]) is int
                 and group["files"] > 0 and _is_digest(group["sha256"]), "Invalid checkpoint fingerprint")
    return dict(plan, version=VERSION, checkpoint=checkpoint)


def _prompt(job):
    _require(job in JOBS, "Unsupported work order")
    return pointing.PROMPT.format(target=pointing.TARGETS[job][0])


def _image(packet):
    _require(set(packet) == {"rgb"}, "Only RGB is allowed across the decision boundary")
    pixels = base64.b64decode(packet["rgb"], validate=True)
    _require(len(pixels) == int(np.prod(SHAPE)), "Invalid RGB payload")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(SHAPE)


def _request(channel, rgb):
    _require(rgb.dtype == np.uint8 and rgb.shape == SHAPE, "Unexpected wrist RGB")
    ipc._send(channel, {"rgb":base64.b64encode(rgb.tobytes()).decode("ascii")})
    response = ipc._receive(channel)
    _require(response is not None, "No inference receipt")
    return response


def _decision(worker, job, packet):
    rgb, prompt = _image(packet), _prompt(job)
    response = worker.ask(pointing._request(prompt, rgb))
    return dict(receipt=pointing._receipt(dict(prompt=prompt), rgb, response), model=worker.info)


def _predict(job, frame, response):
    """No task mask, instance name, world pose or simulator metadata admitted here."""
    from ambench_harness.x650.point_region import segment
    _require(set(frame) == {"rgb", "depth", "K"}, "Expected only RGB, depth and camera intrinsics")
    rgb, depth, intrinsic = frame["rgb"], frame["depth"], frame["K"]
    _require(rgb.shape == SHAPE and rgb.dtype == np.uint8 and depth.shape == SHAPE[:2]
             and intrinsic.shape == (3,3), "Unexpected image dimensions")
    _require(set(response) == {"receipt","model"}, "Unexpected inference fields")
    validate_info(response["model"])
    receipt = response["receipt"]
    expected = pointing._receipt(dict(prompt=_prompt(job)), rgb, receipt["response"])
    _require(pointing._hash(expected) == pointing._hash(receipt), "Changed task, RGB or inference receipt")
    kind, pixel = pointing._parse(receipt["response"]["raw"], *receipt["source_px"])
    mask = np.zeros(depth.shape, dtype=bool) if pixel is None else segment(rgb, depth, intrinsic, pixel)
    _require(mask.shape == depth.shape and mask.dtype == bool and
             not np.any(mask & (~np.isfinite(depth) | (depth <= 0))), "Invalid depth region")
    _require(not mask.any() or (pixel is not None and mask[pixel[1],pixel[0]]), "Region excludes its seed")
    return mask, dict(answer=kind, pixel=pixel, proposal_pixels=int(mask.sum()),
                      mask_sha256=_digest(mask.tobytes()), inference_s=receipt["response"]["inference_s"])


def _capture(snapshot, channel, job, out, records, *args, **kwargs):
    _require(len(records) < 2, "Unexpected third observation")
    frame = dict(snapshot(*args, **kwargs))
    withheld = frame.pop("mask")
    response = _request(channel, frame["rgb"])
    inputs = {k:frame[k] for k in ("rgb","depth","K")}
    mask, _ = _predict(job, inputs, response)
    # Only offline verification reads the withheld mask. The grasp policy, including
    # its decision to move the camera, receives the generated component.
    with (out/f"judge_{len(records)+1}.npy").open("xb") as stream:
        np.save(stream, withheld, allow_pickle=False)
    records.append(dict(response=response, reference_sha256=_digest(withheld.tobytes())))
    return dict(frame, mask=mask)


def _child(fd, checkpoint_sha256, argv):
    _require(_is_digest(checkpoint_sha256), "Missing checkpoint fingerprint")
    job = argv[argv.index("--job")+1]
    _require(job in JOBS, "Expected an L1 trial")
    out = Path(argv[argv.index("--output")+1])
    if job == "A1":
        benchmark_v2._assets()
    snapshot, original, records = rgbd.snapshot, l1.run, []

    def capture(*args, **kwargs):
        return _capture(snapshot, channel, job, out, records, *args, **kwargs)

    def run(plant, model, case, home, folder, *args, **kwargs):
        _require(case["job"] == job and out.resolve() == folder, "Different work order")
        result = original(plant, model, case, home, folder, *args, **kwargs)
        _require(len(records) == result["observation_count"], "Unaccounted model decisions")
        evidence = benchmark_v2._evidence(folder, job, case["seed"], "geometry", live=True)
        pointing._write(folder/"points.json", records)
        return dict(result, method="point_region_geometry", perception="wrist_rgb_point_and_axial_depth",
                    edition=EPISODE, point_protocol=VERSION, checkpoint_sha256=checkpoint_sha256,
                    physical_evidence=evidence, points_sha256=_digest((folder/"points.json").read_bytes()))

    with socket.socket(fileno=fd) as channel, missions.mesh_receiver(), patch.object(rgbd, "snapshot", capture), \
            patch.object(l1, "run", run), patch.object(sys, "argv", [sys.argv[0], *argv]):
        channel.set_inheritable(False)
        return l1.main()


def _serve(parent, worker, job):
    for _ in range(2):
        packet = ipc._receive(parent)
        if packet is None:
            break
        ipc._send(parent, _decision(worker, job, packet))


def _invoke(worker, cmd, *, pass_fds, checkpoint_sha256, **options):
    job = cmd[cmd.index("--job")+1]
    _require(cmd[cmd.index("-m")+1] == "ambench_harness.x650.l1" and job in JOBS,
             "Expected a fresh L1 child")
    parent, child = socket.socketpair()
    with parent, child:
        # Keep parent and child on the same code snapshot even with another scripts/
        # namespace in the deployment working directory.
        args = cmd[:cmd.index("-m")] + [str(Path(__file__).resolve()), "_child", str(child.fileno()),
                                        checkpoint_sha256]
        args.extend(cmd[cmd.index("--job"):])
        process = subprocess.Popen(args, pass_fds=(*pass_fds, child.fileno()), **options)
        child.close()
        try:
            _serve(parent, worker, job)
            return subprocess.CompletedProcess(args, process.wait())
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def _views(out, job, raw, model):
    records = _read(out/"points.json")
    _require(_digest((out/"points.json").read_bytes()) == raw["points_sha256"], "Altered decisions")
    n = raw["observation_count"]
    _require(type(n) is int and n in (1,2) and len(records) == n and
             (out/"wrist_initial.npz").exists() == (n==2) and
             {p.name for p in out.glob("judge_*.npy")} == {f"judge_{i+1}.npy" for i in range(n)},
             "Unexpected observation count")
    views = []
    for i,row in enumerate(records):
        path = out/("wrist_initial.npz" if n == 2 and not i else "wrist.npz")
        _require(not path.is_symlink() and set(row) == {"response","reference_sha256"} and
                 _identity(row["response"]["model"]) == model, "Unexpected evidence or model")
        with np.load(path,allow_pickle=False) as saved:
            frame = {k:saved[k] for k in ("rgb","depth","K")}
            mask, report = _predict(job, frame, row["response"])
            _require(np.array_equal(saved["mask"], mask), "Wrong policy mask")
        ground = out/f"judge_{i+1}.npy"
        _require(not ground.is_symlink(), "Linked scoring data")
        truth = np.load(ground, allow_pickle=False)
        _require(truth.dtype == bool and truth.shape == mask.shape and
                 _digest(truth.tobytes()) == row["reference_sha256"], "Changed withheld mask")
        point = report["pixel"]
        hit = bool(point and truth[point[1],point[0]])
        union = int(np.sum(mask|truth))
        views.append(dict(report, hit=hit, iou=int(np.sum(mask&truth))/union if union else None))
    return views


def _replay(out, job, seed, video):
    raw = _read(out/"result.json")
    _require(video and job in JOBS and raw["edition"] == EPISODE and
             "proposal_method" not in raw and "ros_reference_ticks" not in raw, "Mixed study")
    if batch.PROTOCOL["version"] == VERSION:
        _require(raw.get("point_protocol") == VERSION and
                 raw.get("checkpoint_sha256") == pointing._hash(batch.PROTOCOL["checkpoint"]),
                 "Episode does not match the recorded checkpoint")
    else:
        _require("point_protocol" not in raw and "checkpoint_sha256" not in raw, "Mixed point protocols")
    _require(raw["physical_evidence"] == benchmark_v2._evidence(out,job,seed,"geometry"), "Wrong v2 physics")
    views = _views(out, job, raw, batch.PROTOCOL["model"])
    row = check_l1.check_episode(out, video=True, point_region=True)
    moved = row["outcome"] != "no_grasp" or row["viewpoint_tick"] is not None
    check_l1._match("point trial", row, dict(job=job, seed=seed, fast_control=True, controller="arc_nmpc",
        solver_interface="native", settle_checked=True, finger_slew_from="reference", compensation_limit_n=6.,
        carry_offset_m=0., viewpoint_mode="on_rejection", observation_policy="depth_evidence_v4",
        video="verified" if moved else "not_recorded"))
    return dict(row, views=views, mask_source="RGB point seeded depth component")


def _inspect(original, root, plan, job, seed):
    """A recorded result with a missing or failed exit is not a new attempt."""
    out, log, exit_file = batch._files(root, f"{job}-{seed}")
    if not (out/"result.json").exists():
        return original(root, plan, job, seed)
    legacy_missing = (plan["protocol"]["version"] == EPISODE and
                      not exit_file.exists() and not exit_file.is_symlink())
    if not legacy_missing:
        try:
            receipt = _read(exit_file)
            _require(isinstance(receipt, dict) and type(receipt.get("returncode")) is int
                     and receipt["returncode"] == 0, "Missing or unsuccessful child exit")
        except (OSError, ValueError) as exc:
            return dict(job=job, seed=seed, directory=str(out), log=str(log), verified=False,
                        status="verification_failure", exit_status="unverified", error=str(exc))
    row = original(root, plan, job, seed)
    return dict(row, exit_status="legacy_missing" if legacy_missing else "verified")


@contextmanager
def _context(model, checkpoint):
    original = batch._inspect
    with missions.mesh_receiver(), patch.object(batch, "JOBS", JOBS), \
            patch.object(batch, "PROTOCOL", _protocol(model, checkpoint)), patch.object(batch, "_replay", _replay), \
            patch.object(batch, "_inspect", lambda *args: _inspect(original, *args)):
        yield


def _summary(dest):
    audit = _read(dest/"audit.json")
    _require(audit["verified"] and not audit["errors"] and audit["planned"] == audit["checked"], "Incomplete grid")
    version = audit["protocol"]["version"]
    limitations = ["Offline replay checks recorded evidence, not a fresh model inference or simulation."]
    if version == EPISODE:
        limitations.append("Legacy protocol: no weight or processor fingerprint. Checkpoint equality is unknown.")
    jobs = {}
    for job,rows in audit["jobs"].items():
        views = [v for r in rows for v in r["views"]]
        conflicts = [r["seed"] for r in rows if job == "I1" and r["success"] and r["audit_passed"] is False]
        missing = [r["seed"] for r in rows if r["exit_status"] == "legacy_missing"]
        if conflicts:
            limitations.append("I1 delivery and independent hold audit disagree. Original scores retained.")
        if missing:
            limitations.append(f"{job}: legacy child exit receipts missing. Process completion unverified.")
        jobs[job] = dict(started=len(rows), first_hit=sum(r["views"][0]["hit"] for r in rows),
                         first_region=sum(r["views"][0]["proposal_pixels"]>0 for r in rows),
                         calls=len(views), grasped=sum(r["stages"]["grasp"] for r in rows),
                         completed=sum(r["success"] for r in rows), invalid=sum(v["answer"]=="invalid" for v in views),
                         audit_conflict_seeds=conflicts, missing_exit_seeds=missing,
                         total_inference_s=sum(v["inference_s"] for v in views))
    batch._save(dest/"metrics.json", dict(version=version, seeds=audit["seeds"], jobs=jobs, limitations=limitations,
                                         audit_sha256=_digest((dest/"audit.json").read_bytes())))
    for message in limitations[1:]:
        print(message, file=sys.stderr, flush=True)
    print(json.dumps(jobs, allow_nan=False), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="command")
    run = commands.add_parser("run")
    run.add_argument("--model",type=Path, default=MODEL)
    run.add_argument("--model-python",type=Path,default=Path(sys.executable))
    run.add_argument("--threads",type=int,default=10)
    run.add_argument("--arc-solver",required=True,type=Path)
    run.add_argument("--kit-root",required=True,type=Path)
    run.add_argument("--resume",action="store_true")
    run.set_defaults(video="all")
    verify = commands.add_parser("verify")
    verify.add_argument("--input",type=Path,nargs="+",required=True)
    for sub in (run,verify):
        sub.add_argument("--jobs",choices=JOBS,nargs="+",required=sub is run)
        sub.add_argument("--seed",type=int,nargs="+",required=sub is run)
        sub.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    if a.command == "run":
        if a.threads < 1 or a.output.exists() != a.resume:
            p.error("Use positive threads and a fresh output, or --resume with the original manifest")
        batch._validate(a.jobs, a.seed)
        files = _checkpoint_files(a.model)
        checkpoint = _checkpoint(a.model, files)
        digest = pointing._hash(checkpoint)
        with Worker(a.model_python, a.model, a.threads) as worker, _context(_identity(worker.info), checkpoint):
            _require(_checkpoint_files(a.model) == files, "Checkpoint files changed during startup")
            code = batch.run(a, before_launch=worker.ensure_alive,
                             invoke=lambda cmd, **kw: _invoke(worker, cmd, checkpoint_sha256=digest, **kw))
    else:
        protocol = _read(a.input[0]/"manifest.json")["protocol"]
        _require(protocol["version"] in (EPISODE, VERSION), "Unknown point protocol")
        with _context(protocol["model"], protocol.get("checkpoint")):
            code = batch.verify(a)
    if not code:
        _summary(a.output)
    return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["_child"]:
        sys.exit(_child(int(sys.argv[2]), sys.argv[3], sys.argv[4:]))
    sys.exit(main())
