"""Schedule independent X650 flights across explicitly selected GPUs on Linux."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from ambench_harness.x650 import benchmark, benchmark_assembly, benchmark_insert_probe, benchmark_sequence, physics_device, ros_control
from scripts import x650_benchmark as batch

RUNNERS = {"full": benchmark, "aligned": benchmark_assembly,
           "insertion": benchmark_insert_probe, "sequence": benchmark_sequence}

MODEL_PREFIX = "model:"
# Kit can allocate the PhysX scene well after the first CUDA context appears.
SCENE_START_S = 60
WORKER_PEAK_MIB = 6 * 1024
START_FREE_MIB = WORKER_PEAK_MIB + 1536


class Cards(dict):
    """Keep the (UUID, free MiB) interface for all model and simulation callers."""

    def __init__(self, output):
        super().__init__()
        self.capacity = {}
        for line in output.splitlines():
            index, uuid, free, total = map(str.strip, line.split(","))
            self[int(index)] = uuid, int(free)
            self.capacity[int(index)] = int(total)


def resources(root):
    mem = Path("/proc/meminfo").read_text()
    ram = int(mem.split("MemAvailable:")[1].split()[0])/1048576
    pressure = float(Path("/proc/pressure/memory").read_text().split("full avg10=")[1].split()[0])
    free = shutil.disk_usage(root).free / 2**30
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
                                      "--format=csv,noheader,nounits"], text=True, timeout=12)
    return ram, pressure, free, Cards(output)


@contextmanager
def admission(directory=None):
    """Share pending GPU starts between independent schedulers on this host.

    A worker inherits its slot descriptor. The kernel releases the lock on
    exit, including a crash. Only the short read/choose/launch is serialized.
    """
    if directory is None:
        base = Path("/dev/shm") if sys.platform == "linux" else Path(tempfile.gettempdir())
        directory = base/f"x650-workers-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Expected a private local GPU reservation directory")
    with (directory/"admission.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        held = []
        vacant = None
        for path in directory.glob("worker-*.json"):
            with path.open("r+") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    held.append(json.load(lease))
                else:
                    vacant = path
        with (vacant or directory/f"worker-{len(held)}.json").open("w") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield held, lease


def other_workers(cards, held):
    indices = {uuid:index for index, (uuid, _) in cards.items()}
    return [(indices.get(uuid), start) for parent, uuid, start in held
            if parent != os.getpid() and not uuid.startswith(MODEL_PREFIX)]


def reserved_models(held):
    return {tag.removeprefix(MODEL_PREFIX) for _, tag, _ in held if tag.startswith(MODEL_PREFIX)}


@contextmanager
def model_slot(root, preferred, simulators, *, min_free_mib, min_ram_gib, min_disk_gib,
               allow_swap=False, wait_s=0, directory=None):
    """Reserve one model GPU before creating the run. Never run or repeat a flight."""
    pool = [preferred, *simulators]
    if len(pool) < 2 or len(set(pool)) != len(pool) or min(pool) < 0 or not 0 <= wait_s < float("inf"):
        raise ValueError("Expected distinct model and simulation devices and a finite wait")
    deadline = time.monotonic() + wait_s
    with ExitStack() as locks:
        while True:
            ram, _, disk, cards = resources(root)
            if not set(pool) <= set(cards):
                raise ValueError("Unknown GPU in the requested pool")
            with admission(directory) as (held, lease):
                models = reserved_models(held)
                busy = models | {uuid for _, uuid, _ in held}
                eligible = [i for i in (pool if allow_swap else [preferred])
                            if cards[i][0] not in busy and cards[i][1] >= min_free_mib
                            and any(j != i and cards[j][0] not in models for j in pool)]
                if eligible and ram >= min_ram_gib and disk >= min_disk_gib:
                    selected = preferred if preferred in eligible else max(eligible, key=lambda i: cards[i][1])
                    device = cards[selected][0]
                    json.dump([os.getpid(), MODEL_PREFIX+device, time.monotonic()], lease)
                    lease.flush()
                    # Keep the slot locked through model shutdown, releasing the admission guard now.
                    locks.callback(os.close, os.dup(lease.fileno()))
                    break
            remaining = deadline-time.monotonic()
            free = {i:cards[i][1] for i in pool}
            reason = (f"GPU free MiB {free} (model needs {min_free_mib}), "
                      f"RAM {ram:.1f}/{min_ram_gib} GiB, disk {disk:.1f}/{min_disk_gib} GiB, "
                      f"reserved cards {[i for i in pool if cards[i][0] in busy]}")
            if remaining <= 0:
                raise ValueError("No model slot before launch. "+reason)
            print("Waiting before model startup.", reason, flush=True)
            time.sleep(min(5., remaining))
        workers = [preferred if i == selected else i for i in simulators]
        yield selected, device, workers


def choose(args, stats, active, now, others=(), model_devices=()):
    """Avoid admitting a burst of workers before their CUDA contexts become visible."""
    ram, pressure, free, cards = stats
    busy = Counter(gpu for gpu,start in active)
    workers = [*active, *others]
    total = Counter(gpu for gpu, _ in workers)
    pending = Counter(gpu for gpu,start in workers if now-start < SCENE_START_S)
    if (free < args.min_disk_gib or ram < 18+6*sum(pending.values())
            or (pressure > 30 and ram < 42) or (pressure > 12 and ram < 60 and len(workers) >= 6)):
        return None
    usable = []
    for gpu in args.gpu:
        uuid, memory = cards[gpu]
        if uuid in model_devices:
            continue
        if any(g == gpu and now-start < 9 for g, start in workers):
            continue
        # Account for pending starts even when nvidia-smi still reports free
        # memory, and bound all queues together at peak scene occupancy.
        capacity = getattr(cards, "capacity", {}).get(gpu, float("inf"))
        safe = min(memory - WORKER_PEAK_MIB * pending[gpu],
                   capacity - WORKER_PEAK_MIB * total[gpu])
        if safe >= START_FREE_MIB and busy[gpu] < args.per_gpu:
            usable.append((safe-1600*busy[gpu], gpu, uuid))
    return max(usable)[1:] if usable else None


def command(args, cell, kit):
    runner = RUNNERS[getattr(args, "track", "full")]
    method, job, seed = cell
    cmd = [sys.executable, "-uB", "-m", runner.MODULE, method, "run", "--jobs", job,
            "--seed", str(seed), "--video-all", "--kit-root", str(kit), "--arc-solver",
            str(args.arc_solver), "--output", str(folder(args.output, cell))]
    device = getattr(args, "physics_device", physics_device.DEFAULT)
    cmd.extend(["--physics-device", device])
    if getattr(args, "transport", "direct") == "ros2":
        cmd.extend(["--transport", "ros2"])
    return cmd


def folder(root, cell):
    method, job, seed = cell
    return root/method/f"{job}-{seed}"


def result(root, cell, track="full"):
    method, job, seed = cell
    path = folder(root, cell)
    audit = json.loads((path/"audit.json").read_text())
    row, = audit["jobs"][job]
    plan = json.loads((root/"plan.json").read_text())
    if plan.get("transport", "direct") != json.loads((path/"manifest.json").read_text()).get("transport", "direct"):
        raise ValueError("Worker control transport disagrees with the batch")
    if physics_device.planned(plan) != physics_device.planned(audit):
        raise ValueError("Worker physics device disagrees with the batch")
    exit_record = json.loads((path/"logs"/f"{job}-{seed}.exit.json").read_text())
    if (audit["protocol"]["version"] != RUNNERS[track].VERSIONS[method] or audit["inputs"] != [str(path)]
            or audit["planned"] != 1 or audit["checked"] != 1 or not audit["verified"]
            or not row["verified"] or row["seed"] != seed or row["job"] != job
            or type(row["success"]) is not bool or exit_record["returncode"] != 0):
        raise ValueError(f"Unverified trial {path}")
    return dict(method=method, job=job, seed=seed, success=row["success"], outcome=row["outcome"])


def available(kits, live):
    for kit in kits:
        if kit in live:
            continue
        with (kit/".x650-benchmark.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            return kit


def schedule(args, cells, *, launch_command=None, inspect_result=None, inherited=None):
    launch_command = command if launch_command is None else launch_command
    inspect_result = result if inspect_result is None else inspect_result
    root = args.output
    queue, live, rows, issues = [], {}, [], []
    for cell in cells:
        if folder(root, cell).exists() or (inherited is not None and inherited(cell)):
            rows.append(inspect_result(root, cell, getattr(args, "track", "full")))
        else:
            queue.append(cell)
    last = status = 0.
    while True:
        for kit, (child, cell, gpu, start) in list(live.items()):
            if child.poll() is None:
                continue
            del live[kit]
            try:
                if child.returncode:
                    raise ValueError(f"worker exited {child.returncode}")
                rows.append(inspect_result(root, cell, getattr(args, "track", "full")))
                print(time.strftime("%F %T"), "END", *cell, rows[-1]["outcome"], flush=True)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                issues.append(dict(cell=cell, reason=str(exc)))
                print("Check", cell, exc, flush=True)
        batch._save(root/"progress.json", dict(planned=len(cells), checked=len(rows), rows=rows,
                    issues=issues, running=[dict(cell=c, gpu=g, pid=p.pid) for p,c,g,t in live.values()]))
        if not queue or len(issues) >= 3:
            if not live:
                return int(bool(issues))
            time.sleep(4)
            continue
        now = time.monotonic()
        if now-last < 9 or len(live) >= min(len(args.kit_roots), args.per_gpu*len(args.gpu)):
            time.sleep(2)
            continue
        try:
            stats = resources(root)
        except (OSError, subprocess.SubprocessError) as exc:
            print("Resource monitor", exc, flush=True)
            time.sleep(15)
            continue
        if now-status >= 60:
            print(time.strftime("%F %T"), "verified", len(rows), "active", len(live), "waiting", len(queue),
                  "RAM GiB, pressure, disk GiB", *(round(x,1) for x in stats[:3]), flush=True)
            status = now
        with admission() as (held, lease):
            slot = choose(args, stats, [(g,t) for p,c,g,t in live.values()], now,
                          other_workers(stats[3], held), reserved_models(held))
            kit = available(args.kit_roots, live)
            if slot and kit:
                gpu, uuid = slot
                cell = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                json.dump([os.getpid(), uuid, time.monotonic()], lease)
                lease.flush()
                with folder(root, cell).with_suffix(".log").open("x") as log:
                    child = subprocess.Popen(launch_command(args, cell, kit), stdin=subprocess.DEVNULL, stdout=log,
                                             stderr=subprocess.STDOUT, env=env, pass_fds=(lease.fileno(),))
        if not slot or not kit:
            time.sleep(5)
            continue
        last = time.monotonic()
        live[kit] = child,cell,gpu,last
        print(time.strftime("%F %T"), "START", *cell, "GPU", gpu, "pid", child.pid, flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--track", choices=RUNNERS, default="full", help="Continuous nominal/aligned tasks or a dedicated diagnostic")
    cli.add_argument("--gpu", type=int, nargs="+", required=True)
    cli.add_argument("--per-gpu", type=int, default=2)
    cli.add_argument("--physics-device", choices=physics_device.WORKER_DEVICES, default=physics_device.DEFAULT,
                     help="PhysX device inside each worker, independent of --gpu placement")
    cli.add_argument("--kit-roots", type=Path, nargs="+", required=True)
    cli.add_argument("--min-disk-gib", type=float, default=6.)
    cli.add_argument("--arc-solver", type=Path, required=True)
    cli.add_argument("--transport", choices=ros_control.MODES, default="direct")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--jobs", choices=batch.JOBS, nargs="+", default=batch.JOBS)
    cli.add_argument("--seed", nargs="+", type=int, required=True)
    cli.add_argument("--methods", choices=sorted({m for r in RUNNERS.values() for m in r.VERSIONS}), nargs="+", default=["geometry"])
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    args = cli.parse_args(argv)
    batch._validate(args.jobs, args.seed)
    if any(m not in RUNNERS[args.track].VERSIONS for m in args.methods):
        cli.error("Method unavailable on this track")
    if args.track == "sequence" and not set(args.jobs) <= set(benchmark_sequence.JOBS):
        cli.error("Sequence diagnostic requires independent orders")
    if args.track == "insertion" and not set(args.jobs) <= set(benchmark_insert_probe.JOBS):
        cli.error("Use only insertion orders for the separate diagnostic")
    args.output = root = args.output.resolve()
    args.arc_solver = args.arc_solver.resolve()
    args.kit_roots = [p.resolve() for p in args.kit_roots]
    if (any(len(x) != len(set(x)) for x in (args.kit_roots, args.gpu, args.methods))
            or min(args.gpu) < 0 or args.per_gpu < 1 or not 0 < args.min_disk_gib < float("inf")
            or any(k.is_relative_to(root) or root.is_relative_to(k) for k in args.kit_roots)):
        cli.error("Use distinct GPUs, methods and dedicated Kit paths separate from output")
    # Long tasks start early so short tasks can fill the last available slots.
    jobs = sorted(args.jobs, key=lambda j:j[-1], reverse=True)
    cells = [(m,j,s) for m in args.methods for s in args.seed for j in jobs]
    plan = dict(versions=RUNNERS[args.track].VERSIONS, solver=str(args.arc_solver),
                cells=[list(c) for c in cells], **physics_device.options(args.physics_device))
    if args.transport == "ros2":
        if args.track not in ("full", "aligned"):
            cli.error("ROS 2 requires a supported complete flight")
        plan["transport"] = args.transport
    if args.dry_run:
        print(json.dumps(plan))
        return 0
    if args.transport == "ros2":
        ros_control.settings()
    if not args.arc_solver.is_dir() or not set(args.gpu) <= resources(root.parent)[3].keys():
        cli.error("Missing solver directory or GPU")
    root.mkdir(exist_ok=args.resume)
    with (root/".parallel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if json.loads((root/"plan.json").read_text()) != plan:
                cli.error("Resume requires the original plan")
        else:
            batch._save(root/"plan.json", plan)
        for path in [*args.kit_roots, *(root/m for m in args.methods)]:
            path.mkdir(exist_ok=True, parents=True)
        return schedule(args, cells)


if __name__ == "__main__":
    sys.exit(main())
