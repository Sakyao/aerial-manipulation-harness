"""A local V5 worker that keeps one Kit application and its CUDA allocator alive."""

import argparse
import contextlib
import fcntl
import gc
from hashlib import sha256
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import sys
import traceback

from . import unified

MIB = 1024 ** 2
# Budget for Kit, PhysX, RTX and three cameras, including memory already in use.
SIM_MIB = 8 * 1024
HEADROOM_MIB = 3072
GEOMETRY = ("geometry_search", "grasp_geometry")  # dependency first


def identity():
    # Include the launcher as well as the physical task catalogue. An idle
    # session must not silently serve a different checkout or a newer client.
    folder = Path(__file__).resolve().parent
    core = sha256(str(folder).encode())
    geometry = sha256()
    backends = {folder / "tools/backends" / (name + ".py") for name in GEOMETRY}
    for file in sorted(folder.rglob("*.py")):
        digest = geometry if file in backends else core
        digest.update(file.relative_to(folder).as_posix().encode())
        digest.update(sha256(file.read_bytes()).digest())
    return dict(catalogue=unified.fingerprint(), core=core.hexdigest(), geometry=geometry.hexdigest(),
                runtime=sha256(core.digest() + geometry.digest()).hexdigest())


class _FreshSource(SourceFileLoader):
    """Read the reviewed source even if cached bytecode has the same mtime and size."""

    def get_code(self, fullname):
        return self.source_to_code(self.get_data(self.path), self.path)


def reload_geometry(info, requested):
    """Only between episodes, on explicit request. No file paths are accepted over IPC."""
    from .tools import backends
    current = identity()
    if (info["state"] != "idle" or current["runtime"] != requested
            or any(current[k] != info.get(k) for k in ("core", "catalogue"))):
        raise ValueError("Geometry reload requires an idle session with the same simulator and catalogue")
    if current["runtime"] == info["runtime"]:
        return
    old = {}
    try:
        for name in GEOMETRY:
            fullname = f"{backends.__name__}.{name}"
            path = Path(__file__).resolve().parent / "tools/backends" / (name + ".py")
            if path.is_symlink() or path.resolve().parent != path.parent:
                raise ValueError("Geometry source must be local to the worker")
            loader = _FreshSource(fullname, str(path))
            module = module_from_spec(spec_from_loader(fullname, loader))
            old[name] = sys.modules.get(fullname)
            sys.modules[fullname] = module
            setattr(backends, name, module)
            loader.exec_module(module)
        if not callable(getattr(module, "register", None)) or identity() != current:
            raise ValueError("Geometry registration missing or source changed during reload")
    except Exception:
        for name, original in old.items():
            fullname = f"{backends.__name__}.{name}"
            if original is None:
                sys.modules.pop(fullname, None)
                delattr(backends, name)
            else:
                sys.modules[fullname] = original
                setattr(backends, name, original)
        raise
    info.update(current)
    info["geometry_reloads"] = info.get("geometry_reloads", 0) + 1


def directory():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu):
        raise ValueError("Select one physical GPU with --gpu INDEX before session or --resident")
    folder = Path.home() / ".cache/ambench-harness" / ("v5-" + gpu)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink() or folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
        raise PermissionError(f"Expected private session directory: {folder}")
    return folder


@contextlib.contextmanager
def lock(folder, name):
    with (folder / name).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def state(folder):
    try:
        with lock(folder, "owner"):
            return {"state": "stopped"}
    except BlockingIOError:
        try:
            info = json.loads((folder / "status.json").read_text())
        except FileNotFoundError:
            return {"state": "starting"}
        if (folder / "stop").exists():
            info["stop_requested"] = True
        return info


def ready(*, for_reload=False):
    info = state(directory())
    if info.get("stop_requested"):
        raise RuntimeError("V5 session is stopping")
    if info["state"] != "idle":
        raise RuntimeError(f"V5 session is {info['state']}. Start one with --gpu INDEX session start")
    current = identity()
    if any(info.get(k) != current[k] for k in ("catalogue", "core")):
        raise RuntimeError("V5 source changed outside Geometry Search. Restart this session")
    if not for_reload and info.get("runtime") != current["runtime"]:
        raise RuntimeError("V5 source changed. Check the files and run session reload-geometry")
    return {k: info[k] for k in ("pid", "gpu", "catalogue", "runtime")}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def exchange(folder, message, timeout):
    with lock(folder, "client"), socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
        client.settimeout(timeout)
        client.connect(str(folder / "control"))
        client.sendall(json.dumps(message).encode())
        reply = client.recv(8192)
        if not reply:
            raise RuntimeError("V5 session exited before replying. Check the session log")
        result = json.loads(reply)
        if result.get("error"):
            raise RuntimeError(result["error"])
        return result


def submit(path, timeout, meta):
    return exchange(directory(), dict(**meta, request=str(path), timeout=timeout), timeout + 10)["code"], None


def usage(pid):
    import pynvml as nv
    handle = nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"])
    processes = {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}
    used = processes.pop(pid, 0)
    return dict(process_mib=used // MIB, free_mib=nv.nvmlDeviceGetMemoryInfo(handle).free // MIB,
                other_processes=len(processes))


def memory():
    import torch
    stats = torch.cuda.memory_stats()
    return dict(**usage(os.getpid()), torch_mib=torch.cuda.memory_reserved() // MIB,
                tensors_mib=round(torch.cuda.memory_allocated() / MIB, 3),
                peak_tensors_mib=round(torch.cuda.max_memory_allocated() / MIB, 3),
                allocations=stats["allocation.all.allocated"],
                device_alloc=stats["num_device_alloc"], device_free=stats["num_device_free"])


def pool_activity(start, current):
    """Allocator traffic since warm-up, excluding device allocations made by Kit itself."""
    return {key: current[key] - start[key] for key in
            ("allocations", "device_alloc", "device_free", "torch_mib")}


def pool_size(target, info):
    """Aim at the requested process footprint, leaving space for non-Torch allocations."""
    native = max(0, info["process_mib"] - info["torch_mib"])
    room = info["free_mib"] - max(HEADROOM_MIB, SIM_MIB - native)
    return max(0, min(target - native, info["torch_mib"] + room))


def check_capacity(target, info):
    if not isinstance(target, int) or target < 0:
        raise ValueError("Expected nonnegative integer MiB")
    if target and info["other_processes"]:
        raise RuntimeError("Preallocation requires a GPU without other compute processes")
    if info["process_mib"] + info["free_mib"] < max(SIM_MIB, target + HEADROOM_MIB):
        raise RuntimeError(f"Insufficient VRAM for {target} MiB plus renderer headroom")


def warm(target):
    import torch
    info = memory()
    check_capacity(target, info)
    if not target:
        return info
    if torch.cuda.get_allocator_backend() != "native" or os.getenv("PYTORCH_NO_CUDA_MEMORY_CACHING") == "1":
        raise RuntimeError("V5 preallocation needs the native PyTorch caching allocator")
    size = pool_size(target, info)
    blocks = []
    # Hold these concurrently, then let the same process reuse both allocator size classes.
    # Allocating one tensor and dropping it in a loop would keep recycling only one block.
    while (left := size - torch.cuda.memory_reserved() // MIB) >= 2:
        chunk = 1 if len(blocks) < 32 else min(128, left // 2 * 2)
        blocks.append(torch.empty(chunk * MIB, dtype=torch.uint8, device="cuda:0"))
    del blocks
    return memory()


@contextlib.contextmanager
def worker_log(path):
    """Kit and the native solver write to file descriptors, not just Python streams."""
    with path.open("x") as log, contextlib.ExitStack() as stack:
        for fd, stream in ((1, sys.stdout), (2, sys.stderr)):
            stream.flush()
            backup = os.dup(fd)
            stack.callback(os.close, backup)
            stack.callback(os.dup2, backup, fd)
            os.dup2(log.fileno(), fd)
            stack.callback(stream.flush)
        yield


@contextlib.contextmanager
def prime_cameras(env):
    """Render the settled views before the first recorded frame, without adding physics steps."""
    if env.scene_camera is None:
        yield
        return
    cameras = env.scene_camera, env.base_camera, env.ee_camera
    sim = env.sim
    count = 0

    def prime(_):
        nonlocal count
        # DirectRLEnv invokes render callbacks before incrementing common_step_counter.
        # The final eight steps of hexa.evaluate's one-second settle are unscored.
        tick = env.common_step_counter
        if unified.HZ - 8 <= tick < unified.HZ:
            for camera in cameras:
                camera.update(0., force_recompute=True)
            count += 1
        if tick >= unified.HZ - 1:
            sim.remove_render_callback("v5_prime")

    sim.add_render_callback("v5_prime", prime)
    try:
        yield
        print(f"[V5] Camera warm-up during settling: {count} frames", flush=True)
        if not count:
            raise RuntimeError("The cameras did not render during V5 settling")
    finally:
        sim.remove_render_callback("v5_prime")


def simulate(app, request):
    """Fresh V5 trial, controller, cameras and USD stage. Only the application survives."""
    from .unified.hexa import evaluate, make_environment
    from .unified.sequence import first_trial
    if "recovery" in request:
        from .recovery.trial import RecoveryTrial
        trial = RecoveryTrial(request)
    else:
        trial = first_trial(request)
    scene = Path(request["config"]["unified_root"]) / "amg_generated" / (trial.case["scene"] + ".usda")
    report = json.loads(scene.with_suffix(".json").read_text())
    start = trial.start_task({}, report)["spawn_tool_position_m"]
    env, command = make_environment(trial, scene, start)
    with contextlib.closing(env), prime_cameras(env):
        return evaluate(trial, app, env, command, report)


def check_renderer(logfile):
    # Some Vulkan allocation failures are logged but do not raise in Python.
    with logfile.open(errors="replace") as log:
        for line in log:
            if any(word in line.lower() for word in (
                    "error_out_of_device_memory", "out of gpu memory", "cuda_error_out_of_memory")):
                raise RuntimeError(f"Renderer ran out of memory. Discard this trial. See {logfile}")


def release_scene(app):
    # Kit 110 caches missing import paths *and their exceptions*. Tracebacks
    # then keep the closed environment, cameras and PhysX views alive. Only
    # invalidate this process's import cache, never the CUDA allocator.
    reset = getattr(sys.modules.get("omni.ext._impl.stat_cache"), "reset_stat_cache", None)
    if reset is not None:
        reset()
    gc.collect()
    # Drain outstanding frames only after scoring, closing the video and USD stage.
    for _ in range(10):
        app.update()
    usd = sys.modules.get("omni.usd")
    if usd is None:
        return
    context = usd.get_context()
    if context.get_stage() is not None:
        raise RuntimeError("Expected an empty USD context after the V5 trial")
    engines = context.get_attached_hydra_engine_names()
    # Tiled camera render products have fresh IDs in every new Isaac Lab world.
    # Release the old render delegates while the USD context is empty. Keep the
    # running Kit app, CUDA context and torch caching allocator throughout.
    before = usage(os.getpid())["process_mib"]
    usd.release_all_hydra_engines(context)
    for _ in range(10):
        app.update()
    released = usage(os.getpid())["process_mib"]
    for name in engines:
        if name not in context.get_attached_hydra_engine_names():
            usd.create_hydra_engine(name, context)
    for _ in range(3):
        app.update()
    attached = context.get_attached_hydra_engine_names()
    print(f"[V5] Hydra {engines} -> {attached}, MiB {before} -> {released} -> "
          f"{usage(os.getpid())['process_mib']}", flush=True)
    if sorted(engines) != sorted(attached):
        raise RuntimeError("Unable to restore the camera renderer after closing the V5 stage")


def read_request(path, timeout):
    request = json.loads(path.read_text())
    config = request["config"]
    folder = path.parent
    from .unified.experts import SUPPORT
    from .tools.backends import GRASP_POSE_BACKENDS
    plugins = ["ambench_harness.unified.experts:register"]
    if (config["benchmark"] != unified.NAME or config["device"] != "cuda:0"
            or config["platform"] != "fa_hexa" or config["stage_eval"].get("motion")
            or config.get("plugins", []) not in ([], plugins)
            or request["method"] not in (*GRASP_POSE_BACKENDS, SUPPORT, "capture", "quintic")
            or request["method"] in {"graspgen", "graspmolmo"}
            or path != Path(request["output"]) / "request.json"
            or folder.parent.parent != Path(config["unified_root"])
            or not path.is_absolute() or (folder / "result.json").exists()
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Expected a new V5 request for this GPU")
    return request


def execute(app, request, timeout, info):
    import torch
    folder = Path(request["output"])
    before = memory()
    torch.cuda.reset_peak_memory_stats()
    old_path = sys.path[:]
    # A hung native step must not run beyond the watchdog or publish a late result.
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with worker_log(folder / "worker.log"), contextlib.chdir(Path.cwd()):
            try:
                result = simulate(app, request)
            except Exception:
                traceback.print_exc()
                raise
            finally:
                sys.path[:] = old_path
            release_scene(app)
            torch.cuda.synchronize()
            after = memory()
            save(folder / "session.json", dict(pid=info["pid"], gpu=info["gpu"], number=info["completed"] + 1,
                                               runtime=info.get("runtime"), geometry=info.get("geometry"),
                                               before=before, after=after))
        check_renderer(folder / "worker.log")
        save(folder / "result.json", result)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return 0 if "grasp_trial" in result else 1


def listen(app, folder, info, target):
    status = folder / "status.json"
    address = folder / "control"
    address.unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        server.bind(str(address))
        server.listen(1)
        server.settimeout(1)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        info.update(state="idle", target_mib=target, memory=warm(target))
        info["warmed"] = info["memory"]
        save(status, info)
        while not (folder / "stop").exists():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(5)
                try:
                    msg = json.loads(conn.recv(8192))
                    if (folder / "stop").exists():
                        raise RuntimeError("V5 session is stopping")
                    if any(msg[k] != info[k] for k in ("pid", "gpu", "catalogue", "runtime")):
                        raise ValueError("Wrong session or task catalogue")
                    if "reload_geometry" in msg:
                        reload_geometry(info, msg["reload_geometry"])
                        result = info
                    elif "reserve" in msg:
                        if msg["reserve"] < info["target_mib"]:
                            raise ValueError("Reserve can only grow the cache. Use stop to release it")
                        info["memory"] = warm(msg["reserve"])
                        info["target_mib"] = msg["reserve"]
                        info["warmed"] = info["memory"]
                        result = info
                    else:
                        request = read_request(Path(msg["request"]), msg["timeout"])
                        if usage(info["pid"])["free_mib"] < HEADROOM_MIB:
                            raise RuntimeError("Insufficient renderer headroom. Reduce the startup target")
                        info.update(state="running", request=msg["request"])
                        save(status, info)
                        code = execute(app, request, msg["timeout"], info)
                        info["completed"] += 1
                        info.pop("request")
                        info.update(state="idle", memory=memory())
                        result = dict(code=code)
                    save(status, info)
                except Exception as exc:
                    traceback.print_exc()
                    result = dict(error=f"{type(exc).__name__}: {exc}")
                with contextlib.suppress(OSError):
                    conn.sendall(json.dumps(result).encode())
                if info["state"] == "running":
                    raise RuntimeError("Failed worker. Closing contaminated Kit session")


def serve(folder, target):
    import pynvml as nv
    with lock(folder, "owner"):
        (folder / "stop").unlink(missing_ok=True)
        info = dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    **identity(), state="starting", completed=0)
        save(folder / "status.json", info)
        nv.nvmlInit()
        check_capacity(target, usage(info["pid"]))
        from isaaclab.app import AppLauncher
        cache = folder.parent / "grasp-kit"
        cache.mkdir(exist_ok=True)
        sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
        app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device="cuda:0",
                          visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
        try:
            import torch
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Expected one visible CUDA device")
            torch.cuda.set_device(0)
            torch.cuda.synchronize()
            listen(app, folder, info, target)
        finally:
            save(folder / "status.json", dict(info, state="closing"))
            (folder / "control").unlink(missing_ok=True)
            app.close()


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "reserve", "reload-geometry", "stop"))
    parser.add_argument("--target-gib", type=int, default=20, help="Target process GiB, 0 skips prewarming")
    args = parser.parse_args(argv)
    if args.target_gib < 0:
        parser.error("Use nonnegative GiB")
    try:
        folder = directory()
        target = args.target_gib * 1024
        if args.action == "start":
            serve(folder, target)
            return 0
        info = state(folder)
        if args.action == "status" and "pid" in info:
            import pynvml as nv
            nv.nvmlInit()
            info["current"] = usage(info["pid"])
            if "warmed" in info:
                info["since_warmup"] = pool_activity(info.pop("warmed"), info["memory"])
        if args.action == "reserve":
            info = exchange(folder, dict(**ready(), reserve=target), 120)
        if args.action == "reload-geometry":
            info = exchange(folder, dict(**ready(for_reload=True), reload_geometry=identity()["runtime"]), 30)
        if args.action == "stop" and info["state"] != "stopped":
            (folder / "stop").touch()
            info["stop_requested"] = True
        print(json.dumps(info))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0
