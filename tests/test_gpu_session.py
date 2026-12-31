"""CPU checks for the opt-in, single-GPU V5 worker. CUDA runs are reported separately."""

import json
import os
from pathlib import Path
import sys
import uuid
from types import SimpleNamespace

import pytest

from ambench_harness import gpu_session as session
from ambench_harness import grasp_eval


def test_resident_does_not_change_task_or_expert(capsys):
    args = ["--unified", "--expert", "K3", "--dry-run"]
    assert grasp_eval.main(args) == 0
    expected = json.loads(capsys.readouterr().out)
    assert grasp_eval.main([*args, "--resident"]) == 0
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize("args", [[], ["--unified", "--config", "unused"],
                                  ["--unified", "--motion-policy", "place=demo:foo"],
                                  ["--unified", "--stages", "segmentation"]])
def test_only_builtin_physical_jobs(args):
    with pytest.raises(SystemExit):
        grasp_eval.main(["--resident", *args, "--dry-run"])


def test_select_one_gpu_and_private_control_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for value in ("", "0", "0,1", "..", "GPU-" + str(uuid.uuid4()) + ",GPU-" + str(uuid.uuid4())):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
        with pytest.raises(ValueError):
            session.directory()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-" + str(uuid.uuid4()))
    folder = session.directory()
    assert folder.stat().st_mode & 0o777 == 0o700
    folder.chmod(0o755)
    with pytest.raises(PermissionError):
        session.directory()


def test_stale_status_is_not_a_live_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(session, "directory", lambda: tmp_path)
    info = dict(state="idle", gpu="test", pid=123, **session.identity())
    path = tmp_path / "status.json"
    session.save(path, info)
    with pytest.raises(RuntimeError, match="stopped"):
        session.ready()
    with session.lock(tmp_path, "owner"):
        assert session.ready()["pid"] == 123
        with pytest.raises(BlockingIOError), session.lock(tmp_path, "owner"):
            pytest.fail("second owner")
        session.save(path, dict(info, state="running"))
        with pytest.raises(RuntimeError, match="running"):
            session.ready()
        session.save(path, dict(info, runtime="other"))
        with pytest.raises(RuntimeError, match="source changed"):
            session.ready()
    assert session.state(tmp_path) == {"state": "stopped"}


def test_no_overcommit_or_other_process_preallocation():
    info = dict(free_mib=24050, process_mib=0, other_processes=0, torch_mib=0)
    target = 20 * 1024
    session.check_capacity(target, info)
    for opts in [dict(free_mib=696), dict(free_mib=target), dict(other_processes=1)]:
        with pytest.raises(RuntimeError):
            session.check_capacity(target, dict(info, **opts))
    with pytest.raises(ValueError):
        session.check_capacity(-1, info)
    for used, pool in [(2169, 0), (16000, 13500), (20500, 13900), (22000, 13500)]:
        data = dict(info, process_mib=used, torch_mib=pool, free_mib=24050-used)
        add = max(0, session.pool_size(target, data) - pool)
        assert add <= max(0, target - used)
        if add:
            assert data["free_mib"] - add >= max(session.HEADROOM_MIB, session.SIM_MIB - used + pool)


def test_geometry_upgrade_is_explicit_between_episodes_and_reversible(monkeypatch, tmp_path):
    from ambench_harness.tools import backends
    from ambench_harness.tools.backends import grasp_geometry, geometry_search
    for module in (grasp_geometry, geometry_search):
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(backends, module.__name__.split(".")[-1], module)
    root = tmp_path / "tools/backends"
    root.mkdir(parents=True)
    first, second = (root / (name + ".py") for name in session.GEOMETRY)
    first.write_text("VERSION = 1\n")
    second.write_text("from .geometry_search import VERSION\ndef register(): return VERSION\n")
    monkeypatch.setattr(session, "__file__", str(tmp_path / "gpu_session.py"))
    monkeypatch.setattr(session, "directory", lambda: tmp_path)
    info = dict(**session.identity(), pid=1, gpu="one", state="idle", completed=8, target_mib=20480)
    old = info.copy()
    first.write_text("VERSION = 2\n")
    new = session.identity()
    assert old["geometry"] != new["geometry"] and new["core"] == old["core"]
    with session.lock(tmp_path, "owner"):
        session.save(tmp_path / "status.json", info)
        with pytest.raises(RuntimeError, match="reload-geometry"):
            session.ready()
        assert session.ready(for_reload=True)["runtime"] == old["runtime"]
    for stale in (dict(info, state="running"), dict(info, core="other"), dict(info, catalogue="other")):
        with pytest.raises(ValueError, match="idle"):
            session.reload_geometry(stale, new["runtime"])
    with pytest.raises(ValueError, match="idle"):
        session.reload_geometry(info, "stale")
    session.reload_geometry(info, new["runtime"])
    session.reload_geometry(info, new["runtime"])
    assert info == dict(old, **new, geometry_reloads=1)
    assert backends.grasp_geometry.register() == 2
    first.write_text("VERSION = 3\n")
    second.write_text("raise RuntimeError('bad import')\n")
    with pytest.raises(RuntimeError, match="bad import"):
        session.reload_geometry(info, session.identity()["runtime"])
    assert info == dict(old, **new, geometry_reloads=1)
    assert backends.grasp_geometry.register() == backends.geometry_search.VERSION == 2
    (tmp_path / "simulator.py").write_text("VERSION = 3\n")
    with pytest.raises(ValueError, match="same simulator"):
        session.reload_geometry(info, session.identity()["runtime"])


def test_cache_is_reusable_not_a_held_tensor(monkeypatch):
    live = set()
    reserved = 0

    class Block:
        def __init__(self, size):
            nonlocal reserved
            reserved += size
            live.add(id(self))

        def __del__(self):
            live.remove(id(self))

    cuda = SimpleNamespace(get_allocator_backend=lambda: "native", memory_reserved=lambda: reserved)
    fake = SimpleNamespace(cuda=cuda, uint8=None, empty=lambda size, **kwargs: Block(size))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(session, "memory", lambda: dict(
        torch_mib=reserved // session.MIB, free_mib=22000 - reserved // session.MIB,
        process_mib=2000 + reserved // session.MIB, other_processes=0))
    assert session.warm(0)["torch_mib"] == 0
    assert session.warm(20480)["torch_mib"] == 24000 - session.SIM_MIB
    assert not live
    before = reserved
    session.warm(20480)
    assert reserved == before


@pytest.mark.parametrize("text", ["[Error] [omni.rtx] Out of GPU memory allocating resource",
                                  "VkResult: ERROR_OUT_OF_DEVICE_MEMORY"])
def test_renderer_failure_even_when_kit_returns_success(tmp_path, text):
    log = tmp_path / "worker.log"
    log.write_text("I3 no_grasp\n")
    session.check_renderer(log)
    log.write_text(text + "\n[INFO] SimulationContext cleared\n")
    with pytest.raises(RuntimeError, match="Renderer"):
        session.check_renderer(log)


def test_resident_missing_fails_before_creating_run(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "directory", lambda: tmp_path)
    output = tmp_path / "never_created"
    with pytest.raises(SystemExit):
        grasp_eval.main(["--unified", "--resident", "--jobs", "I1", "--output-dir", str(output)])
    assert not output.exists()


def test_submit_has_no_fallback_to_an_unrelated_process(monkeypatch, tmp_path):
    monkeypatch.setattr(session, "directory", lambda: tmp_path)
    commands = []

    def exchange(directory, message, timeout):
        commands.append((directory, message, timeout))
        return {"code": 0}

    monkeypatch.setattr(session, "exchange", exchange)
    job = tmp_path / "request.json"
    meta = dict(pid=123, gpu="test", **session.identity())
    assert session.submit(job, 15, meta) == (0, None)
    assert commands == [(tmp_path, dict(meta, request=str(job), timeout=15), 25)]
    monkeypatch.setattr(session, "exchange", lambda *args: (_ for _ in ()).throw(ConnectionRefusedError()))
    with pytest.raises(ConnectionRefusedError):
        session.submit(job, 15, meta)


def test_real_worker_log_uses_process_scope(tmp_path, capfd):
    log = tmp_path / "worker.log"
    with session.worker_log(log):
        os.write(1, b"native one\n")
        os.write(2, b"native two\n")
    os.write(1, b"normal after trial\n")
    assert log.read_text() == "native one\nnative two\n"
    assert capfd.readouterr().out == "normal after trial\n"
    with pytest.raises(FileExistsError), session.worker_log(log):
        pytest.fail("Would overwrite trial log")


def test_stop_is_cooperative_and_does_not_signal_a_pid(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(session, "directory", lambda: tmp_path)
    session.save(tmp_path / "status.json", dict(state="running", pid=0, gpu="test"))
    with session.lock(tmp_path, "owner"):
        assert session.main(["stop"]) == 0
        assert json.loads(capsys.readouterr().out)["stop_requested"]
        assert (tmp_path / "stop").is_file()
    assert session.main(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "stopped"


@pytest.mark.parametrize("backend", ["graspgen", "graspmolmo"])
def test_no_external_gpu_subprocess_in_resident_mode(backend):
    with pytest.raises(SystemExit):
        grasp_eval.main(["--unified", "--resident", "--methods", backend, "--dry-run"])


@pytest.mark.parametrize("resident", [False, True])
def test_infrastructure_failure_is_not_counted_as_a_grasp(monkeypatch, tmp_path, resident):
    case, = grasp_eval.unified.build_cases(dict(mission="work_order", jobs=["I1"], seeds=[101]))
    config = dict(benchmark="unified")
    args = SimpleNamespace(video=True, duration=18., policy_url=None, worker_timeout=1., resident=resident, session={})

    def run(path, *unused):
        (path.parent / "worker.log").write_text("VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n")
        (path.parent / "result.json").write_text('{"grasp_trial": {"success": true}}')
        if resident:
            raise ConnectionResetError()
        return 0, None

    monkeypatch.setattr(grasp_eval, "run_worker", run)
    monkeypatch.setattr(session, "submit", run)
    trial = grasp_eval.run_trial(tmp_path / "geometry", tmp_path, case, "geometry", config, args)
    assert trial["infrastructure_error"] and not trial["success"]
    assert trial["outcome"] == ("session_error" if resident else "renderer_error")
    ref = dict(case_id=case["id"], method="capture", outcome="reference_ready", result_dir=str(tmp_path))
    assert not grasp_eval.summarize(tmp_path, [ref], [trial], ["geometry"], cases=[case], benchmark="unified")
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["paired_case_ids"] == []
    assert report["methods"]["geometry"]["paired_cases"] == 0


def isolated_request(tmp_path):
    out = tmp_path / "I1-native-101" / "geometry"
    out.mkdir(parents=True)
    config = dict(unified_root=str(tmp_path), benchmark="unified", device="cuda:0", platform="fa_hexa", stage_eval={})
    path = out / "request.json"
    session.save(path, dict(output=str(out), config=config, method="geometry"))
    return path


@pytest.mark.parametrize("key,value", [
    ("benchmark", "ambench"), ("device", "cuda:1"), ("unified_root", "/tmp"),
    ("plugins", ["my_plugin:run"]), ("stage_eval", {"motion": {"place": "custom:planner"}}),
])
def test_session_rejects_foreign_settings(tmp_path, key, value):
    path = isolated_request(tmp_path)
    job = session.read_request(path, 3.)
    job["config"][key] = value
    session.save(path, job)
    with pytest.raises(ValueError):
        session.read_request(path, 3.)


def test_worker_scopes_results_to_each_trial(monkeypatch, tmp_path):
    cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    timers = []
    monkeypatch.setattr(session.signal, "setitimer", lambda code, seconds: timers.append(seconds))
    monkeypatch.setattr(session, "memory", lambda: {"torch_mib": 42})
    app = SimpleNamespace(update=lambda: None)
    meta = dict(pid=42, gpu="gpu", completed=4)
    cwd = Path.cwd()
    paths = sys.path[:]

    def run(active, job):
        assert active is app
        os.chdir(job["output"])
        sys.path.append(job["output"])
        if job.get("bad"):
            os.write(2, b"[Error] VkResult: ERROR_OUT_OF_DEVICE_MEMORY\n")
        return {"grasp_trial": {"success": True}}

    monkeypatch.setattr(session, "simulate", run)
    a = isolated_request(tmp_path / "first")
    assert session.execute(app, session.read_request(a, 2.), 2., meta) == 0
    assert (a.parent / "result.json").exists()
    assert json.loads((a.parent / "session.json").read_text())["number"] == 5
    with pytest.raises(ValueError):
        session.read_request(a, 2.)
    b = isolated_request(tmp_path / "bad")
    with pytest.raises(RuntimeError, match="memory"):
        session.execute(app, dict(session.read_request(b, 2.), bad=True), 2., meta)
    assert not (b.parent / "result.json").exists()
    assert Path.cwd() == cwd and sys.path == paths
    assert timers == [2., 0, 2., 0]


def test_closed_scene_can_be_reclaimed_even_with_kit_import_miss(monkeypatch):
    import gc
    import weakref

    class Scene:
        pass

    errors = {}

    def miss():
        closed = Scene()
        try:
            raise FileNotFoundError("optional extension")
        except FileNotFoundError as error:
            errors["extension"] = error
        return weakref.ref(closed)

    ref = miss()
    gc.collect()
    assert ref() is not None
    cache = SimpleNamespace(reset_stat_cache=errors.clear)
    monkeypatch.setitem(sys.modules, "omni.ext._impl.stat_cache", cache)
    updates = []
    session.release_scene(SimpleNamespace(update=lambda: updates.append(ref())))
    assert ref() is None and updates and all(x is None for x in updates)


def test_account_for_growth_even_if_pool_size_matches():
    warmed = dict(allocations=124, device_alloc=102, device_free=0, torch_mib=12010)
    now = dict(warmed, allocations=200_124, device_alloc=105, device_free=3)
    assert session.pool_activity(warmed, now) == dict(
        allocations=200_000, device_alloc=3, device_free=3, torch_mib=0)


def test_renderer_only_refreshes_between_worlds(monkeypatch):
    events = []
    current = ["rtx"]
    ctx = SimpleNamespace(get_stage=lambda: None, get_attached_hydra_engine_names=current.copy)

    def release(context):
        current.clear()
        events.append(("release", context))

    def attach(name, context):
        current.append(name)
        events.append(("attach", context))

    usd = SimpleNamespace(get_context=lambda: ctx, release_all_hydra_engines=release, create_hydra_engine=attach)
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    monkeypatch.setattr(session, "usage", lambda pid: dict(process_mib=20_000))
    app = SimpleNamespace(update=lambda: None)
    session.release_scene(app)
    assert events == [("release", ctx), ("attach", ctx)]
    ctx.get_stage = object
    with pytest.raises(RuntimeError, match="empty USD"):
        session.release_scene(app)
    assert len(events) == 2


def test_prime_three_cameras_during_existing_settle_only():
    handlers = {}
    sim = SimpleNamespace(add_render_callback=handlers.__setitem__,
                          remove_render_callback=lambda k: handlers.pop(k, None))
    updates = []

    def camera(name):
        def update(dt, force_recompute):
            assert dt == 0 and force_recompute
            updates.append((env.common_step_counter, name))
        return SimpleNamespace(update=update)

    env = SimpleNamespace(sim=sim, scene_camera=camera("overview"), base_camera=camera("front"),
                          ee_camera=camera("wrist"))
    with session.prime_cameras(env):
        for i in range(150):
            env.common_step_counter = i
            for callback in list(handlers.values()):
                callback(None)
    assert not handlers
    assert updates == [(i, name) for i in range(112, 120) for name in ("overview", "front", "wrist")]
    with pytest.raises(RuntimeError, match="cameras did not render"):
        with session.prime_cameras(env):
            pass
    assert not handlers
    with session.prime_cameras(SimpleNamespace(scene_camera=None)):
        assert not handlers
