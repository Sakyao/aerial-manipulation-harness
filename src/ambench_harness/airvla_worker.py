"""Run one native AIR-VLA episode and normalize its result for the shared dashboard."""

import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
from time import monotonic
import traceback

from .baselines import AIRVLA_HYBRID_ACTIONS


def normalize_result(request, native, harness, elapsed, code):
    success = native.get("success") is True
    reason = native.get("execution_reason")
    if reason in ("startup_settling_failed", "scene_not_settled", "simulation_stopped"):
        status = "infra_error"
    elif success:
        status = "success"
    elif harness.get("failure") or (reason in ("controller_failed", "mpc_failed") and harness.get("events")):
        status = "policy_failed"
    elif code or reason in ("controller_failed", "mpc_failed"):
        status = "infra_error"
    else:
        status = "timeout"
    physical = native.get("physical_verification", {})
    subtasks = physical.get("subtasks_done", [])
    output = Path(request["output_dir"])
    video = native.get("video")
    return {
        **{key: request[key] for key in ("task", "env_id", "seed", "benchmark", "seed_semantics")},
        "status": status,
        "success": status == "success",
        "reason": (harness.get("failure") or reason) if status == "policy_failed" else reason,
        "error": native.get("error") if status == "infra_error" else None,
        "official_subtasks": {f"subtask_{i}": done for i, done in enumerate(subtasks, 1)},
        "official_progress": physical,
        "success_protocol": native.get("success_protocol"),
        "legacy_success": native.get("legacy_success"),
        "legacy_scores": native.get("legacy_scores"),
        "sim_seconds": native.get("simulation_seconds"),
        "wall_seconds": elapsed,
        "startup_seconds": None,
        "events": harness.get("events", []),
        "skill": harness.get("skill"),
        "native_dir": str(output),
        "videos": {"scene_camera": str(output / video)} if video else {},
        "environment": {key: native.get(key) for key in ("robot", "scene", "control", "action_semantics",
                                                          "control_revision", "episode_budget_seconds")},
    }


def read_native_result(request, elapsed, code):
    output = Path(request["output_dir"])
    native = json.loads((output / "result.json").read_text(encoding="utf-8"))
    events = output / "harness_events.json"
    harness = json.loads(events.read_text(encoding="utf-8")) if events.is_file() else {}
    return normalize_result(request, native, harness, elapsed, code)


def _run(request_path, request):
    options = request["config"]["air_vla"]
    root = Path(options["root"])
    missing = [name for name in ("amg_generated", "environments", "isaac_assets") if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"AIR-VLA asset directories missing under {root}: {', '.join(missing)}. "
                                "Run scripts/link-air-vla-assets.sh with the asset checkout.")
    reldir = Path(request["output_dir"])
    for entry in (root / "scripts", root / "third_party/amg"):
        sys.path.insert(0, str(entry))
    os.environ["AIRVLA_HARNESS_REQUEST"] = str(request_path)
    os.environ.setdefault("AIRVLA_MPC_CACHE", str(Path.home() / ".cache/ambench-harness/airvla-mpc"))
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    # The launcher sets this before this Python interpreter starts.
    from run_amg import main as run_native

    factory = ("ambench_harness.adapters.airvla_ee_policy:make_policy" if request["config"].get("policy") == "openpi"
               else "ambench_harness.adapters.airvla_policy:make_policy")
    # The bundled AIR-VLA runner names its Panda platform airvla.
    native_robot = "airvla" if request["config"]["platform"] == "quad_panda" else "amg"
    command = ["--robot", native_robot, "--scene", request["scene"],
               "--tasks-json", options["task_file"], "--task-index", str(request["task_index"]),
               "--policy", factory,
               "--device", request["config"]["device"], "--duration", str(options["duration_s"]),
               "--output", str(reldir)]
    if request["config"].get("policy_options", {}).get("action_semantics") == AIRVLA_HYBRID_ACTIONS:
        command.append("--airvla-hybrid-policy")
    if request["config"]["video_cameras"]:
        command.append("--video")
    started = monotonic()
    dump_interval = float(os.environ.get("AIRVLA_TRACE_AFTER_SECONDS", "0"))
    if dump_interval > 0:
        faulthandler.dump_traceback_later(dump_interval, repeat=True)
    try:
        code = run_native(command)
    finally:
        if dump_interval > 0:
            faulthandler.cancel_dump_traceback_later()
    return read_native_result(request, monotonic() - started, code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    path = parser.parse_args().request.resolve()
    request = json.loads(path.read_text())
    try:
        result = _run(path, request)
    except Exception as error:
        traceback.print_exc()
        result = {
            **{key: request[key] for key in ("task", "env_id", "seed", "benchmark", "seed_semantics")},
            "status": "infra_error", "success": False, "official_subtasks": {}, "events": [],
            "error": f"{type(error).__name__}: {error}",
        }
    output_file = Path(request["result_path"])
    temporary = output_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output_file)


if __name__ == "__main__":
    main()
