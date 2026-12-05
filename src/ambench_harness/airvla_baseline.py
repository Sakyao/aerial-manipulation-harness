"""Run the AIR-VLA native 12-value protocol in the shared Isaac Sim runtime."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace
from urllib.parse import urlsplit


def native_task(request):
    options = request["config"]["air_vla"]
    rows = json.loads(Path(options["task_file"]).read_text(encoding="utf-8"))
    tasks = [task for task in rows if Path(task["usd"]).stem.removesuffix("_local") == request["scene"]]
    return {**tasks[request["task_index"]], "usd": f"{request['scene']}.usd"}


def run(request_path):
    request = json.loads(request_path.read_text(encoding="utf-8"))
    config = request["config"]
    options = config["air_vla"]
    root = Path(options["root"])
    task = native_task(request)
    scene = root / "environments" / task["usd"]
    if not scene.is_file():
        raise FileNotFoundError(f"AIR-VLA original scene is missing at {scene}. Link the AIR-VLA assets.")
    url = config["policy_options"]["url"]
    endpoint = urlsplit(url)
    with socket.create_connection((endpoint.hostname, endpoint.port), timeout=5):
        pass

    output = Path(request["output_dir"])
    os.environ["AERIAL_HARNESS_AIRVLA_BASELINE"] = "1"
    entry = root / "scripts" / "vla_evaluator.py"
    if not entry.is_file():
        raise FileNotFoundError(f"AIR-VLA 12-value evaluator is missing at {entry}")
    spec = spec_from_file_location("airvla_native_evaluator", entry)
    evaluator = module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.TASK_LIST = [task]
    targets = dict.fromkeys(evaluator.INTERACTABLE_OBJECTS)
    for step in task.get("subtasks", [task]):
        for key in ("target", "check_obj"):
            if step.get(key):
                targets[step[key]] = None
    evaluator.INTERACTABLE_OBJECTS = list(targets)
    debug = output / "debug"
    debug.mkdir(exist_ok=True)
    evaluator.run_simulation(SimpleNamespace(
        server_url=url, usd_root=str(scene.parent), result_root=str(output), debug_dir=str(debug),
        duration_s=options["duration_s"], record_video=bool(config["video_cameras"]),
        baseline_result=output / "baseline_result.json",
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--request", required=True, type=Path)
    run(cli.parse_args().request.resolve())
