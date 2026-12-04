"""AIR-VLA evaluation configuration and task scheduling."""

import hashlib
import json
import os
from pathlib import Path
import re


def resolve_config(options, config_dir):
    if not isinstance(options, dict):
        raise ValueError("air_vla must be a JSON object")
    options = dict(options)
    paths = {
        "root": ("AIRVLA_ROOT", "/home/datasets/AIR-VLA"),
        "python": ("AIRVLA_PYTHON", "/home/ljf/miniconda3/envs/isaacsim/bin/python"),
        "acados": ("AIRVLA_ACADOS_DIR", "/home/ljf/wrj/acados"),
    }
    for key, (variable, default) in paths.items():
        value = os.environ.get(variable, options.get(key, default))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"air_vla.{key} must be a path")
        options[key] = str((config_dir / Path(value).expanduser()).absolute())
    task_file = options.get("task_file", "scripts/amg_expert_tasks_30.json")
    if not isinstance(task_file, str) or not task_file.strip():
        raise ValueError("air_vla.task_file must be a path")
    options["task_file"] = str((Path(options["root"]) / task_file).resolve())
    options.setdefault("robot", "airvla")
    if options["robot"] not in ("airvla", "amg"):
        raise ValueError("AIR-VLA robot must be airvla or amg")
    options.setdefault("duration_s", 60)
    return options


def catalogue(path):
    """Index tasks by stable scene and instruction ID, matching native --task-index."""
    entries = {}
    indices = {}
    for task in json.loads(Path(path).read_text(encoding="utf-8")):
        scene = Path(task["usd"]).stem.removesuffix("_local")
        if scene not in {"manipulation_room", "object_room", "long_room"}:
            raise ValueError(f"Unknown AIR-VLA scene {scene}")
        command = task["cmd"]
        slug = re.sub(r"[^a-z0-9]+", "_", command.lower()).strip("_")
        task_id = f"{scene}__{slug}"
        if not slug or task_id in entries:
            raise ValueError(f"Duplicate or empty AIR-VLA task {task_id}")
        index = indices.get(scene, 0)
        entries[task_id] = (scene, index, command.replace("_", " "))
        indices[scene] = index + 1
    return entries


def schedule(config):
    options = config["air_vla"]
    entries = catalogue(options["task_file"])
    result = []
    for task in config["tasks"]:
        scene, index, instruction = entries[task]
        for replicate in config["seeds"]:
            result.append({
                "task": task, "seed": replicate, "seed_semantics": "replicate_id_fixed_scene",
                "env_id": f"AIR-VLA/{options['robot']}/{scene}", "benchmark": "air_vla",
                "scene": scene, "task_index": index, "prompt": instruction,
                "prompt_source": "air_vla_task_file",
            })
    return result


def provenance(options):
    path = Path(options["task_file"])
    return {
        "task_file": str(path), "task_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "robot": options["robot"], "root": options["root"], "success_protocol": "airvla_amg_physical_v1",
        "seed_semantics": "replicate_id_fixed_scene",
    }


def worker_command(config, request_path):
    options = config["air_vla"]
    return [options["python"], "-m", "ambench_harness.airvla_worker", "--request", str(request_path)]
