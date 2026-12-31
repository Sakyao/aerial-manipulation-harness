"""Schedule independent AM-Bench episodes and persist their evaluation records."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from . import airvla, airvla_worker, baselines
from .tools.backends import BACKENDS, DEFAULT_GEOMETRY_PROFILE, geometry_profile
from .tools.backends.planar_crop import PLANAR_BACKENDS, crop_mode
from .experiment import CONTROLLERS, PLATFORMS, PROFILE_CHOICES, ambench_profile
from .observations import CAMERAS, DEPTH_SOURCES, observation_resources, resolve_observations
from .report import write_report
from .runtime import check_runtime, installed_versions
from .stage_report import write_stage_report


TASK_PROMPTS = {
    "PressButton": "press the button",
    "PullLever": "pull the lever upwards",
    "OpenDoor": "open the door",
    "PushSlider": "push the slider to the right",
    "RotateValve": "rotate the valve clockwise",
    "PegInHole": "insert the peg into the hole",
    "WipeWindow": "clear the red stain on the window",
    "NDT": "Reach the inspection marker and hold the end effector at the inspection pose.",
    "LemonHarvesting": "pick the yellow lemon and place it in the bin",
    "TossBall": "toss the ball into the bin",
    "FrameAssembly": "pick up the frame and install it on the four posts",
    "CabinetPickPlace": "open the cabinet sliding door, pick up the red can, and place it on top of the cabinet",
}

_VIDEO_CAMERAS = {"base_camera", "ee_camera", "scene_camera"}
_STATUSES = {"success", "timeout", "policy_failed", "infra_error"}
_DEFAULT_CONFIG = {
    "benchmark": "ambench",
    "tasks": list(TASK_PROMPTS),
    "seeds": [0, 1, 2],
    "disturbance": False,
    "device": "cuda:0",
    "policy_hz": 20,
    "worker_timeout_s": 1800,
    "video_cameras": [],
    "methods": {"search": "none", "detection": "grounding_dino", "segmentation": "sam2", "grasp_pose": "gpd"},
    "plugins": [],
    "backends": {},
    "perception_trace": False,
    "vlm": {"backend": "native", "url": "http://127.0.0.1:8014", "model": None, "timeout_s": 30},
}

_METHOD_STAGES = (*_DEFAULT_CONFIG["methods"], "contact", "push_along", "extract", "place", "retreat")


def _json(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_json(payload), encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_secret_refs(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            name = re.sub("[^a-z]", "", key.lower())
            if name in {"apikey", "password", "token", "authorization", "secret", "accesskey", "clientsecret"}:
                raise ValueError("Set credentials through environment variables such as vlm.api_key_env")
            _validate_secret_refs(item)
    elif isinstance(value, list):
        for item in value:
            _validate_secret_refs(item)


def _string_list(items: object, field: str, choices: set[str] | None = None) -> None:
    if not isinstance(items, list) or not all(isinstance(item, str) and item.strip() for item in items):
        raise ValueError(f"{field} must be a list of non-empty strings")
    if len(set(items)) != len(items):
        raise ValueError(f"{field} must not contain duplicates")
    if choices is not None and set(items) - choices:
        raise ValueError(f"Invalid {field}: {', '.join(sorted(set(items) - choices))}")


def _positive_number(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")


def _validate_method_stage(stage: str) -> None:
    if stage not in _METHOD_STAGES:
        raise ValueError(f"Unknown method stage {stage!r}. Choose from {', '.join(_METHOD_STAGES)}")


def _load_config(
    path: Path, tasks: list[str] | None, seeds: list[int] | None, *, local_vlm: tuple[str, str] | None = None,
    platform: str | None = None, duration_s: float | None = None, all_tasks: bool = False,
    env_profile: str | None = None, controller: str | None = None, repeats: int | None = None,
) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    _validate_secret_refs(data)
    if any(key in data and not isinstance(data[key], dict) for key in ("methods", "vlm", "prompts", "backends")):
        raise ValueError("methods, vlm, prompts and backends must be JSON objects")
    config = {
        **_DEFAULT_CONFIG,
        **data,
        "methods": {**_DEFAULT_CONFIG["methods"], **data.get("methods", {})},
        "vlm": {**_DEFAULT_CONFIG["vlm"], **data.get("vlm", {})},
    }
    for stage in config["methods"]:
        _validate_method_stage(stage)
    if "robot" in data:
        raise ValueError("Set the platform in the top-level platform field")
    if repeats is not None:
        if seeds is not None or type(repeats) is not int or not 1 <= repeats < 2**32:
            raise ValueError("--repeats must be positive and cannot be combined with --seeds")
        seeds = list(range(repeats))
    controller = controller or config.get("controller")
    platform = platform if platform is not None else config.get("platform")
    if tasks is not None:
        config["tasks"] = tasks
    if seeds is not None:
        config["seeds"] = seeds

    benchmark = config["benchmark"]
    if benchmark == "air-vla":
        if env_profile is not None or "env_profile" in data:
            raise ValueError("--env-profile selects an AM-Bench environment")
        options = airvla.resolve_config(config.get("air_vla", {}), path.parent)
        if duration_s is not None:
            options["duration_s"] = duration_s
        _positive_number(options["duration_s"], "air_vla.duration_s")
        if controller not in (None, "mpc"):
            raise ValueError("AIR-VLA's EE route currently supports controller=mpc")
        config["platform"] = airvla.platform_profile("quad_panda" if platform is None else platform)
        config["controller"] = controller
        config["air_vla"] = options
        choices = set(airvla.catalogue(options["task_file"]))
        if "tasks" not in data and tasks is None:
            config["tasks"] = sorted(choices)
        if "seeds" not in data and seeds is None:
            config["seeds"] = [0]
        if "policy_hz" not in data:
            config["policy_hz"] = 10
        if config["policy_hz"] != 10 or config["disturbance"]:
            raise ValueError("The AIR-VLA runner uses its native 10 Hz policy callback and environment settings")
    elif benchmark == "ambench":
        if duration_s is not None:
            raise ValueError("--duration is an AIR-VLA option")
        profile = env_profile
        if profile is None and platform is None and controller is None:
            profile = config.get("env_profile")
        elif profile is None and any(key in data for key in ("platform", "controller")):
            profile = config.get("env_profile")
        platform, selected_controller, profile = ambench_profile(platform, controller, profile)
        config.update(platform=platform, controller=selected_controller, env_profile=profile)
        choices = set(TASK_PROMPTS)
        if config.get("episode_length_s") is not None:
            _positive_number(config["episode_length_s"], "episode_length_s")
    else:
        raise ValueError("benchmark must be ambench or air-vla")
    config["complete_task_selection"] = all_tasks or (tasks is None and "tasks" not in data)
    if config["complete_task_selection"]:
        config["tasks"] = sorted(choices)
    _string_list(config["tasks"], "tasks", choices)
    if not config["tasks"]:
        raise ValueError("At least one task is required")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("seeds must be a non-empty array of integers in [0, 2^32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")

    observation = config.get("observation_profile", "native")
    if observation not in ("native", "wrist_rgb"):
        raise ValueError("observation_profile must be native or wrist_rgb")
    environment = config.get("environment", {})
    if not isinstance(environment, dict) or set(environment) - {
        "wind_force_world_n", "aerodynamic_effects", "actuator_saturation"
    }:
        raise ValueError("Invalid environment options")
    if environment and (benchmark != "ambench" or config["platform"] == "ee_only" or config["disturbance"]):
        raise ValueError("Explicit environment options require a flying AM-Bench platform and disturbance=false")
    for key in ("aerodynamic_effects", "actuator_saturation"):
        if key in environment and type(environment[key]) is not bool:
            raise ValueError(f"environment.{key} must be boolean")
    if "wind_force_world_n" in environment:
        wind = environment["wind_force_world_n"]
        if not isinstance(wind, list) or len(wind) != 3 or not all(
            type(value) in (int, float) and math.isfinite(value) for value in wind
        ):
            raise ValueError("environment.wind_force_world_n requires three finite numbers in newtons")
    if type(config["perception_trace"]) is not bool:
        raise ValueError("perception_trace must be true or false")
    if type(config["disturbance"]) is not bool:
        raise ValueError("disturbance must be true or false")
    if not isinstance(config["device"], str) or not config["device"].strip() or config["device"].startswith("-"):
        raise ValueError("device must be a non-empty device identifier")
    if type(config["policy_hz"]) is not int or config["policy_hz"] < 1:
        raise ValueError("policy_hz must be a positive integer")
    _positive_number(config["worker_timeout_s"], "worker_timeout_s")
    _string_list(config["video_cameras"], "video_cameras", _VIDEO_CAMERAS)
    if benchmark == "air-vla" and set(config["video_cameras"]) - {"scene_camera"}:
        raise ValueError("The AIR-VLA runner records its native overview camera")
    _string_list(config["plugins"], "plugins")
    if any(not re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_][\w]*", ref) for ref in config["plugins"]):
        raise ValueError("plugins must be import references of the form module:register")
    if not all(isinstance(method, str) and method.strip() for method in config["methods"].values()):
        raise ValueError("Each method must name a registered backend")

    from .tools.execution import settings
    config["grasp_execution"] = settings(config.get("grasp_execution", {}))
    if config["grasp_execution"] != settings({}) and config.get("platform") not in ("fa_hexa", "quad_panda"):
        raise ValueError("Grasp execution ablations require a calibrated FA-Hexa or Quad Panda")
    config["backends"] = dict(config["backends"])
    config["backends"].setdefault("geometry", {})
    for name, options in config["backends"].items():
        if name not in BACKENDS or not isinstance(options, dict):
            raise ValueError(f"Unknown backend or invalid options for {name}")
        if name in PLANAR_BACKENDS:
            options["crop_mode"] = crop_mode(options)
            if type(options.get("save_crop_artifacts", False)) is not bool:
                raise ValueError(f"backends.{name}.save_crop_artifacts must be true or false")
        if name == "geometry":
            options["profile"] = geometry_profile(options)
            options.setdefault("insertion_ranking", "deepest")
        if name == "grconvnet_v2":
            if options.setdefault("projection_depth", "surface") != "surface":
                raise ValueError("Only projection_depth=surface is supported")
        for key in ("checkpoint", "config", "executable", "cwd", "local_model", "python_path"):
            if key in options:
                if not isinstance(options[key], str) or not options[key].strip():
                    raise ValueError(f"backends.{name}.{key} must be a filesystem path")
                options[key] = str((path.parent / Path(options[key]).expanduser()).resolve())
        if "model" in options and not isinstance(options["model"], str):
            raise ValueError(f"backends.{name}.model must be a model ID or path")
        if "model" in options and options["model"].startswith((".", "/", "~")):
            options["model"] = str((path.parent / Path(options["model"]).expanduser()).resolve())
        if local_model := options.get("local_model"):
            model_path = Path(local_model)
            if model_path.is_file() or (model_path / "model.safetensors").is_file():
                options["model"] = local_model
        for key in ("max_move_m", "voxel_m", "clearance_m", "max_depth_m", "workspace_radius_m", "target_distance_m"):
            if key in options:
                _positive_number(options[key], f"backends.{name}.{key}")

    declarations = config.get("method_resources", {})
    if not isinstance(declarations, dict):
        raise ValueError("method_resources must be a JSON object keyed by backend")
    for name, entry in declarations.items():
        if not isinstance(entry, dict) or set(entry) - {"inputs", "artifacts"}:
            raise ValueError(f"method_resources.{name} accepts inputs and artifacts")
        _string_list(entry.get("inputs", []), f"method_resources.{name}.inputs")
        artifacts = entry.get("artifacts", {})
        if not isinstance(artifacts, dict) or not all(isinstance(value, str) for value in artifacts.values()):
            raise ValueError(f"method_resources.{name}.artifacts must map labels to strings")

    prompts = config.get("prompts", {})
    if any(task not in TASK_PROMPTS or not isinstance(prompt, str) or not prompt.strip() for task, prompt in prompts.items()):
        raise ValueError("prompts must map AM-Bench task names to non-empty language instructions")
    asset_cache = config.get("asset_cache") or os.environ.get("AMBENCH_ASSET_CACHE")
    if asset_cache is not None:
        if not isinstance(asset_cache, str) or not asset_cache.strip():
            raise ValueError("asset_cache must name the local AM-Bench asset cache directory")
        config["asset_cache"] = str((path.parent / Path(asset_cache).expanduser()).resolve())
    instruction_file = config.get("instruction_file")
    if instruction_file is not None:
        if not isinstance(instruction_file, str) or not instruction_file.strip():
            raise ValueError("instruction_file must name a language instructions JSON file")
        config["instruction_file"] = str((path.parent / Path(instruction_file).expanduser()).resolve())
    vlm = config["vlm"]
    if local_vlm is not None:
        model, url = local_vlm
        vlm.update(backend="native", model=model, url=url)
        vlm.pop("api_key_env", None)
    elif service_url := os.environ.get("HARNESS_VLM_URL"):
        vlm["url"] = service_url
    if vlm["backend"] not in ("native", "openai"):
        raise ValueError("vlm.backend must be native or openai")
    _positive_number(vlm["timeout_s"], "vlm.timeout_s")
    if not isinstance(vlm["url"], str):
        raise ValueError("vlm.url must be an HTTP(S) service URL")
    url = urlsplit(vlm["url"])
    if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("vlm.url must be an HTTP(S) service URL without credentials, query, or fragment")
    if vlm["backend"] == "openai" and (not isinstance(vlm["model"], str) or not vlm["model"].strip()):
        raise ValueError("vlm.model is required for the openai backend")
    key_env = vlm.get("api_key_env")
    if key_env is not None and (not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env)):
        raise ValueError("vlm.api_key_env must name an environment variable")
    _json(config)
    return config


def _benchmark_provenance(config: dict) -> dict:
    provenance = {"revision": None, "version": None}
    try:
        distribution = importlib.metadata.distribution("ambench")
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        provenance["version"] = distribution.version

    revision = config.get("ambench_revision") or os.environ.get("AMBENCH_REVISION")
    if revision:
        provenance.update(revision=revision, revision_source="configured")
        return provenance

    direct_url = distribution.read_text("direct_url.json") if distribution is not None else None
    if direct_url:
        try:
            revision = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        except (AttributeError, ValueError):
            revision = None
        if revision:
            provenance.update(revision=revision, revision_source="package_metadata")
            return provenance

    spec = importlib.util.find_spec("ambench")
    if spec is None or not spec.origin:
        return provenance
    source = Path(spec.origin).resolve()
    if {"site-packages", "dist-packages"}.intersection(source.parts):
        return provenance
    try:
        git = subprocess.run(
            ["git", "-C", str(source.parent), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return provenance
    provenance.update(revision=git.stdout.strip(), revision_source="source_checkout")
    return provenance


def _official_prompts(config: dict) -> tuple[dict[str, str], Path | None]:
    explicit = config.get("instruction_file") or os.environ.get("AMBENCH_INSTRUCTIONS")
    if explicit:
        instruction_file = Path(explicit).expanduser().resolve()
    else:
        spec = importlib.util.find_spec("ambench")
        parents = Path(spec.origin).resolve().parents if spec is not None and spec.origin else ()
        relative = Path("scripts/data/am_bench_language_instructions.json")
        instruction_file = next((parent / relative for parent in parents if (parent / relative).is_file()), None)
    if instruction_file is None:
        return {}, None
    data = json.loads(instruction_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The AM-Bench language instructions file must contain a JSON object")
    prompts = {}
    for name, prompt in data.items():
        task = name.split("-Am-", 1)[0].removesuffix("EEAbsPID").strip()
        if task in TASK_PROMPTS and isinstance(prompt, str) and prompt.strip():
            prompts[task] = prompt.strip()
    return prompts, instruction_file


def _schedule(config: dict, official: dict[str, str]) -> list[dict]:
    if config.get("benchmark") == "air-vla":
        return airvla.schedule(config)
    prompts = {**TASK_PROMPTS, **official, **config.get("prompts", {})}
    sources = {
        **dict.fromkeys(TASK_PROMPTS, "bundled_fallback"),
        **dict.fromkeys(official, "upstream_file"),
        **dict.fromkeys(config.get("prompts", {}), "configured_override"),
    }
    return [
        {"task": task, "seed": seed, "env_id": f"{task}-Am-{config['env_profile']}-Direct-v0",
         "prompt": prompts[task], "prompt_source": sources[task]}
        for task in config["tasks"] for seed in config["seeds"]
    ]


def _infra_error(planned: dict, error: str) -> dict:
    return {
        **{key: planned[key] for key in ("task", "env_id", "seed")},
        **{key: planned[key] for key in ("benchmark", "seed_semantics") if key in planned},
        "status": "infra_error",
        "success": False,
        "official_subtasks": {},
        "sim_seconds": None,
        "wall_seconds": None,
        "startup_seconds": None,
        "events": [],
        "error": error,
    }


def _validate_result(result: object, planned: dict) -> None:
    if not isinstance(result, dict):
        raise ValueError("worker result must be an object")
    if any(result.get(key) != planned[key] for key in ("task", "seed", "env_id")):
        raise ValueError("worker result identity does not match request")
    status = result.get("status")
    if not isinstance(status, str) or status not in _STATUSES or result.get("success") is not (status == "success"):
        raise ValueError("worker result has inconsistent episode status or success field")
    subtasks = result.get("official_subtasks", {})
    if not isinstance(subtasks, dict) or any(type(value) is not bool for value in subtasks.values()):
        raise ValueError("worker result has invalid official subtasks")
    events = result.get("events", [])
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        raise ValueError("worker result has invalid events")
    _json(result)


def _run_episode(planned: dict, config: dict, root: Path) -> dict:
    episode_dir = root / "episodes" / planned["task"] / str(planned["seed"])
    native_dir = episode_dir / "native"
    native_dir.mkdir(parents=True)
    request_path = episode_dir / "request.json"
    result_path = episode_dir / "result.json"
    request = {
        **planned, "output_dir": str(native_dir), "result_path": str(result_path), "config": config,
    }
    _write_json(request_path, request)
    command = [
        sys.executable, "-m", "ambench_harness.worker", "--request", str(request_path),
        "--device", config["device"],
    ]
    native_baseline = baselines.uses_native_baseline(config)
    if native_baseline:
        command = baselines.worker_command(config, request_path)
    elif config.get("benchmark") == "air-vla":
        command = airvla.worker_command(config, request_path)
    imports = [str(root / ".runtime")]
    imports.extend(str(Path(entry).resolve()) for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry)
    worker_env = {**os.environ, "PYTHONPATH": os.pathsep.join(dict.fromkeys(imports))}
    started = monotonic()
    try:
        with (episode_dir / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, cwd=episode_dir, env=worker_env, stdout=log, stderr=subprocess.STDOUT,
                timeout=config["worker_timeout_s"],
            )
    except subprocess.TimeoutExpired:
        result = _infra_error(planned, f"Worker did not finish within {config['worker_timeout_s']} seconds")
    except OSError as error:
        result = _infra_error(planned, f"Worker launch failed ({type(error).__name__}): {command[0]}")
    else:
        try:
            if native_baseline:
                recovered = baselines.read_result(request)
                _validate_result(recovered, planned)
                _write_json(result_path, recovered)
            elif config.get("benchmark") == "air-vla" and not result_path.is_file():
                # Kit may terminate its process after the native result and video are saved.
                recovered = airvla_worker.read_native_result(request, monotonic() - started, process.returncode)
                _validate_result(recovered, planned)
                _write_json(result_path, recovered)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            _validate_result(result, planned)
        except (OSError, ValueError, KeyError, UnicodeError) as error:
            result = _infra_error(planned, f"Worker did not produce a valid result (exit {process.returncode}): {error}")
        if process.returncode and result["status"] != "infra_error":
            result = _infra_error(planned, f"Worker exited with code {process.returncode} after writing a result")

    result.setdefault("policy", config.get("policy", "harness"))
    result["worker_wall_seconds"] = monotonic() - started
    return result


def _append_episode(output_dir: Path, result: dict) -> None:
    with (output_dir / "episodes.jsonl").open("a", encoding="utf-8") as episode_log:
        episode_log.write(json.dumps({key: value for key, value in result.items() if key != "events"}, ensure_ascii=False) + "\n")
    with (output_dir / "tool_events.jsonl").open("a", encoding="utf-8") as event_log:
        for event in result.get("events", []):
            record = {**event, **{key: result[key] for key in ("task", "env_id", "seed")}}
            event_log.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_snapshot(output_dir: Path, manifest: dict, episodes: list[dict]) -> None:
    _write_json(output_dir / "manifest.json", manifest)
    write_report(output_dir, manifest, episodes)


def _fingerprint_artifacts(output_dir: Path) -> None:
    filenames = (
        "manifest.json", "eval_summary.json", "dashboard.html", "episodes.csv", "episodes.jsonl",
        "tool_events.jsonl", "stage_dashboard.md", "stage_results.json",
    )
    contents = "".join(f"{_sha256(output_dir / name)}  {name}\n" for name in filenames)
    (output_dir / "SHA256SUMS").write_text(contents, encoding="utf-8")
    print(contents.rstrip(), flush=True)


def _evaluate(args: argparse.Namespace) -> int:
    config = _load_config(args.config, args.tasks, args.seeds, local_vlm=args.local_vlm,
                          platform=args.platform, duration_s=args.duration, all_tasks=args.all_tasks,
                          env_profile=args.env_profile, controller=args.controller, repeats=args.repeats)
    checkpoint = str(args.checkpoint.expanduser().resolve()) if args.checkpoint is not None else None
    baselines.resolve(config, args.config.parent, policy=args.policy, checkpoint=checkpoint,
                      url=args.policy_url, policy_id=args.policy_id,
                      all_tasks=config["complete_task_selection"])
    if (config["policy"] == "harness" and config["benchmark"] == "ambench"
            and "-BaseJoint-" in config["env_profile"]):
        raise ValueError("The Harness requires an absolute end-effector profile")
    if config["policy"] != "harness" and (args.method or args.local_vlm):
        raise ValueError("--method and --model are Harness policy options")
    for override in args.method or ():
        tool, separator, method = override.partition("=")
        if not separator or not tool.strip() or not method.strip():
            raise ValueError("--method must be tool=backend")
        _validate_method_stage(tool)
        config["methods"][tool] = method
    resolve_observations(config, args.config.parent, cameras=args.cameras,
                         depth_source=args.depth_source, depth_model=args.depth_model)
    if not args.dry_run:
        if config["observations"]["depth_source"] == "estimated":
            model = config.get("depth_model")
            if not model or not (Path(model) / "config.json").is_file():
                raise ValueError("Estimated depth requires a local metric checkpoint via --depth-model")
        baselines.require_policy_source(config)
        check_runtime()
    output_dir = args.output_dir.expanduser().resolve()
    return _run_evaluation(args, config, output_dir)


def _run_evaluation(args: argparse.Namespace, config: dict, output_dir: Path, *, on_update=None, code_source=None) -> int:
    if config.get("policy", "harness") == "harness":
        from .tools import episode_execution
        config = dict(config, grasp_execution=episode_execution(config))
    is_air_vla = config["benchmark"] == "air-vla"
    official, instruction_file = ({}, None) if is_air_vla else _official_prompts(config)
    output_dir.mkdir(parents=True, exist_ok=False)
    plan = _schedule(config, official)
    code = code_source or Path(__file__).resolve().parent
    if not args.dry_run:
        code = Path(shutil.copytree(code, output_dir / ".runtime" / code.name,
                                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*")))
    benchmark_data = airvla.provenance(config["air_vla"]) if is_air_vla else _benchmark_provenance(config)
    if config.get("policy") == "airvla_vla":
        benchmark_data["success_protocol"] = "airvla_original"
    manifest = {
        "schema_version": 1,
        "state": "dry_run" if args.dry_run else "running",
        "started_at_utc": _utc_now(),
        "config_path": str(args.config.expanduser().resolve()),
        "config_sha256": hashlib.sha256(_json(config).encode()).hexdigest(),
        "config": config,
        "benchmark": config["benchmark"],
        "policy": config.get("policy", "harness"),
        "resources": observation_resources(config),
        "runtime": {"python": sys.executable, **installed_versions()},
        ("air_vla" if is_air_vla else "ambench"): benchmark_data,
        "harness_source_sha256": {
            path.relative_to(code).as_posix(): _sha256(path)
            for path in sorted(code.rglob("*"))
            if path.is_file() and not path.name.startswith("._")
            and (path.suffix == ".py" or path.name in {"SKILL.md", "workflow.yaml"})
        },
        "official_instruction_file": str(instruction_file) if instruction_file is not None else None,
        "official_instruction_sha256": _sha256(instruction_file) if instruction_file is not None else None,
        "planned_episodes": len(plan),
        "completed_attempts": 0,
        "schedule": plan,
    }
    if config.get("policy", "harness") == "harness":
        manifest["grasp_execution"] = config.get("grasp_execution", {})
    active_grasp = config["methods"].get("grasp_pose")
    if active_grasp and manifest.get("grasp_execution", {}).get("approach") == "force_guarded":
        from .tools.contact_guard import contact_thresholds
        manifest["contact_stop_n"] = contact_thresholds([active_grasp], manifest["grasp_execution"])
    if config.get("policy", "harness") == "harness" and active_grasp in PLANAR_BACKENDS:
        manifest["grasp_crop_modes"] = {active_grasp: crop_mode(config["backends"].get(active_grasp, {}))}
    if config.get("policy", "harness") == "harness" and active_grasp == "geometry":
        manifest["geometry_insertion_ranking"] = config["backends"]["geometry"]["insertion_ranking"]
        manifest["geometry_profile"] = geometry_profile(config["backends"]["geometry"])
        manifest["historical_geometry"] = manifest["geometry_profile"] != DEFAULT_GEOMETRY_PROFILE
    for filename in ("episodes.jsonl", "tool_events.jsonl"):
        (output_dir / filename).touch()
    episodes = []
    _write_snapshot(output_dir, manifest, episodes)
    print(f"{manifest['state']}: {len(plan)} episodes in {output_dir}", flush=True)

    interrupted = False
    if not args.dry_run:
        for index, planned in enumerate(plan, 1):
            label = f"[{index}/{len(plan)}] {planned['task']} seed={planned['seed']}"
            print(f"{label} starting", flush=True)
            try:
                episode = _run_episode(planned, config, output_dir)
            except KeyboardInterrupt:
                episode = _infra_error(planned, "Run interrupted while the worker was active")
                interrupted = True
            _append_episode(output_dir, episode)
            episodes.append(episode)
            manifest["completed_attempts"] = len(episodes)
            _write_snapshot(output_dir, manifest, episodes)
            if on_update is not None:
                on_update()
            print(f"{label} {episode['status']}", flush=True)
            if interrupted:
                break

        manifest["state"] = "interrupted" if interrupted else "finished"

    manifest["finished_at_utc"] = _utc_now()
    _write_snapshot(output_dir, manifest, episodes)
    write_stage_report(output_dir)
    _fingerprint_artifacts(output_dir)
    if interrupted:
        return 130
    return 1 if any(episode["status"] == "infra_error" for episode in episodes) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", allow_abbrev=False, help="schedule aerial manipulation episodes and write reports")
    evaluate.add_argument("--config", required=True, type=Path)
    evaluate.add_argument("--output-dir", required=True, type=Path)
    tasks = evaluate.add_mutually_exclusive_group()
    tasks.add_argument("--tasks", nargs="+")
    tasks.add_argument("--all-tasks", action="store_true", help="schedule the complete selected benchmark")
    repetitions = evaluate.add_mutually_exclusive_group()
    repetitions.add_argument("--seeds", nargs="+", type=int)
    repetitions.add_argument("--repeats", type=int, help="repetitions per task, numbered from zero")
    evaluate.add_argument("--platform", choices=PLATFORMS)
    evaluate.add_argument("--controller", choices=CONTROLLERS)
    evaluate.add_argument("--env-profile", choices=tuple(PROFILE_CHOICES), help="exact AM-Bench robot/action/controller profile")
    evaluate.add_argument("--duration", type=float, help="AIR-VLA episode budget in simulation seconds")
    evaluate.add_argument("--high-level", dest="policy", choices=baselines.POLICY_NAMES, help="select a Harness or upstream policy evaluator")
    evaluate.add_argument("--checkpoint", type=Path, help="ACT or Diffusion Policy checkpoint on this host")
    evaluate.add_argument("--policy-url", help="OpenPI or AIR-VLA WebSocket policy service")
    evaluate.add_argument("--policy-id", help="name of the served policy for evaluation metadata")
    evaluate.add_argument("--cameras", nargs="+", choices=CAMERAS, help="policy RGB cameras")
    evaluate.add_argument("--depth-source", choices=DEPTH_SOURCES, help="how the policy obtains depth")
    evaluate.add_argument("--depth-model", type=Path, help="local metric monocular depth checkpoint")
    evaluate.add_argument("--method", action="append", help="override a tool backend, e.g. detection=grounding_dino")
    evaluate.add_argument("--local-vlm", nargs=2, metavar=("MODEL", "URL"), help=argparse.SUPPRESS)
    evaluate.add_argument("--dry-run", action="store_true", help="write the planned matrix without starting workers")
    args = parser.parse_args(argv)
    args.config = args.config.expanduser()
    try:
        return _evaluate(args)
    except (OSError, ValueError) as error:
        print(f"Evaluation could not finish: {error}", file=sys.stderr, flush=True)
        return 2
