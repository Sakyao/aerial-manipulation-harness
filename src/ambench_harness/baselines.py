"""Route native policy evaluators through the shared episode scheduler."""

import json
from pathlib import Path
import socket
import sys
from urllib.parse import urlsplit


AM_BENCH_MODULES = {
    "act": "ambench_learn.policies.act.eval",
    "diffusion_policy": "ambench_learn.policies.dp.eval",
    "openpi": "ambench_learn.policies.pi.eval",
}
POLICIES = {
    "ambench": ("harness", *AM_BENCH_MODULES),
    "air-vla": ("harness", "openpi", "airvla_vla"),
}
POLICY_NAMES = tuple(dict.fromkeys(name for values in POLICIES.values() for name in values))
AIRVLA_EE_ACTIONS = "airvla_ee_absolute"
DROID_ACTIONS = "droid_joint_velocity"
AIRVLA_HYBRID_ACTIONS = "airvla_hybrid_12d"


def resolve(config, config_directory, *, policy=None, checkpoint=None, url=None, policy_id=None,
            action_semantics=None, all_tasks=False):
    if "high_level" in config and "policy" in config and config["high_level"] != config["policy"]:
        raise ValueError("high_level and policy select different strategies")
    selected = policy or config.get("high_level", config.get("policy", "harness"))
    allowed = POLICIES[config["benchmark"]]
    if selected not in allowed:
        raise ValueError(f"Available policies for {config['benchmark']}: {', '.join(allowed)}")
    options = config.get("policy_options", {})
    if not isinstance(options, dict):
        raise ValueError("policy_options must be a JSON object")
    options = dict(options)
    for key, value in (("checkpoint", checkpoint), ("url", url), ("id", policy_id),
                       ("action_semantics", action_semantics)):
        if value is not None:
            options[key] = value
    for key in ("checkpoint", "url", "id"):
        if key in options and (not isinstance(options[key], str) or not options[key].strip()):
            raise ValueError(f"policy_options.{key} must be a non-empty string")
    if "checkpoint" in options:
        options["checkpoint"] = str((config_directory / Path(options["checkpoint"]).expanduser()).resolve())
    if "url" in options:
        endpoint = urlsplit(options["url"])
        if (endpoint.scheme not in ("ws", "wss") or not endpoint.hostname or endpoint.port is None
                or endpoint.username is not None or endpoint.query or endpoint.fragment):
            raise ValueError("Policy URL must be a credential-free ws://host:port endpoint")
        if selected == "openpi" and (endpoint.scheme != "ws" or endpoint.path not in ("", "/")):
            raise ValueError("AM-Bench OpenPI expects ws://host:port")
    if "target_hz" in options and (type(options["target_hz"]) is not int or options["target_hz"] < 1):
        raise ValueError("policy_options.target_hz must be a positive integer")
    if "checkpoint" in options and selected not in ("act", "diffusion_policy"):
        raise ValueError("--checkpoint is for act and diffusion_policy")
    if "url" in options and selected not in ("openpi", "airvla_vla"):
        raise ValueError("--policy-url is for openpi and airvla_vla")
    semantics = options.get("action_semantics")
    if semantics is not None:
        if selected != "openpi" or config["benchmark"] != "air-vla":
            raise ValueError("--policy-action-semantics currently selects the AIR-VLA OpenPI adapter")
        if semantics not in (AIRVLA_EE_ACTIONS, DROID_ACTIONS, AIRVLA_HYBRID_ACTIONS):
            raise ValueError(f"Unsupported AIR-VLA action semantics {semantics!r}")
        if semantics == DROID_ACTIONS and config["platform"] != "quad_panda":
            raise ValueError("DROID joint-velocity inference requires --platform quad_panda")
        if semantics == AIRVLA_HYBRID_ACTIONS:
            if config["platform"] != "quad_panda":
                raise ValueError("AIR-VLA hybrid action inference requires --platform quad_panda")
            config["policy_hz"] = 20
    if config["benchmark"] == "air-vla":
        if selected == "airvla_vla" and config.get("controller") is not None:
            raise ValueError("The AIR-VLA native 12-value route supplies its original controller")
        config["controller"] = "native_12d" if selected == "airvla_vla" else "mpc"
    if selected == "airvla_vla":
        from .airvla import unavailable_original_judge_tasks

        air = config["air_vla"]
        if config["platform"] != "quad_panda":
            raise ValueError("The AIR-VLA 12-value VLA runner requires --platform quad_panda")
        unavailable = set(unavailable_original_judge_tasks(air["task_file"])).intersection(config["tasks"])
        if unavailable:
            if not all_tasks:
                raise ValueError("The AIR-VLA original judge cannot score drawer closure. "
                                 f"Use the physical-judge policy for {', '.join(sorted(unavailable))}.")
            config["tasks"] = [task for task in config["tasks"] if task not in unavailable]
            if not config["tasks"]:
                raise ValueError("The selected task catalogue has no tasks scored by the original judge")
            config["unscored_tasks"] = dict.fromkeys(sorted(unavailable), "native_judge_cannot_score_drawer_closure")
    config["policy"] = selected
    config["policy_options"] = options


def require_policy_source(config):
    policy = config["policy"]
    options = config["policy_options"]
    if policy in ("act", "diffusion_policy"):
        checkpoint = options.get("checkpoint")
        if not checkpoint:
            raise ValueError(f"{policy} requires an existing policy checkpoint via --checkpoint")
        path = Path(checkpoint)
        if policy == "act":
            pretrained = path if path.name == "pretrained_model" else path / "pretrained_model"
            if not pretrained.is_dir():
                raise ValueError(f"ACT checkpoint has no pretrained_model directory at {pretrained}")
        elif not path.is_file():
            raise ValueError(f"Diffusion Policy requires a checkpoint file at {path}")
    if policy in ("openpi", "airvla_vla"):
        if not options.get("url"):
            raise ValueError(f"{policy} requires a running inference server via --policy-url")
        endpoint = urlsplit(options["url"])
        try:
            with socket.create_connection((endpoint.hostname, endpoint.port), timeout=5):
                pass
        except OSError as error:
            raise ValueError(f"{policy} inference server is unreachable at {options['url']}: {error}") from error


def uses_native_baseline(config):
    policy = config.get("policy", "harness")
    return policy == "airvla_vla" or (config.get("benchmark") == "ambench" and policy in AM_BENCH_MODULES)


def worker_command(config, request):
    worker = "airvla_baseline" if config["policy"] == "airvla_vla" else "ambench_baseline"
    return [sys.executable, "-m", f"ambench_harness.{worker}", "--request", str(request)]


def amb_eval_args(request):
    config = request["config"]
    options = config["policy_options"]
    policy = config["policy"]
    args = ["--task", request["env_id"], "--num-rollouts", "1", "--num-envs", "1",
            "--seed", str(request["seed"]), "--device", config["device"],
            "--output-dir", request["output_dir"]]
    if config["disturbance"]:
        args.append("--disturbance")
    if config.get("episode_length_s") is not None:
        args.extend(["--episode-length-s", str(config["episode_length_s"])])
    if config["video_cameras"]:
        args.extend(["--save-video", "--video-camera-names", *config["video_cameras"]])
    if policy == "openpi":
        if "front" not in config.get("observations", {}).get("cameras", ("wrist", "front")):
            args.append("--wrist-only")
        endpoint = urlsplit(options["url"])
        args.extend(["--host", endpoint.hostname, "--port", str(endpoint.port), "--prompt", request["prompt"]])
        if options.get("id"):
            args.extend(["--policy-id", options["id"]])
        if options.get("target_hz"):
            args.extend(["--policy-target-hz", str(options["target_hz"])])
    else:
        args.extend(["--checkpoint", options["checkpoint"]])
    return args


def read_result(request):
    native = Path(request["output_dir"])
    policy = request["config"]["policy"]
    files = sorted(path for path in native.rglob("*.mp4") if path.stat().st_size)
    videos = {path.relative_to(native).as_posix(): str(path) for path in files}
    result = {
        **{key: request[key] for key in ("task", "env_id", "seed", "benchmark", "seed_semantics") if key in request},
        "policy": policy, "startup_seconds": None, "events": [],
        "videos": videos, "native_dir": str(native),
    }
    if policy == "airvla_vla":
        report = json.loads((native / "baseline_result.json").read_text(encoding="utf-8"))
        result.update(success=report["success"], official_subtasks=report["subtasks"],
                      sim_seconds=report["sim_seconds"], wall_seconds=report.get("wall_seconds"), reason=report["reason"],
                      success_protocol="airvla_original", legacy_scores=report["scores"])
    else:
        report = json.loads((native / "eval_summary.json").read_text(encoding="utf-8"))
        if report["status"] != "completed" or len(report["rollouts"]) != 1:
            raise ValueError(report.get("error") or "Native AM-Bench evaluation did not finish one rollout")
        rollout = report["rollouts"][0]
        runtime = json.loads((native / "baseline_runtime.json").read_text(encoding="utf-8"))
        result.update(success=rollout["success"], official_subtasks=rollout.get("criteria", {}),
                      subtask_completion=rollout.get("subtask_completion"), environment=runtime.get("environment", {}),
                      native_policy_metadata=report.get("metadata", {}).get("Server metadata"),
                      policy_camera_inputs=report.get("metadata", {}).get("Policy cameras"),
                      sim_seconds=rollout["executed_steps"] * runtime["sim_step_s"],
                      wall_seconds=report.get("summary", {}).get("eval_wall_time_s"), reason=rollout["termination_reason"], success_protocol="ambench_native")
    result["status"] = "success" if result["success"] else "timeout" if result["reason"] in (
        "time_limit", "timeout", "max_timesteps", "truncated"
    ) else "policy_failed"
    return result
