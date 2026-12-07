"""Run a paired AM-Bench Table II protocol with a compatible OpenPI service."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import tempfile

from . import baselines
from .observations import CAMERAS

ROOT = Path(__file__).resolve().parents[2]
PAPER_CONFIG = "configs/ambench-table2.json"
ENVIRONMENT_FIELDS = (
    "robot", "controller", "action_mode", "physics_step_s", "decimation", "episode_length_s", "seed",
    "enable_saturation", "enable_aerodynamic_effects", "enable_wind_effect", "enable_action_noise",
    "enable_observation_noise", "wind_force_w", "sensors",
)


def _groups(run_directory, manifest):
    planned = {(entry["task"], entry["seed"]) for entry in manifest["schedule"]}
    records = [
        json.loads(line) for line in (run_directory / "episodes.jsonl").read_text().splitlines() if line.strip()
    ]
    by_key = {(entry["task"], entry["seed"]): entry for entry in records}
    if len(records) != len(by_key) or set(by_key) != planned or manifest["state"] != "finished":
        raise ValueError(f"{run_directory.name} did not complete the scheduled matrix")
    failed = [key for key, entry in by_key.items() if entry["status"] == "infra_error"]
    if failed:
        raise ValueError(f"{run_directory.name} has infrastructure errors: {failed}")
    return by_key


def _macro(episodes):
    by_task = defaultdict(list)
    for entry in episodes.values():
        by_task[entry["task"]].append(entry)
    summary = {}
    for task, runs in sorted(by_task.items()):
        completion = [run["subtask_completion"] for run in runs if run.get("subtask_completion") is not None]
        if completion and len(completion) != len(runs):
            raise ValueError(f"Inconsistent native subtask coverage for {task}")
        summary[task] = {
            "episodes": len(runs), "success_rate": mean(run["success"] for run in runs),
            "subtask_completion": mean(completion) if completion else None,
        }
    subtasks = [item["subtask_completion"] for item in summary.values() if item["subtask_completion"] is not None]
    return {
        "macro_success_rate": mean(item["success_rate"] for item in summary.values()),
        "macro_subtask_completion": mean(subtasks) if subtasks else None,
        "tasks_with_subtasks": len(subtasks), "by_task": summary,
    }


def compare(directory, *, dry_run):
    names = ("harness", "vla")
    manifests = [json.loads((directory / name / "manifest.json").read_text()) for name in names]
    left, right = manifests
    if left["schedule"] != right["schedule"]:
        raise ValueError("Policy arms resolved different tasks, seeds, or prompts")
    for field in ("ambench", "runtime", "official_instruction_sha256", "harness_source_sha256"):
        if left[field] != right[field]:
            raise ValueError(f"Policy arms resolved different {field}")
    for field in ("controller", "platform", "env_profile", "asset_cache", "observation_profile", "environment",
                  "policy_hz", "video_cameras", "episode_length_s", "disturbance"):
        if left["config"].get(field) != right["config"].get(field):
            raise ValueError(f"Policy arms resolved different {field}")
    protocol = {
        "platform": "fa_hexa", "controller": "ik_pid", "env_profile": "FAHexa-Abs-PID",
        "observation_profile": "wrist_rgb", "policy_hz": 20, "disturbance": False,
    }
    config = left["config"]
    if (any(config.get(field) != value for field, value in protocol.items())
            or config.get("environment") or config.get("episode_length_s") is not None
            or right["config"].get("policy_options", {}).get("target_hz") != 20):
        raise ValueError("Run settings departed from the paired Table II preset")
    missing_prompts = sorted({row["task"] for row in left["schedule"] if row["prompt_source"] != "upstream_file"})
    observation_arms = {"harness": left["resources"], "vla": right["resources"]}
    harness_inputs, vla_inputs = observation_arms.values()
    same_camera_views = set(harness_inputs["rgb_cameras"]) == set(vla_inputs["rgb_cameras"])
    same_sensor_access = same_camera_views and not harness_inputs["renderer_depth_for_policy"]
    paper_inputs = same_sensor_access and harness_inputs["rgb_cameras"] == ["wrist"]
    report = {
        "status": "planned" if dry_run else "completed",
        "protocol": ("ambench_table2_matched_harness_vs_openpi" if paper_inputs
                     else "ambench_table2_environment_with_observation_overrides"),
        "paper": "https://arxiv.org/html/2609.00641v1#S4.T2",
        "episodes_per_arm": len(left["schedule"]),
        "official_prompt_unavailable": missing_prompts,
        "seed_origin": "paired sequence selected for this run",
        "openpi_checkpoint_id": right["config"]["policy_options"].get("id"),
        "protocol_config": protocol,
        "policy_observations_and_resources": observation_arms,
        "same_policy_sensor_access": same_sensor_access,
        "matches_paper_wrist_rgb_input": paper_inputs,
        "scope": "full" if len({row["task"] for row in left["schedule"]}) == 12
        and len(left["schedule"]) == 360 else "subset",
    }
    if not dry_run:
        results = [_groups(directory / name, manifest) for name, manifest in zip(names, manifests)]
        for key, episode in results[0].items():
            other = results[1][key]
            left_env, right_env = episode["environment"], other["environment"]
            comparison_fields = ENVIRONMENT_FIELDS if same_sensor_access else (
                field for field in ENVIRONMENT_FIELDS if field != "sensors"
            )
            mismatched = [field for field in comparison_fields
                          if field not in left_env or field not in right_env or left_env[field] != right_env[field]]
            if episode.get("success_protocol") != other.get("success_protocol") or mismatched:
                raise ValueError(f"Evaluation environment mismatch for {key}: {mismatched}")
            if set(episode["official_subtasks"]) != set(other["official_subtasks"]):
                raise ValueError(f"Official subtask fields differ for {key}")
        server_metadata = [entry.get("native_policy_metadata") for entry in results[1].values()]
        if any(metadata != server_metadata[0] for metadata in server_metadata):
            raise ValueError("VLA server metadata changed between rollouts")
        report["openpi_server_metadata"] = server_metadata[0]
        report["results"] = dict(zip(names, map(_macro, results)))
    (directory / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['status']}: {report['episodes_per_arm']} episodes per arm. {directory / 'comparison.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vla-url", help="AM-Bench-compatible OpenPI endpoint")
    parser.add_argument("--vla-id", help="served checkpoint identifier recorded in results")
    parser.add_argument("--cameras", nargs="+", choices=CAMERAS, help="shared policy cameras")
    parser.add_argument("--harness-cameras", nargs="+", choices=CAMERAS, help="override cameras for Harness")
    parser.add_argument("--vla-cameras", nargs="+", choices=CAMERAS, help="override cameras for VLA")
    parser.add_argument("--harness-depth-source", choices=("estimated", "sensor"), default="estimated")
    parser.add_argument("--depth-model", type=Path, help="local metric Depth Anything V2 checkpoint directory")
    parser.add_argument("--model", default="Qwen3-VL-8B-Instruct", help="Harness VLM checkpoint name")
    parser.add_argument("--use-vlm-service", action="store_true", help="use the configured Harness VLM service")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--tasks", nargs="+", help="optional bounded smoke subset")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = {}
    if args.vla_url:
        options["url"] = args.vla_url
    if args.vla_id:
        options["id"] = args.vla_id
    environment = dict(os.environ)
    if args.depth_model:
        environment["HARNESS_METRIC_DEPTH_MODEL"] = str(args.depth_model.expanduser().resolve())
    try:
        baselines.resolve({"benchmark": "ambench", "policy_options": options}, ROOT, policy="openpi")
        if not args.dry_run:
            if not args.vla_id:
                raise ValueError("--vla-id is required to identify the served checkpoint")
            baselines.require_policy_source({"policy": "openpi", "policy_options": options})
            depth = environment.get("HARNESS_METRIC_DEPTH_MODEL")
            if args.harness_depth_source == "estimated" and (
                not depth or not (Path(depth).expanduser() / "config.json").is_file()
            ):
                raise ValueError("--depth-model is required and must point to a local metric depth checkpoint")
        if args.output_dir:
            directory = args.output_dir.expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=False)
        else:
            runs = ROOT / "runs"
            runs.mkdir(exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="table2-", dir=runs))
        common = [str(ROOT / "scripts/evaluate.sh"), "--config", PAPER_CONFIG, "--repeats", str(args.repeats)]
        if args.tasks:
            common.extend(("--tasks", *args.tasks))
        if args.gpu is not None:
            common.extend(("--gpu", str(args.gpu)))
        if args.dry_run:
            common.append("--dry-run")
        harness = ["--depth-source", args.harness_depth_source]
        if not args.use_vlm_service:
            harness.extend(("--model", args.model))
        vla = [flag for key, name in (("url", "--policy-url"), ("id", "--policy-id"))
               if key in options for flag in (name, options[key])]
        for values, selected in ((harness, args.harness_cameras), (vla, args.vla_cameras)):
            selected = selected or args.cameras
            if selected:
                values.extend(("--cameras", *selected))
        for label, policy, extra in (("harness", "harness", harness), ("vla", "openpi", vla)):
            subprocess.run(
                [*common, "--high-level", policy, "--output-dir", str(directory / label), *extra],
                cwd=ROOT, env=environment, check=True,
            )
        compare(directory, dry_run=args.dry_run)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Table II comparison failed: {error}\n")


if __name__ == "__main__":
    main()
