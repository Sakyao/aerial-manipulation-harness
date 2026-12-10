"""Train π0.5 LoRA and serve a checkpoint with either benchmark's OpenPI protocol."""

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import os
from pathlib import Path
from shutil import copyfile
import shlex
import subprocess
import sys

CONFIGS = {
    "air-vla": ("pi05_airvla_meat", "local/airvla_meat_train", "pi05_meat_lora", 12),
    "ambench": ("pi05_am_bench_multitask_openpi_original_20hz_h50_ee_local_relative",
                "am_bench/lemon_openpi_20hz_ee_local_relative", "pi05_lemon_lora", 8),
}


def lora_model(model):
    return replace(model, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")


def training_config(base, benchmark, work_dir, checkpoint, dataset):
    from flax import nnx
    from openpi.shared import nnx_utils
    from openpi.training import weight_loaders

    _, _, name, _ = CONFIGS[benchmark]
    return replace(
        base, name=name, exp_name="base-ft-v1", model=lora_model(base.model),
        data=replace(base.data, repo_id=dataset),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(checkpoint / "params")),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lora.*")), ema_decay=None,
        seed=62102, fsdp_devices=1, batch_size=1, num_workers=0, num_train_steps=3000,
        lr_schedule=replace(base.lr_schedule, warmup_steps=100, decay_steps=3000),
        log_interval=10, save_interval=1000, keep_period=None, wandb_enabled=False,
        assets_base_dir=str(work_dir / "assets"), checkpoint_base_dir=str(work_dir / "checkpoints"),
    )


def read_stats(path, action_dim):
    from openpi.shared import normalize

    data = path.read_bytes()
    statistics = normalize.deserialize_json(data.decode("utf-8"))
    for name, dimension in (("state", 8), ("actions", action_dim)):
        if name not in statistics or statistics[name].mean.shape != (dimension,):
            raise ValueError(f"Expected {dimension} values in {name} normalization statistics")
    return statistics, hashlib.sha256(data).hexdigest()


def train(args, base, dataset):
    if not (args.checkpoint / "params").is_dir():
        raise ValueError("LoRA training requires the JAX checkpoint directory containing params/")
    if not (args.dataset_root / dataset / "meta/info.json").is_file():
        raise ValueError(f"Prepared LeRobot training dataset missing at {args.dataset_root / dataset}")
    config = training_config(base, args.benchmark, args.work_dir, args.checkpoint, dataset)
    print(f"{config.name} · {dataset} · {config.num_train_steps} steps · batch {config.batch_size}")
    print(f"LoRA checkpoint destination {config.checkpoint_dir}")
    if args.dry_run:
        return
    target = config.assets_dirs / dataset / "norm_stats.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.norm_stats != target.resolve():
        copyfile(args.norm_stats, target)
    from scripts.train import main as openpi_train

    openpi_train(config)


def train_official(args, config_name, dataset):
    """Invoke AM-Bench's pinned full-parameter OpenPI recipe."""
    if not (args.checkpoint / "model.safetensors").is_file():
        raise ValueError("The official AM-Bench PyTorch trainer requires model.safetensors")
    if not (args.dataset_root / dataset / "meta/info.json").is_file():
        raise ValueError(f"Prepared LeRobot training dataset missing at {args.dataset_root / dataset}")
    if importlib.util.find_spec("scripts.train_pytorch") is None:
        raise ValueError("Use the AM-Bench pinned OpenPI checkout with scripts.train_pytorch")
    if args.nproc < 1:
        raise ValueError("--nproc must be at least one")
    assets = args.work_dir / "assets"
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
        f"--nproc_per_node={args.nproc}", "-m", "scripts.train_pytorch", config_name,
        "--exp-name", args.exp_name, "--pytorch-weight-path", str(args.checkpoint),
        "--assets-base-dir", str(assets), "--checkpoint-base-dir", str(args.work_dir / "checkpoints"),
        "--data.repo-id", dataset, "--batch-size", "32", "--num-train-steps", "10000",
        "--num-workers", "2", "--save-interval", "5000", "--no-resume", "--no-overwrite", "--no-wandb-enabled",
    ]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        target = assets / config_name / dataset / "norm_stats.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.norm_stats != target.resolve():
            copyfile(args.norm_stats, target)
        subprocess.run(command, check=True)


def serve(args, base, stats, stats_sha):
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    base_name, _, _, _ = CONFIGS[args.benchmark]
    fine_tuned = args.weights != "base"
    checkpoint_id = args.checkpoint_id if fine_tuned else "pi05_base"
    if fine_tuned and (not checkpoint_id or checkpoint_id == "pi05_base"):
        raise ValueError("Supply a distinct --checkpoint-id for fine-tuned weights")
    if not fine_tuned and args.checkpoint_id not in (None, "pi05_base"):
        raise ValueError("The base checkpoint is identified as pi05_base")
    if args.weights == "lora":
        base = replace(base, model=lora_model(base.model))
    policy = policy_config.create_trained_policy(base, args.checkpoint, norm_stats=stats)
    metadata = {**policy.metadata, "checkpoint_id": checkpoint_id, "norm_stats_sha256": stats_sha}
    if args.benchmark == "air-vla":
        metadata.update(action_semantics="airvla_hybrid_12d", fine_tuned_on_air_vla=fine_tuned)
    else:
        metadata.update(ambench_openpi_config=base_name, fine_tuned_on_ambench=fine_tuned)
    print(metadata, flush=True)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    for operation in ("train", "train-official", "serve"):
        mode = sub.add_parser(operation)
        mode.add_argument("--benchmark", choices=("ambench",) if operation == "train-official" else CONFIGS.keys(),
                          required=True)
        mode.add_argument("--checkpoint", type=Path, required=True, help="Local OpenPI checkpoint directory")
        mode.add_argument("--norm-stats", type=Path, required=True, help="Dataset-specific norm_stats.json")
        if operation != "serve":
            mode.add_argument("--dataset-root", type=Path, required=True, help="HF_LEROBOT_HOME for prepared data")
            mode.add_argument("--dataset", help="Override the training dataset repo ID")
            mode.add_argument("--work-dir", type=Path, required=True, help="Directory for assets and checkpoints")
            mode.add_argument("--dry-run", action="store_true")
            if operation == "train-official":
                mode.add_argument("--nproc", type=int, default=1, help="PyTorch workers on this node")
                mode.add_argument("--exp-name", default="ambench-full-ft")
        else:
            mode.add_argument("--weights", choices=("base", "lora", "full"), required=True)
            mode.add_argument("--checkpoint-id")
            mode.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    args.norm_stats = args.norm_stats.resolve()
    if not args.checkpoint.is_dir():
        parser.error(f"OpenPI checkpoint directory missing: {args.checkpoint}")
    if args.operation != "serve":
        args.work_dir = args.work_dir.resolve()
        args.dataset_root = args.dataset_root.resolve()
        os.environ["HF_LEROBOT_HOME"] = str(args.dataset_root)
        os.environ.setdefault("WANDB_MODE", "disabled")
    from openpi.training import config as openpi_config

    base_name, default_dataset, _, action_dim = CONFIGS[args.benchmark]
    try:
        statistics, digest = read_stats(args.norm_stats, action_dim)
        base = openpi_config.get_config(base_name)
        if args.operation == "train":
            train(args, base, args.dataset or default_dataset)
        elif args.operation == "train-official":
            train_official(args, base_name, args.dataset or "am_bench/multitask_openpi_original_20hz_ee_local_relative")
        else:
            serve(args, base, statistics, digest)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
