"""GraspGen Panda poses through the shared depth and grasp execution contracts."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..contracts import ToolUnavailable
from .grasp import cloud_from_view, plan_ranked_grasps, register_grasp_backend, require_target_depth

# Upstream Panda hand: +Z approaches, +X closes. Harness: +X approaches, +Y closes.
PANDA_TOOL_OFFSET_M = .065


def pack_grasps(transforms, scores, contact_offset_m):
    if transforms.shape != (len(scores), 4, 4) or scores.ndim != 1:
        raise ValueError("GraspGen returned invalid transform or score shapes")
    frames = transforms[:, :3, [2, 0, 1]]
    # The inference poses are in the manufacturer's hand-base frame. Find
    # the requested contact reference along the published approach axis.
    tip = transforms[:, :3, 3] + contact_offset_m * frames[:, :, 0]
    return np.column_stack((tip, frames.reshape(-1, 9), scores, np.full(len(scores), np.nan)))


class GraspGen:
    def __init__(self, options, seed):
        self.root = Path(options["cwd"])
        self.checkpoint = Path(options["checkpoint"])
        self.dependencies = Path(options["python_path"])
        self.seed = seed
        self.retarget_panda_tcp = options.get("retarget_panda_tcp", False)
        if not (self.root / "grasp_gen" / "grasp_server.py").is_file() or not self.checkpoint.is_file():
            raise RuntimeError("GraspGen requires the author's repository and Panda model configuration")

    def plan(self, args, context):
        name = args["target"]
        reading = context.target_observations[name]
        view = reading.view
        landmark = context.landmarks[name]
        points, rows, cols = cloud_from_view(view)
        if reading.mask is None:
            raise ToolUnavailable("graspgen_requires_target_mask")
        target = require_target_depth(points, reading.mask[rows, cols], context)
        with TemporaryDirectory(prefix="ambench-graspgen-") as directory:
            folder = Path(directory)
            source = folder / "target.npy"
            result = folder / "grasps.npz"
            np.save(source, target.astype(np.float32), allow_pickle=False)
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(
                (str(self.dependencies), str(self.root), os.environ.get("PYTHONPATH", "")))}
            started = monotonic()
            process = subprocess.run(
                [sys.executable, "-m", "ambench_harness.tools.backends.graspgen", "--infer",
                 str(source), str(result), str(self.checkpoint), "--seed", str(self.seed)],
                cwd=self.root, env=env, capture_output=True, text=True, timeout=180, check=False,
            )
            if process.stdout:
                print(process.stdout, flush=True)
            if process.returncode:
                raise RuntimeError(f"GraspGen inference failed with code {process.returncode}: {process.stderr}")
            with np.load(result, allow_pickle=False) as raw:
                # On Panda this cancels the executor's fingertip offset and
                # preserves the authored hand base plus the benchmark's tool offset.
                contact_offset = (float(raw["panda_tcp_offset_m"]) if self.retarget_panda_tcp
                                  else PANDA_TOOL_OFFSET_M + context.gripper.tip_offset[0])
                poses = pack_grasps(raw["transforms"], raw["scores"], contact_offset)
                antipodal = bool(raw["symmetric_antipodal"].item())
                context.diagnostics.update(
                    graspgen_model_inference_s=float(raw["inference_s"]),
                    graspgen_filtered_target_points=int(raw["filtered_target_points"]),
                    graspgen_gripper="franka_panda",
                    graspgen_retargeted=self.retarget_panda_tcp,
                )
        return plan_ranked_grasps(poses, view, context, landmark.camera, "graspgen",
                                  monotonic() - started, predicts_width=False, antipodal_roll=antipodal)


def register(registry, name, options, device, seed):
    adapter = GraspGen(options, seed)
    register_grasp_backend(registry, name, "Official GraspGen diffusion model for the Panda hand.", adapter.plan)


def infer(source, output, checkpoint, seed):
    import torch
    from grasp_gen.grasp_server import GraspGenSampler, load_grasp_cfg
    from grasp_gen.robot import load_default_gripper_config
    from grasp_gen.utils.point_cloud_utils import point_cloud_outlier_removal

    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = load_grasp_cfg(checkpoint)
    if cfg.data.gripper_name != "franka_panda":
        raise ValueError("The AIR-VLA GraspGen adapter uses the official Franka Panda checkpoint")
    sampler = GraspGenSampler(cfg)
    target = np.load(source, allow_pickle=False)
    centre = target.mean(axis=0)
    filtered, _ = point_cloud_outlier_removal(torch.from_numpy(target - centre))
    torch.cuda.synchronize()
    started = monotonic()
    # The object demo's diffusion option uses the author's score threshold
    # and sampling budget. Let the upstream sampler handle resampling.
    if len(filtered):
        transforms, scores = sampler.run_inference(
            filtered.numpy(), sampler, grasp_threshold=0.8, num_grasps=200,
        )
        poses = transforms.detach().cpu().numpy().reshape(-1, 4, 4)
        poses[:, :3, 3] += centre
        scores = scores.detach().cpu().numpy().reshape(-1)
    else:
        poses = np.empty((0, 4, 4), dtype=np.float32)
        scores = np.empty(0, dtype=np.float32)
    torch.cuda.synchronize()
    elapsed = monotonic() - started
    panda = load_default_gripper_config(cfg.data.gripper_name)
    np.savez(output, transforms=poses, scores=scores, inference_s=elapsed,
             filtered_target_points=len(filtered), panda_tcp_offset_m=abs(panda["depth"]),
             symmetric_antipodal=panda.get("symmetric_antipodal", False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer", nargs=3, metavar=("POINTS", "OUTPUT", "CONFIG"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    arguments = parser.parse_args()
    infer(*arguments.infer, arguments.seed)
