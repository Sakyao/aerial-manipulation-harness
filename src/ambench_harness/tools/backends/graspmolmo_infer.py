"""Run the pinned M2T2 demo and GraspMolmo selector in their own Python environment."""

import argparse
import json
from pathlib import Path
import pickle
from time import monotonic
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

import demo
from graspmolmo.inference import grasp_predictor as gp
from graspmolmo.inference.utils import depth_to_pc, get_grasp_points


def candidates(folder, frame):
    # NVlabs/M2T2 README, real_world/00. The segmentation labels do not
    # restrict pick candidates. Keep all scene pixels and all five passes.
    meta = {"intrinsics": frame["intrinsics"], "camera_pose": frame["camera_pose"],
            "label_map": {"target": 1, "robot": 2, "table": 3}}
    with (folder / "meta_data.pkl").open("wb") as stream:
        pickle.dump(meta, stream)
    Image.fromarray(frame["rgb"]).save(folder / "rgb.png")
    Image.fromarray(frame["mask"].astype(np.uint8)).save(folder / "seg.png")
    np.save(folder / "depth.npy", frame["depth_m"])
    cfg = OmegaConf.load("M2T2-master/config.yaml")
    cfg.eval.checkpoint = "m2t2/m2t2.pth"
    cfg.eval.num_runs = 5
    cfg.eval.mask_thresh = .4
    if not (cfg.eval.world_coord and cfg.data.world_coord):
        raise ValueError("Expected the M2T2 world-frame demo configuration")
    _, out = demo.load_and_predict(str(folder), cfg)
    if not out["grasps"]:
        return np.empty((0, 4, 4)), np.empty(0)
    world = torch.cat(out["grasps"]).numpy()
    scores = torch.cat(out["grasp_confidence"]).numpy().reshape(-1)
    camera = (np.linalg.inv(meta["camera_pose"]) @ world).astype(np.float32)
    if camera.shape != (len(scores), 4, 4):
        raise ValueError("M2T2 pose/score mismatch")
    return camera, scores


class LocalMolmo(gp.GraspMolmo):
    """Use local verified weights and retain the upstream prompt and generation settings."""

    def __init__(self):
        root = Path("GraspMolmo").resolve()
        self.prompt_pfx = "Point to the grasp that would accomplish the following task: "
        kwargs = dict(trust_remote_code=True, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(str(root), **kwargs)
        self.gen_cfg = GenerationConfig(max_new_tokens=256, stop_strings="<|endoftext|>")
        # Leave space for visual activations on the simulator's GPU.
        budget = min(18 << 30, max(0, torch.cuda.mem_get_info()[0] - (4 << 30)))
        self.model = AutoModelForCausalLM.from_pretrained(
            str(root), torch_dtype="auto", device_map="auto" if budget else "cpu",
            max_memory={0: budget, "cpu": "60GiB"} if budget else None, **kwargs).eval()

    def _pred(self, image, task, verbosity=0):
        process = self.processor.process

        def batch(**kwargs):
            inputs = process(**kwargs)
            if inputs["input_ids"].ndim == 1:
                return {key: val.unsqueeze(0) for key, val in inputs.items()}
            return inputs

        with patch.object(self.processor, "process", batch), torch.inference_mode():
            self.raw = super()._pred(image, task, verbosity)
        return self.raw


def infer(folder, frame, seed, instruction):
    torch.manual_seed(seed)
    np.random.seed(seed)
    start = monotonic()
    poses, scores = candidates(folder, frame)
    result = dict(seed=seed, prompt=instruction, count=len(poses), idx=None,
                  m2t2_demo_s=monotonic() - start)
    if not len(poses):
        return result

    # Same upstream representative for every pose. Batch only the large
    # pose-by-cloud calculation and keep the author's global argmin/tie order.
    torch.cuda.empty_cache()
    image = Image.fromarray(frame["rgb"])
    intrinsic = frame["intrinsics"]
    cloud = depth_to_pc(frame["depth_m"], intrinsic)
    points = np.concatenate([get_grasp_points(cloud, poses[i:i+64])
                             for i in range(0, len(poses), 64)])
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = LocalMolmo()
    with patch.object(gp, "get_grasp_points", return_value=points):
        idx = model.pred_grasp(image, cloud, instruction, poses, intrinsic)
    point = gp.parse_point(model.raw, image.size)
    result.update(raw=model.raw, point=None if point is None else point.tolist(), idx=idx)
    if idx is not None:
        pixel = intrinsic @ points[idx]
        uv = pixel[:2] / pixel[2]
        result.update(T_cam=poses[idx].tolist(), score=float(scores[idx]),
                      uv=uv.tolist(), distance_px=float(np.linalg.norm(uv - point)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("instruction")
    args = parser.parse_args()
    with np.load(args.folder / "input.npz", allow_pickle=False) as data:
        choice = infer(args.folder, data, args.seed, args.instruction)
    (args.folder / "choice.json").write_text(json.dumps(choice, allow_nan=False))
