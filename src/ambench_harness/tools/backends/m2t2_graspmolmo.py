"""M2T2 + GraspMolmo: execute the single original selection, without reranking."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..contracts import ToolUnavailable
from .grasp import plan_ranked_grasps, register_grasp_backend

M2T2_CENTER_M = .1034  # m2t2/action_decoder.py: build_6d_grasp
PANDA_TCP_M = .065     # panda_hand to the AIR-VLA controller frame


def load_choice(directory, seed, instruction, checksum):
    """Replay only a matching, frozen observation. Never infer a scene from a filename."""
    if not checksum:
        raise ValueError("GraspMolmo replay requires a frozen observation checksum")
    matches = []
    for path in directory.glob(f"*-{seed}.json"):
        choice = json.loads(path.read_text())
        if (choice["ref_sha256"] == checksum and choice["seed"] == seed
                and choice["prompt"] == instruction):
            matches.append(choice)
    if len(matches) != 1:
        raise ValueError(f"Expected one GraspMolmo choice for seed {seed}, got {len(matches)}")
    return matches[0]


def infer(root, reading, seed, instruction):
    view = reading.view
    if view.depth is None:
        raise ToolUnavailable("graspmolmo_requires_metric_depth")
    transform = np.eye(4)
    transform[:3, :3] = view.optical_to_local
    transform[:3, 3] = view.origin
    mask = reading.mask if reading.mask is not None else np.zeros_like(view.depth, dtype=bool)
    worker = Path(__file__).with_name("graspmolmo_infer.py")
    with TemporaryDirectory(prefix="graspmolmo-") as directory:
        folder = Path(directory)
        np.savez(folder / "input.npz", rgb=view.rgb, depth_m=view.depth,
                 intrinsics=view.intrinsic, camera_pose=transform, mask=mask)
        # Isolate the author's PyTorch stack from Isaac Sim. Only the trusted
        # model installation supplies env.sh. No task text enters shell code.
        subprocess.run(["bash", "-ec", 'source ./env.sh; exec python "$@"',
                        "graspmolmo", str(worker), str(folder), str(seed), instruction],
                       cwd=root, check=True)
        return json.loads((folder / "choice.json").read_text())


def grasp_row(choice, hand, platform):
    index = choice["idx"]
    if index is None:
        raise ToolUnavailable("m2t2_no_candidate" if not choice["count"] else "graspmolmo_no_point")
    pose = np.asarray(choice["T_cam"], dtype=float)
    if (type(index) is not int or not 0 <= index < choice["count"]
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])):
        raise ValueError("Invalid GraspMolmo candidate index or transform")
    # M2T2 +Z approaches, +X closes. Harness +X approaches, +Y closes.
    axes = pose[:3, [2, 0, 1]]
    offset = PANDA_TCP_M if platform == "quad_panda" else M2T2_CENTER_M - hand.center
    tcp = pose[:3, 3] + offset * axes[:, 0]
    tip = tcp + axes @ np.asarray(hand.tip_offset)
    return np.r_[tip, axes.ravel(), choice["score"], np.nan], offset


def register(registry, name, options, device, seed):
    platform = options["platform"]
    if platform not in ("quad_panda", "fa_hexa"):
        raise ValueError("GraspMolmo requires a calibrated Quad Panda or FA-Hexa")
    cache = Path(options["_choices"]) if options.get("_choices") else None
    if cache is None:
        root = os.environ.get("GRASPMOLMO_ROOT")
        if not root or not Path(root).is_absolute() or not (Path(root) / "env.sh").is_file():
            raise ValueError("Set GRASPMOLMO_ROOT to the absolute path of the trusted M2T2 + GraspMolmo installation")

    def plan(args, context):
        target = args["target"]
        reading = context.target_observations[target]
        diagnostics = context.diagnostics
        if not context.instruction:
            raise ValueError("GraspMolmo requires the current task instruction")
        if context.execution.get("orientation", "legacy") != "legacy":
            raise ValueError("GraspMolmo executes the original candidate orientation")
        start = monotonic()
        if cache is not None:
            choice = load_choice(cache, seed, context.instruction, diagnostics.get("observation_sha256"))
        else:
            choice = infer(root, reading, seed, context.instruction)
        elapsed = monotonic() - start
        diagnostics.update(graspmolmo=choice, candidate_count=choice["count"],
                           graspmolmo_mode="replay" if cache else "live",
                           candidate_generation_wall_s=elapsed)
        row, offset = grasp_row(choice, context.gripper, platform)
        steps = plan_ranked_grasps(row[None], reading.view, context,
                                   context.landmarks[target].camera, name, elapsed,
                                   predicts_width=False, antipodal_roll=False)
        diagnostics["candidate_count"] = choice["count"]
        diagnostics["selected_grasp"].update(original_candidate_index=choice["idx"],
                                             source_to_tcp_m=offset, source_grasp_depth_m=M2T2_CENTER_M)
        return steps

    register_grasp_backend(registry, name, "M2T2 + GraspMolmo", plan)
