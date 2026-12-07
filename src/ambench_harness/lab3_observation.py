"""Convert Lab 3 camera and robot data to the shared policy interface."""

import numpy as np
from scipy.spatial.transform import Rotation

from ambench.lab3_io import as_tensor
from ambench_learn.policies.vlm_tools.skills import Observation
from ambench_learn.policies.vlm_tools.vision import View


def to_numpy(value):
    return as_tensor(value).detach().cpu().numpy()


def read_robot(env, raw, jaw_command):
    state = raw["policy"][0]
    orientation = env.robot_io.link_to_command_quat(state["ee_quat"].reshape(1, 4))[0]
    pose = np.r_[to_numpy(state["ee_pos"]), to_numpy(orientation), jaw_command]
    return Observation(pose, float(state["gripper_width"].reshape(-1)[0]))


def read_views(env, *, cameras=("wrist", "front"), metric_depth=None):
    origin = to_numpy(as_tensor(env.scene.env_origins)[0])
    views = {}
    mounted = {"wrist": env.ee_camera, "front": env.base_camera}
    for name in cameras:
        camera = mounted[name]
        if camera is None:
            continue
        data = camera.data
        frame = int(as_tensor(camera.frame)[0])
        if not frame or "rgb" not in data.output:
            continue
        rgb = to_numpy(as_tensor(data.output["rgb"])[0, ..., :3])
        if rgb.dtype != np.uint8:
            rgb = np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
        if metric_depth is not None:
            depth = metric_depth(rgb, (name, frame))
        elif "distance_to_image_plane" in data.output:
            depth = to_numpy(as_tensor(data.output["distance_to_image_plane"])[0]).squeeze()
        else:
            continue
        intrinsic = to_numpy(as_tensor(data.intrinsic_matrices)[0])
        if not np.isfinite(intrinsic).all() or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0:
            continue
        # Isaac Lab 3 camera poses use XYZW. The policy consumes a rotation matrix.
        optical = Rotation.from_quat(to_numpy(as_tensor(data.quat_w_ros)[0])).as_matrix()
        views[name] = View(rgb, depth, intrinsic, to_numpy(as_tensor(data.pos_w)[0]) - origin, optical)
    return views
