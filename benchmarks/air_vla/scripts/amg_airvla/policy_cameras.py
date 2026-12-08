"""Expose the four AIR-VLA training views in the Quad Panda physics runtime."""

import numpy as np
from scipy.spatial.transform import Rotation


def training_camera_configs(scene_path, robot_path):
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg
    from pxr import Usd, UsdGeom
    from vla_evaluator_final import CAMERAS

    source_stage = Usd.Stage.Open(str(scene_path))
    if source_stage is None:
        raise ValueError(f"Could not open AIR-VLA cameras from {scene_path}")
    mounts = {"cam_high": "chassis", "cam_right_wrist": "panda_hand"}
    cache = UsdGeom.XformCache()
    configs = {}
    for name, (_, source_path) in CAMERAS.items():
        source = UsdGeom.Camera(source_stage.GetPrimAtPath(source_path))
        if not source:
            raise ValueError(f"Missing AIR-VLA camera {source_path} in {scene_path}")

        parent = mounts.get(name)
        if parent:
            matrix = UsdGeom.Xformable(source).GetLocalTransformation()
            target = f"{robot_path}/Geometry/{parent}/TrainingCamera"
        else:
            matrix = cache.GetLocalToWorldTransform(source.GetPrim())
            target = f"/World/envs/env_0/{name}"
        transform = np.asarray(matrix).T
        quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat()
        configs[name] = CameraCfg(
            prim_path=target,
            update_period=0.,
            width=640,
            height=480,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(
                focal_length=source.GetFocalLengthAttr().Get(),
                horizontal_aperture=source.GetHorizontalApertureAttr().Get(),
                vertical_aperture=source.GetVerticalApertureAttr().Get(),
                horizontal_aperture_offset=source.GetHorizontalApertureOffsetAttr().Get(),
                vertical_aperture_offset=source.GetVerticalApertureOffsetAttr().Get(),
                clipping_range=tuple(source.GetClippingRangeAttr().Get()),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=tuple(transform[:3, 3]), rot=tuple(quaternion), convention="opengl"),
            update_latest_camera_pose=True,
        )
    return configs
