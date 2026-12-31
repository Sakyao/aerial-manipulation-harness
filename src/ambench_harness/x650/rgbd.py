"""Isaac Lab 3 wrist snapshots and optional overview frames for one X650.

The independent wrist sensor is moved to the measured URDF optical frame
immediately before exposure. Rendering does not advance the physics clock.
"""
import numpy as np
from scipy.spatial.transform import Rotation

SEGMENTATION = "instance_id_segmentation_fast"
WRIST_SIZE = 384
FOCAL_MM = 19.6
APERTURE_MM = 20.955


def wrist_intrinsics():
    """Nominal square-pixel intrinsics of the simulated wrist camera."""
    f = WRIST_SIZE * FOCAL_MM / APERTURE_MM
    c = WRIST_SIZE / 2
    return np.array([[f, 0., c], [0., f, c], [0., 0., 1.]])


def configure(cfg, *, overview=False, instance=True):
    """Add sensors to an InteractiveSceneCfg before constructing the scene."""
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    # The URDF supplies extrinsics. Use the benchmark's pinhole model
    # until real wrist-camera intrinsics have been calibrated.
    cfg.wrist = CameraCfg(
        prim_path="/World/envs/env_0/WristRGBD", update_period=0., width=WRIST_SIZE, height=WRIST_SIZE,
        data_types=["rgb", "distance_to_image_plane"] + ([SEGMENTATION] if instance else []),
        depth_clipping_behavior="zero", colorize_instance_id_segmentation=False,
        update_latest_camera_pose=True,
        spawn=PinholeCameraCfg(focal_length=FOCAL_MM, horizontal_aperture=APERTURE_MM,
                               focus_distance=400., clipping_range=(.01, 1000.)))
    if overview:
        cfg.overview = CameraCfg(
            prim_path="/World/envs/env_0/Overview", update_period=0., width=960, height=720,
            data_types=["rgb"], spawn=PinholeCameraCfg(focal_length=20., horizontal_aperture=20.955))


def wrist_pose(model, state):
    """World-from-optical homogeneous transform (right, down, forward)."""
    position, rotation, _, _, arm, _, _ = state
    base = np.eye(4)
    base[:3, :3] = rotation
    base[:3, 3] = position
    return base @ model.fk(arm=arm)["wrist_camera_optical_link"]


def _first(value):
    """Own a copy of env 0, even when the sensor reuses CPU buffers."""
    item = getattr(value, "torch", value)
    if isinstance(item, np.ndarray):
        return item[0].copy()
    if not hasattr(item, "detach"):
        import warp as wp
        item = wp.to_torch(item)
    return item[0].detach().cpu().numpy().copy()


def _rgb(data):
    rgb = _first(data.output["rgb"])[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.rint(np.clip(rgb, 0., 1.) * 255).astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _instance(data, target, depth):
    metadata = data.info[0] if isinstance(data.info, (list, tuple)) else data.info
    labels = (metadata.get(SEGMENTATION) or {}).get("idToLabels")
    if labels is None:
        raise RuntimeError("Wrist camera missing renderer instance path mapping")
    sources = [int(k) for k, path in labels.items()
               if isinstance(path, str) and (path == target or path.startswith(target + "/"))]
    ids = _first(data.output[SEGMENTATION]).squeeze()
    if ids.shape != depth.shape:
        raise RuntimeError("Wrist instance IDs and axial depth have different image dimensions")
    return np.isin(ids, sources)


def _target_mask(data, target, depth):
    return _instance(data, target, depth) & np.isfinite(depth) & (depth > 0.)


def snapshot(sim, scene, model, state, target="/World/stock", *, renders=8, record_instance=False):
    """Render at one measured state. Pass target=None to skip instance lookup entirely."""
    sensor = scene["wrist"]
    expected = wrist_pose(model, state)
    # Lab 3 uses XYZW and the ROS optical convention matches the URDF.
    quat = Rotation.from_matrix(expected[:3, :3]).as_quat()
    sensor.set_world_poses(expected[None, :3, 3].astype(np.float32),
                           quat[None].astype(np.float32), convention="ros")
    if renders < 1:
        raise ValueError("A snapshot needs at least one render")
    for _ in range(renders):
        sim.render()
        sensor.update(0., force_recompute=True)
    data = sensor.data
    frame = int(_first(sensor.frame))
    if frame < 1:
        raise RuntimeError("Wrist sensor did not render")
    actual = np.eye(4)
    actual[:3, 3] = _first(data.pos_w)
    actual[:3, :3] = Rotation.from_quat(_first(data.quat_w_ros)).as_matrix()
    if not np.allclose(actual, expected, atol=1.e-4, rtol=0.):
        raise RuntimeError(f"Wrist optical pose differs from measured FK: {actual} vs {expected}")
    intrinsic = _first(data.intrinsic_matrices)
    if (intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all()
            or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0.):
        raise RuntimeError("Invalid wrist camera intrinsics")
    rgb = _rgb(data)
    depth = _first(data.output["distance_to_image_plane"]).squeeze().astype(np.float32, copy=False)
    if depth.shape != rgb.shape[:2]:
        raise RuntimeError("Wrist RGB and axial depth have different image dimensions")
    result = dict(rgb=rgb, depth=depth)
    if target is not None:
        instance = _instance(data, target, depth)
        result["mask"] = instance & np.isfinite(depth) & (depth > 0.)
        if record_instance:
            # Expert QA must detect missing depth even at the silhouette.
            # The visible instance is derived from the very same render.
            result["instance"] = instance
    result.update(K=intrinsic, camera_to_world=actual, frame=frame)
    return result


def aim_overview(scene, receiver="tray"):
    """Place the optional overview at the fixed benchmark station after scene reset."""
    from ..unified.missions import OVERVIEWS

    eye, focus = OVERVIEWS[receiver]
    scene["overview"].set_world_poses_from_view(np.asarray([eye]), np.asarray([focus]))


def overview_frame(sim, scene):
    """Return one RGB frame at the caller's current physics tick."""
    sim.render()
    sensor = scene["overview"]
    sensor.update(0., force_recompute=True)
    return _rgb(sensor.data)
