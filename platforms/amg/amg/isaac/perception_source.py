"""Onboard perception readout for the ESDF mapper.

Reads the front depth camera and the LiDAR from the Isaac scene and computes the sensor
world poses needed by nvblox. The poses are composed from the articulation root state
plus the static mount offsets: the IsaacLab sensor world-pose reads also exist, but the
Fabric backend leaves them frozen at the mount offset while the render follows the drone.
"""

import numpy as np


class IsaacPerceptionSource:
    def __init__(self, scene, cfg, cameraKey="front", lidarKey="lidar"):
        self.scene = scene
        self.cfg = cfg
        self.cameraKey = cameraKey
        self.lidarKey = lidarKey
        self.lidarProjector = None

    def hasCamera(self):
        try:
            self.scene[self.cameraKey]
            return True
        except (KeyError, AttributeError, TypeError):
            return False

    def hasLidar(self):
        try:
            self.scene[self.lidarKey]
            return True
        except (KeyError, AttributeError, TypeError):
            return False

    def cameraWorldPose(self, basePos, baseQuatWxyz):
        # Composed front-camera world pose (pos(3), quat_xyzw(4), ROS optical frame z-forward).
        # data.pos_w/quat_w_ros are NOT usable here: they stay frozen at the mount offset while
        # the render follows the drone (USD pose reads are stale with the Fabric backend), which
        # silently integrated every depth frame at the spawn pose and left the ESDF blind. The
        # articulation root state is always fresh, so compose base pose + static mount instead.
        from scipy.spatial.transform import Rotation

        cam = self.cfg.camera
        baseRot = Rotation.from_quat(
            [baseQuatWxyz[1], baseQuatWxyz[2], baseQuatWxyz[3], baseQuatWxyz[0]])
        pos = np.asarray(basePos, dtype=np.float64) + baseRot.apply(
            np.asarray(cam.frontOffset, dtype=np.float64))
        mount = Rotation.from_quat(np.asarray(cam.frontRot, dtype=np.float64))
        # OffsetCfg convention="world" camera axes (+X forward, +Z up) -> ROS optical (z forward,
        # x right, y down), the frame nvblox camera integration expects.
        rosConv = Rotation.from_matrix(np.array([[0.0, 0.0, 1.0],
                                                 [-1.0, 0.0, 0.0],
                                                 [0.0, -1.0, 0.0]]))
        quatRos = baseRot * mount * rosConv
        return pos, quatRos.as_quat()

    def lidarWorldPose(self, basePos, baseQuatWxyz):
        # Composed LiDAR world pose (pos(3), quat_xyzw(4)); same staleness workaround as
        # cameraWorldPose. The LiDAR frame matches base_link axes (+x forward, +y left, +z up,
        # see lidar_project.py) and the mount rotation is identity.
        from scipy.spatial.transform import Rotation

        baseRot = Rotation.from_quat(
            [baseQuatWxyz[1], baseQuatWxyz[2], baseQuatWxyz[3], baseQuatWxyz[0]])
        pos = np.asarray(basePos, dtype=np.float64) + baseRot.apply(
            np.asarray(self.cfg.lidar.offset, dtype=np.float64))
        return pos, baseRot.as_quat()

    def cameraDepth(self):
        output = self.scene[self.cameraKey].data.output
        tensor = output["depth"].torch
        frame = tensor[0].detach().cpu().numpy()
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        return np.ascontiguousarray(frame.astype(np.float32))

    def cameraRgb(self):
        # Same rendered frame as cameraDepth (both read the latest sensor output). IsaacLab
        # returns float RGB in [0, 1]; convert once here so detectors see a plain uint8 image.
        output = self.scene[self.cameraKey].data.output
        tensor = output["rgb"].torch
        frame = tensor[0].detach().cpu().numpy()
        if frame.ndim == 4:
            frame = frame[0]
        frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0.0, 1.0) * 255.0
            frame = frame.astype(np.uint8)
        return np.ascontiguousarray(frame)

    def cameraIntrinsics(self):
        # Pinhole intrinsics of the front camera, matching EsdfMap.buildMapper's focal
        # calculation (focal_length and aperture are both in cm in PinholeCameraCfg).
        camera = self.cfg.camera
        aperture = float(getattr(camera, "aperture", 20.955))
        width = int(camera.frontRgbWidth)
        height = int(camera.frontRgbHeight)
        fu = float(camera.frontFocalLength) / aperture * width
        fv = fu
        return (fu, fv, 0.5 * width, 0.5 * height, width, height)

    def lidarPointsWorld(self):
        hits = self.scene[self.lidarKey].data.ray_hits_w.torch[0].detach().cpu().numpy()
        mask = np.isfinite(hits).all(axis=1)
        return hits[mask]

    def buildLidarProjector(self):
        from amg.core.perception.lidar_project import LidarProjector, LidarProjectorConfig

        lidar = self.cfg.lidar
        cfg = LidarProjectorConfig()
        cfg.numAzimuth = int(round(360.0 / max(lidar.horizontalRes, 1e-6)))
        if cfg.numAzimuth % 2 != 0:
            cfg.numAzimuth += 1
        cfg.numElevation = int(lidar.channels)
        lo, hi = float(lidar.verticalFovRange[0]), float(lidar.verticalFovRange[1])
        if getattr(self.cfg.avoidance, "lidarAsymmetric", False):
            # Match the real beam envelope so every channel maps 1:1 onto its grid row
            # (paired with Sensor.from_lidar_asymmetric; zero quantization error).
            cfg.minElevationRad = np.deg2rad(lo)
            cfg.maxElevationRad = np.deg2rad(hi)
        else:
            # Project into a symmetric envelope that covers the configured (possibly
            # asymmetric) FOV: the symmetric nvblox_torch LiDAR constructor only takes a
            # total vertical FOV, so the grid is centered on zero.
            span = max(abs(lo), abs(hi))
            cfg.minElevationRad = -np.deg2rad(span)
            cfg.maxElevationRad = np.deg2rad(span)
        cfg.maxRange = float(lidar.maxDistance)
        cfg.minValidRange = 0.3
        self.lidarProjector = LidarProjector(cfg)
        return self.lidarProjector