"""nvblox-backed Euclidean signed distance field for obstacle avoidance.

A thin wrapper around ``nvblox_torch`` that fuses the onboard depth camera and LiDAR
measurements into a signed distance field held on the GPU, and answers distance/gradient
queries for the planner and the MPC.

The map is maintained in the *world* frame (nvblox stores everything in the layer frame;
we pass world-frame sensor poses) and the query interface takes world-frame points.
"""


class EsdfMapConfig:
    voxelSize = 0.05
    maxEsdfDistance = 2.5
    maxIntegrationDistanceCamera = 5.0
    maxIntegrationDistanceLidar = 10.0
    truncationDistanceVox = 4.0
    maxWeight = 5.0
    # nvblox weighting mode name; None keeps the upstream kInverseSquareWeight default.
    weightingMode = None
    minWeight = 1e-4
    maxSiteDistanceVox = 1.0
    lidarMinValidRange = 0.3
    unknownDistance = 10.0
    # Numerical-stability floor only: self-returns from the robot's own body are handled by the
    # geometric self-mask (see EsdfMap.maskSelfSpheres), so this stays small to keep real
    # near-field obstacles.
    cameraMinRange = 0.1
    # Self-mask hybrid split: spheres whose projected disc radius exceeds this many pixels use
    # the exact broadcast path; smaller ones (overlay dots) use the scatter+dilate path.
    scatterMaxDiscPx = 14


class EsdfMap:
    def __init__(self, cfg, device="cuda"):
        self.cfg = cfg
        self.device = device
        self.mapper = None
        self.cameraSensor = None
        self.lidarSensor = None
        self.cameraIntrinsics = None
        self.available = False

    def buildMapper(self, cameraFu=None, cameraFv=None, cameraCu=None, cameraCv=None, cameraWidth=None, cameraHeight=None,
                    lidarAzimuth=None, lidarElevation=None, lidarVerticalFovRad=None,
                    lidarMinBelowRad=None, lidarMaxAboveRad=None):
        # Imports are deferred so the module stays importable without nvblox/torch present
        # (e.g. for unit tests of the planner that only touch the query interface).
        from nvblox_torch.mapper import Mapper
        from nvblox_torch.mapper_params import MapperParams
        from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
        from nvblox_torch.sensor import Sensor

        params = MapperParams()
        projective = params.get_projective_integrator_params()
        # Property names mirror the wrapped C++ getters (full parameter names).
        projective.projective_integrator_max_integration_distance_m = self.cfg.maxIntegrationDistanceCamera
        projective.lidar_projective_integrator_max_integration_distance_m = self.cfg.maxIntegrationDistanceLidar
        projective.projective_integrator_truncation_distance_vox = self.cfg.truncationDistanceVox
        projective.projective_integrator_max_weight = self.cfg.maxWeight
        if self.cfg.weightingMode is not None:
            projective.projective_integrator_weighting_mode = self.cfg.weightingMode
        params.set_projective_integrator_params(projective)

        esdf = params.get_esdf_integrator_params()
        esdf.esdf_integrator_max_distance_m = self.cfg.maxEsdfDistance
        esdf.esdf_integrator_min_weight = self.cfg.minWeight
        esdf.esdf_integrator_max_site_distance_vox = self.cfg.maxSiteDistanceVox
        params.set_esdf_integrator_params(esdf)

        self.mapper = Mapper(self.cfg.voxelSize, ProjectiveIntegratorType.TSDF, params)
        if cameraFu is not None:
            self.cameraSensor = Sensor.from_camera(cameraFu, cameraFv, cameraCu, cameraCv, cameraWidth, cameraHeight)
            # Sensor wraps a C++ object with no Python-side accessor, so keep the intrinsics
            # here for the pinhole projection in maskSelfSpheres.
            self.cameraIntrinsics = (float(cameraFu), float(cameraFv), float(cameraCu), float(cameraCv),
                                     int(cameraWidth), int(cameraHeight))
        if lidarAzimuth is not None:
            if lidarMinBelowRad is not None and lidarMaxAboveRad is not None:
                # Asymmetric envelope matching the real beam pattern: the lowest beam sits
                # `lidarMinBelowRad` below zero elevation, the highest `lidarMaxAboveRad`
                # above it (both passed positive, as the nvblox ctor documents).
                self.lidarSensor = Sensor.from_lidar_asymmetric(
                    lidarAzimuth, lidarElevation, lidarMinBelowRad, lidarMaxAboveRad,
                    self.cfg.lidarMinValidRange)
            else:
                self.lidarSensor = Sensor.from_lidar(lidarAzimuth, lidarElevation, lidarVerticalFovRad,
                                                     self.cfg.lidarMinValidRange)
        self.available = True
        return self

    def integrateDepth(self, depthFrame, sensorPosWorld, sensorQuatWorld, sensor="camera", selfSpheres=None):
        # depthFrame: HxW float32 meters (torch, cuda). Pose: sensor->world, quat (w,x,y,z).
        # selfSpheres: optional Nx4 world-frame (x, y, z, radius) bounding spheres of the robot
        # body; camera returns falling inside a sphere's projected disc are masked out.
        if not self.available:
            return
        if sensor == "camera" and self.cameraSensor is None:
            return
        if sensor == "lidar" and self.lidarSensor is None:
            return
        frame = self.prepareDepth(depthFrame)
        if selfSpheres is not None and len(selfSpheres) > 0 and sensor == "camera":
            frame = self.maskSelfSpheres(frame, selfSpheres, sensorPosWorld, sensorQuatWorld)
        pose = self.poseMatrix(sensorPosWorld, sensorQuatWorld)
        activeSensor = self.cameraSensor if sensor == "camera" else self.lidarSensor
        self.mapper.add_depth_frame(frame, pose, activeSensor)

    def maskSelfSpheres(self, frame, selfSpheres, sensorPosWorld, sensorQuatWorld):
        # Zero depth pixels covered by the robot's own bounding spheres: project each sphere
        # into the pinhole image and clear pixels inside the disc whose depth is not behind
        # the sphere's far edge. Camera frame is ROS convention (z forward, x right, y down),
        # matching the quat_w_ros pose convention used for integration.
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation

        if self.cameraIntrinsics is None:
            return frame
        fu, fv, cu, cv, width, height = self.cameraIntrinsics
        spheres = torch.as_tensor(np.asarray(selfSpheres, dtype=np.float32)).to(frame.device)
        centers = spheres[:, :3]
        radii = spheres[:, 3]
        rot = Rotation.from_quat(
            [sensorQuatWorld[1], sensorQuatWorld[2], sensorQuatWorld[3], sensorQuatWorld[0]]
        ).as_matrix()
        rotCam = torch.as_tensor(rot, dtype=torch.float32, device=frame.device)
        posCam = torch.as_tensor(np.asarray(sensorPosWorld, dtype=np.float32), device=frame.device)
        cam = (centers - posCam) @ rotCam
        zc = cam[:, 2]
        fMean = 0.5 * (fu + fv)
        zcSafe = torch.clamp(zc, min=1e-6)
        uc = fu * cam[:, 0] / zcSafe + cu
        vc = fv * cam[:, 1] / zcSafe + cv
        rpx = fMean * radii / zcSafe
        inImage = (zc > 0.0) & (uc + rpx >= 0.0) & (uc - rpx <= width - 1.0) \
            & (vc + rpx >= 0.0) & (vc - rpx <= height - 1.0)
        sel = torch.nonzero(inImage).flatten()
        if sel.numel() == 0:
            return frame
        # Hybrid masking: spheres with a large projected disc (robot body, path/goal/EE
        # markers) go through the exact per-disc broadcast (chunked to bound the N x H x W
        # memory); the many small overlay dots (obstacle/visited markers) would be too slow
        # that way (~0.17 ms/sphere/tick), so they scatter a per-pixel depth threshold and
        # dilate it with a max pool (square approximation of the disc, conservative).
        rows = torch.arange(height, dtype=torch.float32, device=frame.device)
        cols = torch.arange(width, dtype=torch.float32, device=frame.device)
        mask = torch.zeros((height, width), dtype=torch.bool, device=frame.device)
        big = sel[rpx[sel] > self.cfg.scatterMaxDiscPx]
        for start in range(0, big.numel(), 256):
            chunk = big[start:start + 256]
            du = cols[None, None, :] - uc[chunk, None, None]
            dv = rows[None, :, None] - vc[chunk, None, None]
            disc = du * du + dv * dv <= (rpx[chunk, None, None]) ** 2
            near = frame[None, :, :] <= (zc[chunk] + radii[chunk])[:, None, None]
            mask |= (disc & near).any(dim=0)
        small = sel[rpx[sel] <= self.cfg.scatterMaxDiscPx]
        if small.numel() > 0:
            import torch.nn.functional as tnf
            pixU = torch.round(uc[small]).long().clamp(0, width - 1)
            pixV = torch.round(vc[small]).long().clamp(0, height - 1)
            thresh = torch.full((height, width), float("inf"), dtype=torch.float32, device=frame.device)
            thresh.view(-1).scatter_reduce_(0, pixV * width + pixU, (zc[small] + radii[small]),
                                            reduce="amin", include_self=True)
            kernel = 2 * self.cfg.scatterMaxDiscPx + 1
            dilated = -tnf.max_pool2d(-thresh[None, None], kernel, stride=1, padding=self.cfg.scatterMaxDiscPx)
            mask |= frame <= dilated[0, 0]
        return torch.where(mask, torch.zeros_like(frame), frame).contiguous()

    def maskDepthEdges(self, depthFrame, thresholdM):
        # Zero out depth pixels on a discontinuity: silhouette mixed pixels carry background
        # depth and their rays carve free space through the foreground object. Both sides of
        # the jump are cleared; zeroed pixels are fully ignored by the integrator, while a
        # masked (is_active=false) pixel would still clear free space along its ray.
        import numpy as np

        depth = np.asarray(depthFrame, dtype=np.float32)
        valid = depth > 0.0
        edge = np.zeros(depth.shape, dtype=bool)
        for axis in (0, 1):
            shifted = np.roll(depth, 1, axis=axis)
            shiftedValid = np.roll(valid, 1, axis=axis)
            jump = valid & shiftedValid & (np.abs(depth - shifted) > thresholdM)
            edge |= jump
            edge |= np.roll(jump, 1, axis=axis)
        out = depth.copy()
        out[edge] = 0.0
        return out

    def prepareDepth(self, depthFrame):
        import torch

        frame = depthFrame
        if not torch.is_tensor(frame):
            frame = torch.as_tensor(frame)
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        frame = frame.to(device=self.device, dtype=torch.float32)
        # nvblox treats non-finite / non-positive depth as invalid.
        frame = torch.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)
        # Numerical-stability floor for near-field returns (see cameraMinRange); self-returns
        # are removed geometrically in maskSelfSpheres.
        if self.cfg.cameraMinRange > 0.0:
            frame = torch.where(frame < self.cfg.cameraMinRange, torch.zeros_like(frame), frame)
        return frame.contiguous()

    def poseMatrix(self, posWorld, quatWorld):
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_quat([quatWorld[1], quatWorld[2], quatWorld[3], quatWorld[0]]).as_matrix()
        mat = np.eye(4, dtype=np.float32)
        mat[:3, :3] = rot
        mat[:3, 3] = np.asarray(posWorld, dtype=np.float32)
        return torch.from_numpy(mat).to(dtype=torch.float32)

    def update(self):
        if not self.available:
            return
        self.mapper.update_esdf()

    def clear(self):
        if not self.available:
            return
        self.mapper.clear()

    def queryDistance(self, pointsWorld, radius=0.0):
        # Distance-only variant of queryEsdf. Local grid pre-fetching does not use the
        # gradient, so ESDF_GRAD would compute and transfer three extra floats per point
        # (4x the payload). nvblox's ESDF query accepts the same [x, y, z, radius] input.
        import numpy as np
        import torch
        from nvblox_torch.mapper import QueryType

        if not self.available or len(pointsWorld) == 0:
            return np.full(len(pointsWorld), self.cfg.unknownDistance)
        pts = np.asarray(pointsWorld, dtype=np.float32).reshape(-1, 3)
        radii = np.full((pts.shape[0], 1), float(radius), dtype=np.float32)
        query = torch.from_numpy(np.concatenate([pts, radii], axis=1)).to(self.device)
        result = self.mapper.query_layer(QueryType.ESDF, query, mapper_id=0)
        values = result.detach().cpu().numpy().reshape(-1)
        if values.shape[0] == 0:
            return np.full(pts.shape[0], self.cfg.unknownDistance)
        distances = values.astype(np.float64)
        finite = np.isfinite(distances)
        known = finite & (distances < self.cfg.unknownDistance * 0.99)
        return np.where(known, distances, self.cfg.unknownDistance)

    def queryEsdf(self, pointsWorld, radius=0.0):
        # Returns (distances, gradients) in the world frame, both numpy arrays.
        # nvblox expects an Nx4 query tensor: [x, y, z, radius]; the radius inflates the query
        # (points are effectively spheres), which lets us account for the base/EE footprint.
        import numpy as np
        import torch
        from nvblox_torch.mapper import QueryType

        if not self.available or len(pointsWorld) == 0:
            count = len(pointsWorld)
            return np.full(count, self.cfg.unknownDistance), np.zeros((count, 3))
        pts = np.asarray(pointsWorld, dtype=np.float32).reshape(-1, 3)
        radii = np.full((pts.shape[0], 1), float(radius), dtype=np.float32)
        query = torch.from_numpy(np.concatenate([pts, radii], axis=1)).to(self.device)
        result = self.mapper.query_layer(QueryType.ESDF_GRAD, query, mapper_id=0)
        values = result.detach().cpu().numpy()
        if values.shape[0] == 0:
            count = pts.shape[0]
            return np.full(count, self.cfg.unknownDistance), np.zeros((count, 3))
        distances = values[:, 3].astype(np.float64)
        gradients = values[:, 0:3].astype(np.float64)
        # nvblox fills the unknown-space sentinel into BOTH the distance and gradient columns.
        # Sanitise: unknown / non-finite points get a large distance and a zero gradient so the
        # MPC linearisation stays finite.
        finite = np.isfinite(distances) & np.isfinite(gradients).all(axis=1)
        known = finite & (distances < self.cfg.unknownDistance * 0.99)
        gradients = np.where(known.reshape(-1, 1), gradients, 0.0)
        distances = np.where(known, distances, self.cfg.unknownDistance)
        return distances, gradients

    def queryTsdf(self, pointsWorld):
        # Raw TSDF (distance, weight) used by the exploration frontier grid: weight == 0
        # marks never-observed voxels, positive distance is free and negative is inside a
        # surface. Unlike the ESDF query this is not limited to maxEsdfDistance.
        return self.probeTsdf(pointsWorld)

    def probeTsdf(self, pointsWorld):
        # Raw TSDF (distance, weight) at the query points, for offline fusion forensics.
        # Voxels outside allocated blocks read (distance=-kMaxDistance, weight=0), so
        # callers must treat weight==0 as unobserved (see core/perception/tsdf_probe.py).
        import numpy as np
        import torch
        from nvblox_torch.mapper import QueryType

        pts = np.asarray(pointsWorld, dtype=np.float32).reshape(-1, 3)
        if not self.available or pts.shape[0] == 0:
            return np.zeros(0), np.zeros(0)
        query = torch.from_numpy(pts).to(self.device)
        result = self.mapper.query_layer(QueryType.TSDF, query, mapper_id=0)
        values = result.detach().cpu().numpy()
        return values[:, 0].astype(np.float64), values[:, 1].astype(np.float64)

    def allocatedBytes(self):
        if not self.available:
            return 0
        return self.mapper.tsdf_layer_view().num_allocated_bytes()