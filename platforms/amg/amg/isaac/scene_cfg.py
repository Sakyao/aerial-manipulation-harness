import math
import os
from pathlib import Path

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

MESH_DIR = Path(__file__).resolve().parents[2] / "assets" / "meshes"
CAN_MESH_PATH = str(MESH_DIR / "can.stl")
BOWL_MESH_PATH = str(MESH_DIR / "bowl.stl")


@configclass
class AmgSceneCfg(InteractiveSceneCfg):
    # Entities are attached dynamically by SceneCfgBuilder (insertion order defines spawn order).
    pass


class SceneCfgBuilder:
    # Builds the scene: optional environment USD, ground, robot, task objects, light and sensors.
    def yawQuaternion(self, angle):
        return (0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle))

    def materialCfg(self, simUtils, plan):
        return simUtils.PhysxRigidBodyMaterialCfg(
            static_friction=plan.staticFriction,
            dynamic_friction=plan.dynamicFriction,
            restitution=plan.restitution,
        )

    def objectCfg(self, rigidCfg, simUtils, name, meshPath, mass, initPos, approximation, color, material, kinematic=False):
        rigidProps = simUtils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)
        if kinematic:
            rigidProps.kinematic_enabled = True
        spawnCfg = simUtils.MeshFileCfg(
            mesh=meshPath,
            rigid_props=[rigidProps],
            mass_props=[simUtils.MassCfg(mass=mass)],
            collision_props=[simUtils.UsdPhysicsCollisionCfg(collision_enabled=True)],
            mesh_collision_props=[simUtils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name=approximation)],
            physics_material=material,
            visual_material=simUtils.PreviewSurfaceCfg(diffuse_color=tuple(color)),
        )
        return rigidCfg(
            prim_path="{{ENV_REGEX_NS}}/{}".format(name),
            spawn=spawnCfg,
            init_state=rigidCfg.InitialStateCfg(pos=tuple(initPos)),
        )

    def buildTaskObjects(self, sceneCfg, cfg, plan, assetCfg, rigidCfg, simUtils):
        scene = cfg.scene
        material = self.materialCfg(simUtils, plan)
        tableX = scene.canBaseXy[0]
        tableY = 0.5 * (scene.canBaseXy[1] + scene.bowlBaseXy[1])
        tableCenter = (tableX, tableY, scene.tableTopZ - 0.5 * scene.tableSize[2])
        tableSpawn = simUtils.CuboidCfg(
            size=scene.tableSize,
            collision_props=simUtils.UsdPhysicsCollisionCfg(collision_enabled=True),
            physics_material=material,
            visual_material=simUtils.PreviewSurfaceCfg(diffuse_color=tuple(plan.tableColor)),
        )
        sceneCfg.table = assetCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=tableSpawn,
            init_state=assetCfg.InitialStateCfg(pos=tableCenter),
        )
        canHome = (scene.canBaseXy[0], scene.canBaseXy[1], scene.tableTopZ + scene.canHalfHeight)
        bowlHome = (scene.bowlBaseXy[0], scene.bowlBaseXy[1], scene.tableTopZ + scene.bowlHalfHeight)
        sceneCfg.can = self.objectCfg(
            rigidCfg, simUtils, "Can", CAN_MESH_PATH, scene.canMass, canHome, scene.canApprox, plan.canColor, material
        )
        # The bowl must be kinematic: PhysX refuses a concave mesh approximation on a dynamic
        # body ("triangle mesh collision cannot be a part of a dynamic body, falling back to
        # convexHull"), and a convex hull fills the cavity so a released object lands on the
        # dome and rolls off. A bowl does not need to move when an object is put in it, so
        # making it kinematic buys exact mesh collision and a real hollow.
        sceneCfg.bowl = self.objectCfg(
            rigidCfg, simUtils, "Bowl", BOWL_MESH_PATH, scene.bowlMass, bowlHome, scene.bowlApprox,
            plan.bowlColor, material, kinematic=getattr(scene, "bowlKinematic", False)
        )

    def resolveAssetPath(self, assetPath):
        assetPath = str(assetPath)
        if not os.path.isabs(assetPath):
            assetPath = str(Path(__file__).resolve().parents[2] / assetPath)
        if not os.path.isfile(assetPath):
            raise FileNotFoundError(
                "explore target asset not found: {}".format(assetPath))
        return assetPath

    def buildTargetStands(self, sceneCfg, cfg, assetBaseCfg, simUtils):
        scene = cfg.scene
        stands = scene.exploreTargetStands
        if not stands:
            return None

        height = float(scene.exploreTargetStandHeight)
        topSize = [float(value) for value in scene.exploreTargetStandTopSize]
        legSize = [float(value) for value in scene.exploreTargetStandLegSize]
        supportZ = height + 0.5 * topSize[2]
        legHeight = height - 0.5 * topSize[2]
        legSize[2] = legHeight
        legOffsets = (
            (0.5 * topSize[0] - 0.5 * legSize[0], 0.5 * topSize[1] - 0.5 * legSize[1]),
            (0.5 * topSize[0] - 0.5 * legSize[0], -0.5 * topSize[1] + 0.5 * legSize[1]),
            (-0.5 * topSize[0] + 0.5 * legSize[0], 0.5 * topSize[1] - 0.5 * legSize[1]),
            (-0.5 * topSize[0] + 0.5 * legSize[0], -0.5 * topSize[1] + 0.5 * legSize[1]),
        )
        physicsMaterial = simUtils.PhysxRigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=0.8,
            restitution=0.0,
        )
        visualMaterial = simUtils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.24, 0.27))
        for index, stand in enumerate(stands):
            px, py, yaw = [float(value) for value in stand]
            setattr(sceneCfg, "exploreTargetStand%d" % index, assetBaseCfg(
                prim_path="/World/explore_target_stand_%d" % index,
                spawn=simUtils.CuboidCfg(
                    size=tuple(topSize),
                    collision_props=simUtils.UsdPhysicsCollisionCfg(
                        collision_enabled=True),
                    physics_material=physicsMaterial,
                    visual_material=visualMaterial,
                ),
                init_state=assetBaseCfg.InitialStateCfg(
                    pos=(px, py, height), rot=self.yawQuaternion(yaw)),
            ))
            for legIndex, (dx, dy) in enumerate(legOffsets):
                lx = dx * math.cos(yaw) - dy * math.sin(yaw)
                ly = dx * math.sin(yaw) + dy * math.cos(yaw)
                setattr(sceneCfg, "exploreTargetStandLeg%d_%d" % (index, legIndex),
                        assetBaseCfg(
                            prim_path="/World/explore_target_stand_leg_%d_%d" % (
                                index, legIndex),
                            spawn=simUtils.CuboidCfg(
                                size=tuple(legSize),
                                collision_props=simUtils.UsdPhysicsCollisionCfg(
                                    collision_enabled=True),
                                physics_material=physicsMaterial,
                                visual_material=visualMaterial,
                            ),
                            init_state=assetBaseCfg.InitialStateCfg(
                                pos=(px + lx, py + ly, 0.5 * legHeight),
                                rot=self.yawQuaternion(yaw)),
                        ))
        return supportZ

    def buildExploreTargets(self, sceneCfg, cfg, assetCfg, assetBaseCfg, simUtils):
        scene = cfg.scene
        supportZ = self.buildTargetStands(sceneCfg, cfg, assetBaseCfg, simUtils)

        from pxr import Usd, UsdGeom

        assetPath = self.resolveAssetPath(scene.exploreTargetAsset)
        assetStage = Usd.Stage.Open(assetPath)
        metersPerUnit = float(UsdGeom.GetStageMetersPerUnit(assetStage) or 1.0)
        scale = float(scene.exploreTargetScale) * metersPerUnit
        bboxCache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        targetBbox = bboxCache.ComputeWorldBound(
            assetStage.GetDefaultPrim()).ComputeAlignedBox()
        halfHeight = 0.5 * float(targetBbox.GetSize()[2]) * scale

        if supportZ is not None and not scene.exploreTargets:
            targets = []
            for stand in scene.exploreTargetStands:
                px, py, yaw = [float(value) for value in stand]
                for offset in scene.exploreTargetCrateOffsets:
                    ox = -math.sin(yaw) * float(offset)
                    oy = math.cos(yaw) * float(offset)
                    targets.append((
                        px + ox, py + oy, supportZ + halfHeight + 0.01, yaw))
            scene.exploreTargets = tuple(targets)
        if not scene.exploreTargets:
            return

        mass = float(scene.exploreTargetMass)
        material = simUtils.PhysxRigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=0.8,
            restitution=0.0,
        )
        for index, target in enumerate(scene.exploreTargets):
            px, py, pz, yaw = [float(value) for value in target]
            spawnCfg = simUtils.UsdFileCfg(
                usd_path=assetPath,
                scale=(scale, scale, scale),
                rigid_props=simUtils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                mass_props=simUtils.MassCfg(mass=mass),
                physics_material=material,
            )
            setattr(sceneCfg, "exploreTarget%d" % index, assetCfg(
                prim_path="/World/explore_target_%d" % index,
                spawn=spawnCfg,
                init_state=assetCfg.InitialStateCfg(
                    pos=(px, py, pz), rot=self.yawQuaternion(yaw)),
            ))

    def build(self, cfg, plan, withTaskObjects=True):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

        from amg.isaac.asset_cfg import UamAssetCfg

        env = cfg.environment
        sceneCfg = AmgSceneCfg(num_envs=1, env_spacing=2.0)

        if env.groundPlane:
            groundSpawn = sim_utils.CuboidCfg(
                size=(12.0, 12.0, 0.05),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
                    static_friction=env.groundFriction,
                    dynamic_friction=env.groundFriction,
                    restitution=0.0,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(env.groundColor)),
            )
            sceneCfg.ground = AssetBaseCfg(
                prim_path="/World/ground",
                spawn=groundSpawn,
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.525)),
            )

        if plan.envUsd is not None:
            sceneCfg.environment = AssetBaseCfg(
                prim_path=env.primPath,
                spawn=sim_utils.UsdFileCfg(usd_path=plan.envUsd, scale=tuple(plan.envScale)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(plan.envOffset)),
            )

        for i, obs in enumerate(cfg.scene.avoidObstacles):
            sx, sy, sz, px, py, pz, r, g, b = obs
            setattr(sceneCfg, "avoidObs%d" % i, AssetBaseCfg(
                prim_path="/World/avoid_obs_%d" % i,
                spawn=sim_utils.CuboidCfg(
                    size=(sx, sy, sz),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(r, g, b)),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(px, py, pz)),
            ))

        self.buildExploreTargets(
            sceneCfg, cfg, RigidObjectCfg, AssetBaseCfg, sim_utils)

        sceneCfg.robot = UamAssetCfg().build(primPath="{ENV_REGEX_NS}/Robot")

        if withTaskObjects and cfg.scene.spawnTable:
            self.buildTaskObjects(sceneCfg, cfg, plan, AssetBaseCfg, RigidObjectCfg, sim_utils)

        sceneCfg.light = AssetBaseCfg(
            prim_path=env.lightPrimPath,
            spawn=sim_utils.DistantLightCfg(
                intensity=plan.lightIntensity,
                color=tuple(plan.lightColor),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(1.0, 0.0, 10.0), rot=self.yawQuaternion(plan.lightDirection)),
        )

        needsCamera = (cfg.vlaUrl is not None or cfg.collect.recordImages or cfg.view.recordOnboard or
                       bool(getattr(cfg.avoidance, "useCamera", False)))
        if needsCamera:
            self.buildCameras(sceneCfg, cfg, sim_utils)
        # In avoid mode with useLidar=False the LiDAR is never read; skip creating the
        # MultiMeshRayCaster so its ray tracing cost is not paid for nothing.
        skipLidar = (
            cfg.avoidance.enabled and not cfg.avoidance.useLidar and not cfg.collect.recordLidar
        )
        needsLidar = (cfg.collect.recordLidar or cfg.view.recordOnboard or
                      bool(getattr(cfg.avoidance, "useLidar", False)))
        if needsLidar and not skipLidar:
            self.buildLidar(sceneCfg, cfg, plan, sim_utils)
        if cfg.view.overviewEnabled():
            self.buildOverviewCamera(sceneCfg, cfg, sim_utils)
        return sceneCfg

    def buildOverviewCamera(self, sceneCfg, cfg, simUtils):
        from isaaclab.sensors import TiledCameraCfg

        view = cfg.view
        # The overview camera is posed in world coordinates (cameraEye, and per-frame by the
        # follow logic), so it must hang off the env root, not base_link: a parent link would
        # re-interpret the world offset as a link-local one.
        #
        # The orientation has to aim at cameraTarget explicitly. An identity rotation leaves the
        # camera looking down its own -Z, which from eye (2.5, 0, 1.2) points at the floor and
        # records a completely black video.
        sceneCfg.overview = self.cameraCfg(
            TiledCameraCfg, simUtils, cfg,
            "{ENV_REGEX_NS}/CameraOverview",
            view.overviewWidth, view.overviewHeight, ["rgb", "depth"],
            list(view.cameraEye), view.overviewFocalLength,
            rot=(self.lookAtRot(view.cameraEye, view.cameraTarget)
                 if getattr(view, "aimOverview", False) else (0.0, 0.0, 0.0, 1.0)),
        )

    @staticmethod
    def lookAtRot(eye, target, up=(0.0, 0.0, 1.0)):
        """Quaternion (x, y, z, w) aiming a camera at eye towards target.

        Isaac's OffsetCfg keeps camera +X as the view direction and +Z as image up (see the
        frontRot/wristRot comment in the platform config), unlike the OpenGL convention where
        the view direction is -Z. Building the basis for -Z here aims the camera 90 degrees off
        and the recording comes out black.
        """
        import numpy as np
        from scipy.spatial.transform import Rotation

        eye = np.asarray(eye, dtype=np.float64)
        view = np.asarray(target, dtype=np.float64) - eye
        norm = np.linalg.norm(view)
        if norm < 1e-9:
            return (0.0, 0.0, 0.0, 1.0)
        x = view / norm
        up = np.asarray(up, dtype=np.float64)
        z = up - np.dot(up, x) * x  # image up, orthogonal to the view axis
        zNorm = np.linalg.norm(z)
        if zNorm < 1e-9:  # looking straight up or down: any perpendicular axis will do
            z = np.array([1.0, 0.0, 0.0]) - x[0] * x
            zNorm = np.linalg.norm(z)
        z = z / zNorm
        y = np.cross(z, x)
        xyzw = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()
        return (float(xyzw[0]), float(xyzw[1]), float(xyzw[2]), float(xyzw[3]))

    def cameraCfg(self, TiledCameraCfg, simUtils, cfg, primPath, width, height, dataTypes, offset, focalLength, rot):
        return TiledCameraCfg(
            prim_path=primPath,
            update_period=1.0 / cfg.camera.fps,
            height=height,
            width=width,
            data_types=list(dataTypes),
            spawn=simUtils.PinholeCameraCfg(focal_length=focalLength),
            offset=TiledCameraCfg.OffsetCfg(pos=tuple(offset), rot=tuple(rot), convention="world"),
        )

    def buildCameras(self, sceneCfg, cfg, simUtils):
        from isaaclab.sensors import TiledCameraCfg

        camera = cfg.camera
        frontBase = camera.frontParentPath
        wristBase = camera.wristParentPath
        cameraTypes = ["rgb", "depth"]
        sceneCfg.front = self.cameraCfg(
            TiledCameraCfg, simUtils, cfg, frontBase + "/CameraFront",
            camera.frontRgbWidth, camera.frontRgbHeight, cameraTypes, camera.frontOffset, camera.frontFocalLength,
            rot=camera.frontRot,
        )
        sceneCfg.wrist = self.cameraCfg(
            TiledCameraCfg, simUtils, cfg, wristBase + "/CameraWrist",
            camera.wristRgbWidth, camera.wristRgbHeight, cameraTypes, camera.wristOffset, camera.wristFocalLength,
            rot=camera.wristRot,
        )

    def lidarMeshPaths(self, cfg, plan):
        env = cfg.environment
        paths = []
        if env.groundPlane:
            paths.append("/World/ground")
        if plan.envUsd is not None:
            paths.append(env.primPath)
        if cfg.scene.spawnTable:
            paths.extend(["{ENV_REGEX_NS}/Table", "{ENV_REGEX_NS}/Can", "{ENV_REGEX_NS}/Bowl"])
        paths.extend("/World/avoid_obs_%d" % i for i in range(len(cfg.scene.avoidObstacles)))
        paths.extend("/World/explore_target_%d" % i for i in range(len(cfg.scene.exploreTargets)))
        paths.extend(
            "/World/explore_target_stand_%d" % i
            for i in range(len(cfg.scene.exploreTargetStands)))
        paths.extend(
            "/World/explore_target_stand_leg_%d_%d" % (i, leg)
            for i in range(len(cfg.scene.exploreTargetStands)) for leg in range(4))
        return paths

    @staticmethod
    def installMeshBvh():
        # Warp's default LBVH for the merged 18.9M-face warehouse mesh yields pathological
        # ray queries (~7 ms per ray, ~15 s build; measured 2026-10-16 -- the dominant cost
        # of LiDAR avoidance runs). The CUB-accelerated constructor builds the same mesh in
        # ~4 s with sub-ms queries, so patch the isaaclab mesh converter before the ray
        # caster initializes its meshes (falls back to the default constructor if cubql is
        # unavailable). The mesh data and hit results are identical.
        import warp as wp

        import numpy as np

        import isaaclab.sensors.ray_caster.base_multi_mesh_ray_caster as multiMeshModule

        def convert(points, indices, device):
            pointsWp = wp.array(points.astype(np.float32), dtype=wp.vec3, device=device)
            indicesWp = wp.array(indices.astype(np.int32).flatten(), dtype=wp.int32, device=device)
            try:
                return wp.Mesh(points=pointsWp, indices=indicesWp, bvh_constructor="cubql")
            except Exception:
                return wp.Mesh(points=pointsWp, indices=indicesWp)

        multiMeshModule.convert_to_warp_mesh = convert
        try:
            import isaaclab.sensors.ray_caster.base_ray_caster as rayCasterModule

            rayCasterModule.convert_to_warp_mesh = convert
        except Exception:
            pass

    def buildLidar(self, sceneCfg, cfg, plan, simUtils):
        from isaaclab.sensors import MultiMeshRayCasterCfg, patterns

        self.installMeshBvh()
        lidar = cfg.lidar
        pattern = patterns.LidarPatternCfg(
            channels=lidar.channels,
            vertical_fov_range=tuple(lidar.verticalFovRange),
            horizontal_fov_range=tuple(lidar.horizontalFovRange),
            horizontal_res=lidar.horizontalRes,
        )
        meshPaths = self.lidarMeshPaths(cfg, plan)
        sceneCfg.lidar = MultiMeshRayCasterCfg(
            prim_path=lidar.parentPath,
            update_period=1.0 / lidar.fps,
            mesh_prim_paths=meshPaths,
            pattern_cfg=pattern,
            max_distance=lidar.maxDistance,
            ray_alignment="base",
            offset=MultiMeshRayCasterCfg.OffsetCfg(pos=tuple(lidar.offset), rot=(0.0, 0.0, 0.0, 1.0)),
        )
