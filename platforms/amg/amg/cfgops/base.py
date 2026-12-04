"""Shared builders for the predefined run configurations.

Every cfgop module exposes ``mcfg(tags)``; the builders here hold the common block for a
task family so the individual files only express what differs.
"""

from amg.config.amgconfig import AmgConfig
from amg.core.control.l1 import L1Config
from amg.core.control.mpc.ee_mpc import MpcConfig

scenesDir = "/z5s/drone/data/sceneblox/0/scenes"


def graspConfig(engineName="grasp"):
    # Whole-body MPC + L1 with the local allocator, per-episode object randomisation.
    cfg = AmgConfig()
    cfg.engineName = engineName
    cfg.mpc = MpcConfig()
    cfg.l1 = L1Config(enableArm=False)
    return cfg


def trackConfig(referenceName, radius=0.15):
    # End-effector trajectory tracking against the Isaac plant (no PX4 allocation).
    cfg = AmgConfig()
    cfg.engineName = "track"
    cfg.referenceName = referenceName
    cfg.mpc = MpcConfig()
    cfg.l1 = L1Config()
    cfg.track.center = [0.0, 0.0, 1.3]
    cfg.track.radius = radius
    cfg.track.period = 6.0
    cfg.control.duration = 12.0
    cfg.view.cameraEye = [2.0, 0.0, 1.3]
    cfg.view.cameraTarget = [0.0, 0.0, 1.3]
    return cfg


def exploreConfig(engineName="explore"):
    # Autonomous exploration builds on the avoidance stack: the same ESDF/planner/MPC chain,
    # with the frontier/viewpoint manager replacing the fixed goal.
    cfg = avoidConfig(engineName)
    cfg.explore.enabled = True
    cfg.avoidance.goal = None
    cfg.control.duration = 240.0
    cfg.control.armInitDeg = list(cfg.explore.stowedArmDeg)
    return cfg


def avoidConfig(engineName="avoid"):
    # Obstacle-avoidance navigation: nvblox ESDF from the onboard depth camera + LiDAR, a grid
    # A local planner (EGO-Planner by default, Fast-Planner/grid selectable) drives the
    # reference, and ESDF clearance terms in the MPC. Cameras are enabled
    # (recordOnboard also constructs them) so the perception chain is live; the LiDAR ray
    # caster is only constructed when useLidar is on (scene_cfg gates it for avoid runs).
    cfg = AmgConfig()
    cfg.engineName = engineName
    cfg.mpc = MpcConfig()
    cfg.mpc.avoidEnabled = True
    cfg.mpc.avoidClearance = 0.35
    cfg.l1 = L1Config()
    cfg.avoidance.enabled = True
    cfg.control.duration = 40.0
    cfg.camera.fps = 10.0
    cfg.lidar.applyPreset("balanced")
    # The LiDAR ray-cast cost is handled by the fast-BVH shim in SceneCfgBuilder.buildLidar
    # (~ms per cast vs ~15 s with warp's default LBVH for the merged 18.9M-face warehouse
    # mesh; measured 2026-10-16), so the scan stays at the balanced spec. Fuse each scan once
    # (avoidHz / fps): perception runs at avoidHz while the sensor refreshes at fps.
    cfg.avoidance.lidarIntegrateEvery = 2
    # The front depth camera gives a dense ESDF cheaply (~tens of ms/workstep). The LiDAR
    # MultiMeshRayCaster re-traces against the whole warehouse mesh set; it stays opt-in via
    # AMG_AVOID_LIDAR.
    cfg.avoidance.useLidar = False
    cfg.view.recordOnboard = True
    cfg.view.enableCameras = True
    return cfg