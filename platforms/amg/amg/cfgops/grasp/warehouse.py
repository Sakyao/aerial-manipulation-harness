from amg.cfgops.base import scenesDir
from amg.cfgops.grasp.local import mcfg as localMcfg


def mcfg(tags):
    # Offline pick-and-place on pre-generated warehouse scenes. Drone and table start on the clear
    # empty_4_0 tile (world (-16, 0)), free of forklifts/racks, so environment collisions stay
    # enabled. Records onboard base front RGB-D, wrist RGB-D and LiDAR, plus a drone-following
    # overview camera, to individual mp4 files.
    import os

    cfg = localMcfg(tags)
    cfg.environment.scenesDir = os.path.join(scenesDir, "warehouse")

    # The origin tile (empty_0_0) has a forklift (top z ~2.15 m) sitting right on it, so the
    # drone and the table would spawn inside it. Shift the whole task to the clear tile at
    # empty_4_0 (world (-16, 0)), whose nearest obstacle is ~3.5 m away.
    workspaceX, workspaceY = -16.0, 0.0
    cfg.control.baseInitXy = [workspaceX, workspaceY]
    cfg.scene.canBaseXy = (0.28 + workspaceX, -0.05 + workspaceY)
    cfg.scene.bowlBaseXy = (0.28 + workspaceX, 0.16 + workspaceY)

    duration = os.environ.get("AMG_DURATION")
    if duration:
        cfg.control.duration = float(duration)

    cfg.camera.fps = 50.0
    # LiDAR is the slowest stream; use the low-load preset so the recorder keeps up.
    cfg.lidar.applyPreset("fast")

    cfg.view.record = True
    cfg.view.enableCameras = True
    cfg.view.recordOnboard = True
    cfg.view.recordSensor = "overview"
    cfg.view.follow = True
    cfg.view.recordFps = 50
    cfg.view.recordLidarRadius = 8.0
    cfg.view.cameraEye = [1.1 + workspaceX, 0.0, 0.45]
    cfg.view.cameraTarget = [0.1 + workspaceX, 0.0, 1.15]
    cfg.view.overviewWidth = 640
    cfg.view.overviewHeight = 360
    return cfg