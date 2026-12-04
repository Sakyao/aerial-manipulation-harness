from amg.cfgops.base import graspConfig, scenesDir


def mcfg(tags):
    # Small, high-quality demonstration set: state + RGB-D + LiDAR, fixed lighting/materials.
    # Entry: python amg.py --cfg collect.grasp_demo
    cfg = graspConfig("collect")
    cfg.environment.scenesDir = scenesDir
    cfg.environment.randomizeLight = False
    cfg.environment.randomizeMaterials = False
    cfg.environment.randomizePhysics = False

    cfg.collect.episodes = 3
    cfg.collect.recordImages = True
    cfg.collect.recordLidar = True

    cfg.view.enableCameras = True
    cfg.view.visualizer = ["kit"]
    cfg.view.livestream = 2
    return cfg