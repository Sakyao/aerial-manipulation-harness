from amg.cfgops.base import graspConfig, scenesDir


def mcfg(tags):
    # Multimodal collection: state + 2x RGB-D + 3D LiDAR with per-episode randomisation.
    # Entry: python amg.py --cfg collect.grasp_multimodal
    cfg = graspConfig("collect")
    cfg.environment.scenesDir = scenesDir
    cfg.collect.episodes = 20
    cfg.collect.recordImages = True
    cfg.collect.recordLidar = True

    cfg.view.enableCameras = True
    cfg.view.visualizer = ["kit"]
    cfg.view.livestream = 2
    return cfg