from amg.cfgops.base import graspConfig, scenesDir


def mcfg(tags):
    # State-only bulk collection: no cameras/lidar, maximum throughput for large-scale
    # episode-level scene randomisation. Entry: python amg.py --cfg collect.grasp_bulk
    cfg = graspConfig("collect")
    cfg.environment.scenesDir = scenesDir
    cfg.collect.episodes = 100
    return cfg