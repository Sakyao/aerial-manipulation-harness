from amg.cfgops.base import graspConfig


def mcfg(tags):
    # Live PX4 MAVLink HIL: Isaac synthesizes sensors, a live PX4 runs the allocator, and the
    # MicroXRCE-DDS agent + allocator bridge are launched by the engine.
    cfg = graspConfig("grasp")
    cfg.platform.mode = "hil"
    cfg.process.launchAgent = True
    cfg.process.launchBridge = True
    cfg.process.bridgeSetpointPort = cfg.platform.setpointPort
    return cfg