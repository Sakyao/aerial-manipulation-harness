from amg.cfgops.grasp.hil import mcfg as hilMcfg


def mcfg(tags):
    # Live PX4 HIL with mp4 recording: a capture-capable Kit visualizer renders headless; add the
    # ".livestream@2" tag to also serve a live WebRTC stream.
    cfg = hilMcfg(tags)
    cfg.view.record = True
    cfg.view.visualizer = ["kit"]
    cfg.view.recordMaxFrames = 200000
    return cfg