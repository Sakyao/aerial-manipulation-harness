from amg.cfgops.grasp.warehouse import mcfg as warehouseMcfg


def mcfg(tags):
    # Same warehouse pick-and-place scene as grasp.warehouse, but streamed live instead of
    # recorded: kits the WebRTC livestream (add ".livestream@N", default 2) and writes no mp4.
    # Entry: python amg.py --cfg grasp.warehouse_stream.livestream@2
    cfg = warehouseMcfg(tags)
    cfg.view.record = False
    cfg.view.recordOnboard = False
    cfg.view.recordSensor = ""
    cfg.view.livestream = 2
    return cfg