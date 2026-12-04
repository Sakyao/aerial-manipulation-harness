"""Collect simulator-expert demonstrations in the shelf scene."""

import os

from amg.cfgops.grasp.shelf import ITEMS, mcfg as shelfConfig


def mcfg(tags):
    cfg = shelfConfig(["expert"])
    cfg.shelfMode = "collect"
    cfg.shelfSplit = "train"
    cfg.shelfTargets = (cfg.shelfTarget,) if "AMG_SHELF_TARGET" in os.environ else tuple(ITEMS)
    cfg.collect.episodes = 30
    cfg.collect.recordImages = True
    cfg.collect.recordGripper = True
    cfg.view.record = False
    cfg.view.overview = False
    return cfg
