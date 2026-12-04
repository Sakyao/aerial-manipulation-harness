"""Collect paired onboard RGB, state and scripted grasp actions for VLA training."""

from amg.cfgops.base import graspConfig
from amg.cfgops.vla_desktop import PLACE_PROMPT, configureDesktop
from amg.core.planning.vla import ACTION_HZ


def mcfg(tags):
    cfg = configureDesktop(graspConfig("collect"))
    # Full pick-and-place: descend, close, lift, carry to the bowl, release. Grasp-only
    # demonstrations taught the policy to lift and stop; the transfer and release phases only
    # exist if they are in the data.
    cfg.graspOnly = False
    cfg.vlaTeacher = True
    cfg.vlaPrompt = PLACE_PROMPT
    cfg.collect.episodes = 100
    cfg.collect.recordImages = True
    cfg.collect.recordGripper = True
    cfg.view.enableCameras = True
    cfg.camera.fps = ACTION_HZ
    # The plan ends at tRetreat (19.4 s) and the per-episode timing jitter can stretch the
    # approach and descend phases by 25%, so the engine timeout needs headroom or the tail of the
    # place is clipped. The last second or so is a hold after the release so the placement check
    # sees the object at rest in the bowl.
    cfg.control.duration = 26.0
    return cfg
