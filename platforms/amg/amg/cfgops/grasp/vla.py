"""Local IsaacLab grasping driven by a fine-tuned OpenPI policy server."""

import os

from amg.cfgops.base import graspConfig
from amg.cfgops.vla_desktop import PLACE_PROMPT, configureDesktop, configureRecording
from amg.core.planning.vla import ACTION_HZ


# The demonstrations now cover the full pick-and-place. Evaluating with graspOnly would stop the
# episode after the climb and never exercise the transfer or the release, so the two settings have
# to match the data the policy was trained on.
def mcfg(tags):
    cfg = configureDesktop(graspConfig())
    configureRecording(cfg)
    cfg.graspOnly = False
    # Default matches the demonstrations. The start-distance OOD sweep needs a longer
    # episode so "could not reach the can" is not confounded with "ran out of time".
    cfg.control.duration = float(os.environ.get("AMG_DURATION") or "26.0")
    cfg.view.enableCameras = True
    cfg.camera.fps = ACTION_HZ
    cfg.vlaUrl = os.environ.get("AMG_VLA_URL", "ws://127.0.0.1:8000")
    cfg.vlaPrompt = os.environ.get("AMG_VLA_PROMPT", PLACE_PROMPT)
    # In lockstep, simulation time pauses during inference. Async tests inference
    # latency while the simulator continues to advance.
    cfg.vlaAsync = os.environ.get("AMG_VLA_ASYNC", "0") == "1"
    return cfg
