"""Desktop experiment overrides shared by the VLA collection and evaluation cfgops."""

import os

from amg.core.planning.vla import ACTION_HZ


PLACE_PROMPT = "pick up the can and put it in the bowl"


def configureDesktop(cfg):
    cfg.scene.tableTopZ = float(os.environ.get("AMG_TABLE_Z") or "1.25")
    cfg.scene.objectXyRange = float(os.environ.get("AMG_OBJECT_XY_RANGE") or "0.05")
    cfg.scene.bowlApprox = os.environ.get("AMG_BOWL_APPROX") or "sdf"
    cfg.scene.bowlKinematic = True
    baseXy = os.environ.get("AMG_BASE_INIT_XY")
    if baseXy:
        cfg.control.baseInitXy = [float(value) for value in baseXy.split(",")]
    return cfg


def configureRecording(cfg):
    record = os.environ.get("AMG_RECORD", "").strip().lower()
    if record not in ("overview", "onboard", "1", "true"):
        return
    cfg.view.record = True
    cfg.view.recordOnboard = True
    cfg.view.recordFps = int(os.environ.get("AMG_RECORD_FPS") or str(ACTION_HZ))
    cfg.view.overview = record in ("overview", "1", "true")
    cfg.view.aimOverview = True
    eye = os.environ.get("AMG_OVERVIEW_EYE")
    target = os.environ.get("AMG_OVERVIEW_TARGET")
    cfg.view.cameraEye = [float(v) for v in eye.split(",")] if eye else [1.35, 0.75, 1.85]
    cfg.view.cameraTarget = [float(v) for v in target.split(",")] if target else [0.28, -0.05, 1.26]
