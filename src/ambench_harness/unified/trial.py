"""Run one station through the FA-Hexa and the common grasp backends."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..airvla_grasp import GraspTrial
from . import HZ
from .missions import PROTOCOL


class StationTrial(GraspTrial):
    protocol = PROTOCOL
    control_dt = 1. / HZ

    def __init__(self, request):
        super().__init__(request)
        self.pregrasp_only = request.get("config", {}).get("stage_eval", {}).get("stages") == ["approach"]

    def start_task(self, task, report):
        self.anchor = np.array(report["anchors"][self.target])
        self.axis = np.array(self.case["axis"])
        self.diagnostics.update(axis=self.axis.tolist(), zone=self.case["zone"])
        self.nominal_target = np.asarray(report["objects"][self.target])
        return super().start_task(task, report)

    def _capture(self, camera, frame):
        if self.case["zone"] == "orchard" and self.case.get("level") != "L1":
            pose = self.initial["poses"][self.target]
            shift = float(np.linalg.norm(self.point(pose[:3], pose[3:]) - self.nominal_target))
            self.diagnostics["fruit_reset_displacement_m"] = shift
            if shift > .01:
                self.outcome = "invalid_reference_already_detached"
                return
        super()._capture(camera, frame)

    def _arrival(self, step, t, reached):
        from ..airvla_grasp import orientation_error
        if not self.lifting:
            self.diagnostics["last_grasp_step"] = dict(
                phase=getattr(step, "phase", None), reached=bool(reached),
                position_error_m=float(np.linalg.norm(self.latest_tool[:3] - step.goal[:3])),
                tolerance_m=float(step.tolerance),
                orientation_error_rad=float(orientation_error(self.latest_tool[3:7], step.goal[3:7])))
        return super()._arrival(step, t, reached)

    def _check_dock(self, step, t, measured):
        self.latest_tool = measured
        return super()._check_dock(step, t, measured)

    def _start_step(self, t):
        if self.pregrasp_only and getattr(self.steps[0], "phase", None) == "dock":
            self.success = True
            self.outcome = "approach_success"
            return
        super()._start_step(t)

    def _extraction_goal(self, goal):
        result = goal.copy()
        result[:3] += .14 * self.axis
        return result

    def point(self, p, q):
        return np.asarray(p) + Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).apply(self.anchor)

    def _score_pose(self, t, pose, measured, width):
        # Physical workpiece pose is for judging only. The planner sees the frozen camera frame.
        current = self.point(*pose)
        initial = self.initial["poses"][self.target]
        origin = self.point(initial[:3], initial[3:])
        travel = float(self.axis @ (current - origin))
        self._observe_hold(t, current, measured, width, travel)

    def report(self, reason):
        row = super().report(reason)
        if self.pregrasp_only and self.method != "capture":
            row.update(evaluated_stages=["approach"], stages={"approach": bool(self.success)})
        row["extraction_commanded"] = row.pop("lift_commanded")
        row["max_extraction_m"] = row.pop("max_lift_m")
        if row["outcome"] == "lift_not_held":
            row["outcome"] = "extraction_not_held"
        return row


def run_station(request):
    import sys
    import traceback
    from isaaclab.app import AppLauncher

    from .sequence import first_trial
    trial = first_trial(request)
    folder = Path(request["config"]["unified_root"]) / "amg_generated"
    scene = folder / (trial.case["scene"] + ".usda")
    report = json.loads(scene.with_suffix(".json").read_text())
    start = trial.start_task({}, report)["spawn_tool_position_m"]
    cache = Path.home() / ".cache/ambench-harness/grasp-kit"
    cache.mkdir(parents=True, exist_ok=True)
    sys.argv[:] = [sys.argv[0], "--portable-root", str(cache)]
    app = AppLauncher(headless=True, enable_cameras=True, physics="physx", device=request["config"]["device"],
                      visualizer=["none"], visualizer_explicit=True, multi_gpu=False).app
    env = None
    try:
        try:
            from .hexa import make_environment, evaluate
            env, command = make_environment(trial, scene, start)
            result = evaluate(trial, app, env, command, report)
        except Exception as error:
            traceback.print_exc()
            result = dict(execution_reason="runtime_failed", error=f"{type(error).__name__}: {error}")
        # Kit may exit the process during app.close().
        tmp = trial.output / "result.tmp"
        tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
        tmp.replace(trial.output / "result.json")
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            app.close()
    return 0 if "grasp_trial" in result else 1
