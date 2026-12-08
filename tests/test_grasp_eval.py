"""Checks for target identity, matched resets, and the paired denominator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ambench_harness.airvla_grasp import GraspTrial, instance_mask, matches_reset
from ambench_harness.grasp_eval import build_cases, native_row, summarize
from ambench_harness.tools import Step


class GraspEvalTest(unittest.TestCase):
    def test_instance_mask_includes_only_target_and_children(self):
        ids = np.array([[1, 2], [3, 4]], dtype=np.uint32)
        mask, labels = instance_mask(ids, {"1": "/World/can", "2": "/World/can/Mesh",
                                          "3": "/World/can2", "4": "/World/table"}, "/World/can")
        np.testing.assert_array_equal(mask, [[True, True], [False, False]])
        self.assertEqual(set(labels), {1, 2})

    def test_reset_accepts_quaternion_sign_and_rejects_moved_props(self):
        pose = [0., 0., 0., 1., 0., 0., 0.]
        base = {"joints": [0.] * 7, "gripper_m": .08}
        reference = {**base, "poses": {"base": pose, "/World/can": pose}}
        self.assertTrue(matches_reset(reference, {**base, "poses": {
            "base": [0., 0., 0., -1., 0., 0., 0.], "/World/can": pose}}))
        self.assertFalse(matches_reset(reference, {**base, "poses": {
            "base": pose, "/World/can": [.02, *pose[1:]]}}))

    def test_cases_are_reproducible_and_vary_poses(self):
        with TemporaryDirectory() as root:
            task_file = Path(root) / "tasks.json"
            task_file.write_text(json.dumps([
                {"usd": "manipulation_room.usd", "cmd": "pick_can", "type": "place",
                 "target": "/World/can", "container": "/World/plate"}]))
            spec = {"seed": 1, "variants": 3, "xy_range_m": .04, "yaw_range_deg": 20,
                    "targets": [{"task": "manipulation_room__pick_can"}]}
            cases = build_cases(spec, task_file)
            self.assertEqual(cases, build_cases(spec, task_file))
            self.assertEqual(cases[0]["offset"], [0., 0., 0.])
            self.assertEqual(len({tuple(case["offset"]) for case in cases}), 3)

    def test_native_result_is_recovered_even_when_kit_exits_worker(self):
        with TemporaryDirectory() as root:
            output = Path(root)
            result = {"case_id": "can", "outcome": "reference_ready", "method": "capture"}
            (output / "result.json").write_text(json.dumps({"grasp_trial": result, "simulation_seconds": .2}))
            self.assertEqual(native_row(output, {"id": "can", "target": "/World/can"}, "capture", 0),
                             {**result, "sim_seconds": .2, "video": None, "returncode": 0})

    def test_reference_interpolation_caps_speed_and_reaches_goal(self):
        trial = GraspTrial({"case": {"target": "/World/can"}, "method": "geometry",
                            "output": ".", "reference": "."})
        trial.command = np.array([0., 0., 0., 1., 0., 0., 0., 1.])
        goal = np.array([.3, 0., 0., 1., 0., 0., 0., 1.])
        step = Step(goal, speed=.25)
        trial.steps.append(step)
        trial._start_step(0.)
        dt = .02
        times = np.arange(0., trial.step_duration + dt, dt)
        references = np.array([trial._interpolate(step, time) for time in times])
        np.testing.assert_allclose(references[0], trial.command)
        np.testing.assert_allclose(references[-1], goal)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(references[:, :3], axis=0), axis=1)) / dt, .15)

    def test_method_failure_counts_but_reset_mismatch_excludes_pair(self):
        with TemporaryDirectory() as root:
            output = Path(root)

            def row(case, method, outcome):
                return {"case_id": case, "method": method, "outcome": outcome,
                        "success": outcome == "grasp_success", "result_dir": str(output / case / method)}

            references = [row(case, "capture", "reference_ready") for case in ("a", "b")]
            trials = [row("a", "gpd", "no_grasp"), row("a", "geometry", "grasp_success"),
                      row("b", "gpd", "reset_mismatch"), row("b", "geometry", "grasp_success")]
            self.assertTrue(summarize(output, references, trials, ("gpd", "geometry")))
            data = json.loads((output / "results.json").read_text())
            self.assertEqual(data["paired_case_ids"], ["a"])
            self.assertEqual(data["methods"]["gpd"]["successes"], 0)
            self.assertEqual(data["methods"]["gpd"]["paired_cases"], 1)
