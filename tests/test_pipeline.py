import unittest
from time import monotonic
from unittest.mock import patch

import numpy as np

from ambench_learn.policies.vlm_tools.skills import plan_motion
from ambench_learn.policies.vlm_tools.vision import View, measure
from ambench_harness.airvla_policy import AirVlaPolicy, _rotation
from ambench_harness.backends.grasp import Gpd
from ambench_harness.policy import HarnessPolicy
from ambench_harness.skills import bind_skill
from ambench_harness.tools import Step, ToolContext, make_builtin_registry
from ambench_harness.tools.contracts import GripperGeometry, Observation, TargetObservation


class Planner:
    def __init__(self):
        self.calls = []

    def decide(self, context, images, purpose):
        self.calls.append((purpose, context["instruction"]))
        return {"tool": "acquire_and_place", "args": {"target": "blue part", "destination": "tray"}}, {"kind": "vlm"}


class CleanPipelineTest(unittest.TestCase):
    def setUp(self):
        self.gripper = GripperGeometry(np.array([0.12, 0., 0.]), 0., 0.1)
        self.initial = np.array([0.25, 0., 0., 1., 0., 0., 0., 1.])
        self.view = View(np.zeros((40, 40, 3), dtype=np.uint8), np.full((40, 40), 0.50),
                         np.array([[45, 0, 20], [0, 45, 20], [0, 0, 1]]), np.zeros(3),
                         np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))

    def test_skill_has_only_declared_steps_and_language_detachment(self):
        args = {"target": "blue part", "destination": "tray"}
        ordinary = bind_skill("acquire_and_place", args)
        detach = bind_skill("acquire_and_place", {**args, "detach": True})
        self.assertEqual([stage.tool for stage in ordinary], ["locate", "grasp", "locate", "place"])
        self.assertEqual([stage.tool for stage in detach], ["locate", "grasp", "extract", "locate", "place"])

    def test_place_matches_native_goals(self):
        landmark = measure(self.view, [8, 8, 24, 24], "front")
        observation = Observation(self.initial.copy(), 0.05)
        args = {"target": "destination"}
        landmarks = {"destination": landmark}
        ctx = ToolContext(observation, landmarks, {}, self.gripper, -1., True)
        expected = plan_motion("place", args, observation, landmarks, self.gripper, -1.)
        actual = make_builtin_registry().plan("place", "native", args, ctx)
        self.assertEqual(len(actual), len(expected))
        for received, native in zip(actual, expected):
            np.testing.assert_array_equal(received.goal, native.goal)
            self.assertEqual((received.speed, received.tolerance, received.hold_seconds),
                             (native.speed, native.tolerance, native.hold_seconds))

    def test_gpd_records_the_compatible_pose_that_is_actually_used(self):
        landmark = measure(self.view, [8, 8, 24, 24], "front")
        mask = np.ones_like(self.view.depth, dtype=bool)
        context = ToolContext(Observation(self.initial, 0.1), {"object": landmark}, {}, self.gripper,
                              1., False, {"object": TargetObservation(self.view, mask)})
        adapter = object.__new__(Gpd)
        frames = np.array([np.r_[[0., 0., 0.5], np.eye(3).ravel(), 0.9, 0.2],
                           np.r_[[0., 0., 0.5], np.eye(3).ravel(), 0.6, 0.05]])
        with patch.object(adapter, "detect", return_value=frames):
            steps = adapter.plan({"target": "object"}, context)
        self.assertEqual(context.diagnostics["candidate_count"], 2)
        self.assertEqual(context.diagnostics["selected_grasp"]["detector_rank"], 2)
        self.assertEqual(context.diagnostics["selected_grasp"]["ee_goal_local"], steps[-1].goal.tolist())
        self.assertEqual(context.diagnostics["preclose_waypoints"], len(steps) - 1)

    def test_native_extraction_records_trajectory_and_arrival(self):
        registry = make_builtin_registry()
        landmark = measure(self.view, [8, 8, 24, 24], "front")
        policy = HarnessPolicy(Planner(), registry, {}, "Detach the part", self.gripper,
                               self.initial, 0.05, monotonic())
        policy.skill = "acquire_and_place"
        policy.stages = bind_skill(policy.skill, {"target": "part", "destination": "tray", "detach": True})
        policy.index = 2
        policy.landmarks["object"] = landmark
        policy.holding = True
        policy.command[-1] = -1.
        for _ in range(80):
            if policy.index != 2 or policy.failure:
                break
            policy.action(Observation(policy.command.copy(), 0.05), {"front": self.view})
        self.assertIsNone(policy.failure)
        event = policy.events[-1]
        self.assertEqual(event["tool"], "extract")
        self.assertEqual(event["completed_waypoints"], 1)
        self.assertTrue(event["withdrawal"]["goal_reached"])
        self.assertGreater(len(event["withdrawal"]["samples"]), 1)
        self.assertAlmostEqual(event["withdrawal"]["measured_path_length_m"], 0.12, places=2)

    def test_panda_bridge_preserves_pose_and_converts_per_finger_width(self):
        request = {"config": {"platform": "quad_panda"}, "output_dir": "/example"}
        policy = AirVlaPolicy(request, "Pick the part")
        sample = {"robot": {"tool_pos": [1., 2., 3.], "tool_quat_wxyz": [1., 0., 0., 0.],
                            "gripper_finger_m": 0.03}, "cameras": {}}

        class KeepPose:
            def action(self, observation, views):
                self.observation = observation
                return observation.pose.copy()

        backend = KeepPose()
        policy.policy = backend
        output = policy(sample)
        np.testing.assert_allclose(output, [1., 2., 3., 1., 0., 0., 0., 1.], atol=1e-10)
        np.testing.assert_allclose(_rotation(backend.observation.pose[3:7]).apply([0, 1, 0]), [0, 0, 1], atol=1e-10)
        self.assertAlmostEqual(backend.observation.jaw_width, 0.06)

    def test_grasp_and_place_failure_each_stop_after_one_execution(self):
        for frozen_stage in ("grasp", "place"):
            with self.subTest(tool=frozen_stage):
                plans = []
                registry = make_builtin_registry()
                registry.register_grounding_backend("grounding_dino", "Detector", lambda *_: [[8, 8, 24, 24]])
                registry.register_segmenter("sam2", lambda view, _: np.ones_like(view.depth, dtype=bool))

                def plan(args, context):
                    plans.append(args["target"])
                    final = context.observation.pose.copy()
                    final[0] += 0.24
                    final[-1] = -1.
                    return [Step(final, 0.25, hold_seconds=0.1)]

                registry.register("grasp_pose", "gpd", "Injected document-independent grasp", plan)
                planner = Planner()
                policy = HarnessPolicy(planner, registry, {"detection": "grounding_dino", "segmentation": "sam2", "grasp_pose": "gpd"},
                                       "Move the blue part to the tray", self.gripper, self.initial, 0.05, monotonic())
                command = self.initial.copy()
                measured = command.copy()
                for _ in range(260):
                    if policy.skill is None or policy.index >= len(policy.stages) or policy.stages[policy.index].tool != frozen_stage:
                        measured = command.copy()
                    command = policy.action(Observation(measured, 0.05), {"wrist": self.view, "front": self.view})
                self.assertEqual(policy.failure, "motion_unreached")
                self.assertEqual(plans, ["object"])
                self.assertEqual(len(planner.calls), 1)
                failures = [event for event in policy.events if event.get("outcome") == "motion_unreached"]
                self.assertEqual([item["tool"] for item in failures], [frozen_stage])
