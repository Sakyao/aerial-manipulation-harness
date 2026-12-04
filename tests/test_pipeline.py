import unittest
from time import monotonic

import numpy as np

from ambench_learn.policies.vlm_tools.skills import plan_motion
from ambench_learn.policies.vlm_tools.vision import View, measure
from ambench_harness.policy import HarnessPolicy
from ambench_harness.skills import bind_skill
from ambench_harness.tools import Step, ToolContext, make_builtin_registry
from ambench_harness.tools.contracts import GripperGeometry, Observation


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

                registry.register("grasp", "gpd", "Injected document-independent grasp", plan)
                planner = Planner()
                policy = HarnessPolicy(planner, registry, {"locate": "grounding_dino", "segment": "sam2", "grasp": "gpd"},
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
