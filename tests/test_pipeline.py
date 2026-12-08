import unittest
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ambench_learn.policies.vlm_tools.skills import plan_motion
from ambench_learn.policies.vlm_tools.vision import View, measure
from ambench_harness.airvla_ee_policy import AirVlaDroidPolicy, AirVlaHybridPolicy
from ambench_harness.airvla_policy import AirVlaPolicy, _rotation
from ambench_harness.backends.depth_grasp import DepthGrasp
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

    def test_active_search_changes_direction_and_uses_fresh_frame_in_same_episode(self):
        registry = make_builtin_registry()
        observations = []
        def detect(view, camera, target):
            observations.append((camera, target, int(view.rgb[0, 0, 0])))
            return [[8, 8, 24, 24]] if view.rgb[0, 0, 0] == 2 else []
        registry.register_grounding_backend("test", "Annotated synthetic wrist frames", detect)

        class SearchPlanner(Planner):
            def decide(self, context, images, purpose):
                if purpose == "search_viewpoint":
                    self.calls.append((context, images))
                    # An invalid attempt to revisit the first viewpoint falls back to coverage.
                    return {"tool": "right", "args": {}}, {"outcome": "ok"}
                return super().decide(context, images, purpose)

        planner = SearchPlanner()
        methods = {"detection": "test", "segmentation": "none", "search": "vlm_viewpoint"}
        policy = HarnessPolicy(planner, registry, methods, "Find the blue part", self.gripper,
                               self.initial, 0.05, monotonic())
        def live_views():
            reached = sum(e.get("tool") == "search" and e["outcome"] == "ok" for e in policy.events)
            rgb = np.full_like(self.view.rgb, reached)
            return {"wrist": View(rgb, self.view.depth, self.view.intrinsic, self.view.origin,
                                  self.view.optical_to_local)}
        for _ in range(160):
            policy.action(Observation(policy.command.copy(), 0.1), live_views)
            if policy.index == 1 or policy.failure:
                break
        self.assertIsNone(policy.failure)
        self.assertEqual(policy.index, 1)
        self.assertEqual(observations, [("wrist", "blue part", 0), ("wrist", "blue part", 1),
                                        ("wrist", "blue part", 2)])
        searches = [e for e in policy.events if e.get("tool") == "search"]
        self.assertEqual([e["args"]["viewpoint"] for e in searches], ["right", "left"])
        self.assertEqual([e["diagnostics"]["selector"] for e in searches], ["vlm", "coverage_fallback"])
        for e in searches:
            self.assertEqual(e["stage_index"], 0)
            self.assertEqual(e["planned_waypoints"][0][:3], self.initial[:3].tolist())
            self.assertEqual(e["planned_waypoints"][0][-1], self.initial[-1])
        self.assertIsNone(policy.search)
        self.assertEqual(planner.calls[2][0]["attempts"], {"right": "ok"})

    def test_search_is_bounded_when_viewpoints_cannot_be_reached(self):
        registry = make_builtin_registry()
        registry.register_grounding_backend("empty", "No visible target", lambda *args: [])
        methods = {"detection": "empty", "segmentation": "none", "search": "coverage"}
        policy = HarnessPolicy(Planner(), registry, methods, "Find the blue part", self.gripper,
                               self.initial, 0.05, monotonic())
        for _ in range(300):
            policy.action(Observation(self.initial, 0.1), {"wrist": self.view})
            if policy.failure:
                break
        self.assertEqual(policy.failure, "search_exhausted")
        self.assertEqual(policy.index, 0)
        attempts = [e for e in policy.events if e.get("tool") == "search" and "viewpoint" in e["args"]]
        self.assertEqual({e["args"]["viewpoint"] for e in attempts}, {"left", "right", "up", "down"})
        self.assertEqual(len(attempts), 4)
        self.assertTrue(all(e["outcome"] == "motion_unreached" for e in attempts))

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

    def test_geometry_uses_target_mask_and_shared_grasp_motion(self):
        landmark = measure(self.view, [8, 8, 24, 24], "front")
        mask = np.zeros_like(self.view.depth, dtype=bool)
        mask[10:22, 13:18] = True
        context = ToolContext(Observation(self.initial, 0.1), {"object": landmark}, {}, self.gripper,
                              1., False, {"object": TargetObservation(self.view, mask)})
        steps = DepthGrasp("geometry", {}, "cpu").plan({"target": "object"}, context)
        grasp = context.diagnostics["selected_grasp"]
        self.assertLess(grasp["predicted_width_m"], 0.06)
        self.assertEqual(context.diagnostics["target_depth_samples"], mask.sum())
        self.assertEqual(steps[-2].goal[-1], 1.)
        self.assertEqual(steps[-1].goal[-1], -1.)

    def test_droid_joint_action_is_converted_via_fk(self):
        class Kinematics:
            lower = np.full(7, -.1)
            upper = np.full(7, .1)

            def forwardKinematics(self, position, quaternion, joints):
                np.testing.assert_allclose(joints, [.1, -.1, 0., 0., 0., 0., 0.])
                return np.asarray(position) + joints[:3], quaternion, None

        policy = AirVlaDroidPolicy(None, "pick up the can", None, Kinematics())
        robot = {"base_pos": [1., 2., 3.], "base_quat_wxyz": [1., 0., 0., 0.],
                 "arm_joint_pos": np.zeros(7)}
        action = np.array([1., -1., 0., 0., 0., 0., 0., .6])
        np.testing.assert_allclose(policy._command(action, robot), [1.1, 1.9, 3., 1., 0., 0., 0., -1.])

    def test_hybrid_policy_maps_airvla_training_protocol_to_ee8(self):
        class Kinematics:
            lower = np.full(7, -2.)
            upper = np.full(7, 2.)

            def forwardKinematics(self, position, quaternion, joints):
                np.testing.assert_allclose(joints, np.arange(7) / 10)
                return np.asarray(position) + [0., 0., .2], quaternion, None

        class Client:
            def infer(self, payload):
                np.testing.assert_allclose(payload["state"], np.r_[np.arange(7) / 10, .03])
                self.images = payload["images"]
                self.prompt = payload["prompt"]
                actions = np.zeros((50, 12))
                actions[:, :4] = [.01, -.02, 0., 10.]
                actions[:, 4:11] = np.arange(7) / 10
                actions[:, 11] = .01
                return {"actions": actions}

        client = Client()
        policy = AirVlaHybridPolicy(client, "Place the can", None, Kinematics())
        robot = {"base_pos": [1., 2., 3.], "base_quat_wxyz": [1., 0., 0., 0.],
                 "arm_joint_pos": np.arange(7) / 10, "gripper_finger_m": .03}
        cameras = {name: {"rgb": np.full((480, 640, 3), i, dtype=np.uint8)}
                   for i, name in enumerate(policy.cameras)}
        image_tools = SimpleNamespace(resize_with_pad=lambda rgb, h, w: rgb[:h, :w])
        with patch.dict("sys.modules", {"openpi_client": SimpleNamespace(image_tools=image_tools)}):
            first = policy({"robot": robot, "cameras": cameras})
            second = policy({"robot": robot, "cameras": cameras})
        self.assertEqual(client.prompt, "Place the can")
        self.assertEqual(list(client.images), list(policy.cameras))
        for i, image in enumerate(client.images.values()):
            self.assertEqual(image.shape, (224, 224, 3))
            self.assertEqual(image[0, 0, 0], i)
        self.assertEqual(len(policy.actions), 3)
        np.testing.assert_allclose(first, [1.01, 1.98, 3.2, np.cos(np.deg2rad(5)), 0., 0.,
                                           np.sin(np.deg2rad(5)), -.5])
        np.testing.assert_allclose(second, [1.02, 1.96, 3.2, np.cos(np.deg2rad(10)), 0., 0.,
                                            np.sin(np.deg2rad(10)), -.5])
        with self.assertRaisesRegex(ValueError, r"50, 12"):
            list(policy._prepare_chunk(np.zeros((5, 12)), robot))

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
