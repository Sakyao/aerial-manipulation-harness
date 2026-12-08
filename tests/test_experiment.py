"""Regression tests for independent controls and the paired paper protocol."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ambench_harness import baselines
from ambench_harness.cli import _load_config, _schedule
from ambench_harness.experiment import ambench_profile
from ambench_harness.observations import observation_resources, resolve_observations
from ambench_harness.table2 import _macro, compare

ROOT = Path(__file__).resolve().parents[1]


class ExperimentTest(unittest.TestCase):
    def test_resolves_platform_and_controller_independently(self):
        self.assertEqual(ambench_profile("fa_hexa", "ik_pid", None)[2], "FAHexa-Abs-PID")
        self.assertEqual(ambench_profile("ua_hexa", "ik_pid", None)[2], "UAHexa-Abs-PID")
        with self.assertRaisesRegex(ValueError, "supports: ik_pid"):
            ambench_profile("ua_hexa", "mpc", None)

    def test_defaults_cover_the_two_benchmarks(self):
        for filename, count in (("default.json", 12), ("air-vla.json", 30)):
            config = _load_config(ROOT / "configs" / filename, None, None, repeats=2)
            self.assertEqual(len(_schedule(config, {})), count * 2)

    def test_method_config_accepts_only_the_canonical_stage_names(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps({"methods": {"segmentation": "none"}}))
            config = _load_config(path, None, None)
            self.assertEqual(config["methods"], {
                "search": "none", "detection": "grounding_dino", "segmentation": "none", "grasp_pose": "gpd",
            })
            for removed in ("locate", "segment", "grasp"):
                path.write_text(json.dumps({"methods": {removed: "unused"}}))
                with self.assertRaisesRegex(ValueError, "Unknown method stage"):
                    _load_config(path, None, None)

    def test_table_config_pins_environment_and_openpi_rate(self):
        path = ROOT / "configs/ambench-table2.json"
        config = _load_config(path, None, None, repeats=30)
        self.assertEqual(config["env_profile"], "FAHexa-Abs-PID")
        self.assertEqual(config["observation_profile"], "wrist_rgb")
        self.assertEqual(len(_schedule(config, {})), 360)
        baselines.resolve(config, path.parent, policy="openpi")
        argv = baselines.amb_eval_args({
            "config": {**config, "policy_options": {**config["policy_options"], "url": "ws://localhost:8000"}},
            "env_id": "example", "seed": 0, "output_dir": "/example", "prompt": "press the button",
        })
        self.assertEqual(argv[argv.index("--policy-target-hz") + 1], "20")
        self.assertNotIn("--disturbance", argv)

    def test_observation_resolution_keeps_paper_defaults_and_allows_sensor_override(self):
        path = ROOT / "configs/ambench-table2.json"
        harness = _load_config(path, None, None)
        baselines.resolve(harness, path.parent, policy="harness")
        resolve_observations(harness, path.parent)
        self.assertEqual(harness["observations"], {"cameras": ["wrist"], "depth_source": "estimated"})
        resolve_observations(harness, path.parent, cameras=["wrist", "front"], depth_source="sensor")
        resources = observation_resources(harness)
        self.assertTrue(resources["renderer_depth_for_policy"])
        self.assertEqual(resources["rgb_cameras"], ["wrist", "front"])
        self.assertIsNone(resources["metric_depth_checkpoint"])
        self.assertIn("metric_point_cloud", resources["tools"]["grasp_pose"]["inputs"])

    def test_openpi_paper_omits_front_even_with_video_and_rejects_depth(self):
        path = ROOT / "configs/ambench-table2.json"
        config = _load_config(path, None, None)
        config["video_cameras"] = ["base_camera"]
        baselines.resolve(config, path.parent, policy="openpi", url="ws://localhost:8000")
        resolve_observations(config, path.parent)
        argv = baselines.amb_eval_args({
            "config": config, "env_id": "example", "seed": 0, "output_dir": "/example", "prompt": "press",
        })
        self.assertIn("--wrist-only", argv)
        self.assertIn("base_camera", argv)
        with self.assertRaisesRegex(ValueError, "no depth field"):
            resolve_observations(config, path.parent, depth_source="sensor")

    def test_airvla_original_camera_contract_is_fixed(self):
        path = ROOT / "configs/air-vla.json"
        config = _load_config(path, None, None)
        baselines.resolve(config, path.parent, policy="airvla_vla", all_tasks=True)
        with self.assertRaisesRegex(ValueError, "original observation contract"):
            resolve_observations(config, path.parent, cameras=["wrist"])
        resolve_observations(config, path.parent)
        self.assertEqual(config["observations"]["cameras"],
                         ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"])

    def test_airvla_hybrid_policy_uses_four_rgb_views_and_mpc(self):
        path = ROOT / "configs/air-vla.json"
        config = _load_config(path, None, None)
        baselines.resolve(config, path.parent, policy="openpi", action_semantics=baselines.AIRVLA_HYBRID_ACTIONS)
        resolve_observations(config, path.parent)
        self.assertEqual(config["policy_hz"], 20)
        self.assertEqual(config["controller"], "mpc")
        self.assertEqual(config["observations"]["cameras"],
                         ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"])
        self.assertFalse(observation_resources(config)["renderer_produces_depth"])
        with self.assertRaisesRegex(ValueError, "four RGB"):
            resolve_observations(config, path.parent, cameras=["wrist"])

    def test_comparison_rejects_different_paired_seeds(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, seed in (("harness", 1), ("vla", 2)):
                (root / name).mkdir()
                (root / name / "manifest.json").write_text(json.dumps({"schedule": [{"seed": seed}]}))
            with self.assertRaisesRegex(ValueError, "different tasks, seeds, or prompts"):
                compare(root, dry_run=True)

    def test_macro_subtask_excludes_tasks_without_a_criterion(self):
        stats = _macro({
            0: {"task": "button", "success": False, "subtask_completion": None},
            1: {"task": "lemon", "success": True, "subtask_completion": 1.0},
            2: {"task": "lemon", "success": False, "subtask_completion": 0.5},
        })
        self.assertEqual(stats["macro_success_rate"], 0.25)
        self.assertEqual(stats["macro_subtask_completion"], 0.75)
        self.assertEqual(stats["tasks_with_subtasks"], 1)
