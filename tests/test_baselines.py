"""Verify the evaluation policy switch and the native result contracts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ambench_harness import airvla, baselines
from ambench_harness.airvla_baseline import native_task


class BaselineTest(unittest.TestCase):
    def test_openpi_uses_same_ambench_environment_and_seed(self):
        config = {"benchmark": "ambench", "device": "cuda:0", "disturbance": False,
                  "video_cameras": ["ee_camera"]}
        baselines.resolve(config, Path.cwd(), policy="openpi", url="ws://127.0.0.1:8000")
        request = {"config": config, "env_id": "PressButton-Am-FAHexa-Abs-MPC-Direct-v0",
                   "seed": 101, "prompt": "press the button", "output_dir": "/example"}
        args = baselines.amb_eval_args(request)
        self.assertEqual(args[args.index("--task") + 1], request["env_id"])
        self.assertEqual(args[args.index("--seed") + 1], "101")
        self.assertEqual(args[args.index("--port") + 1], "8000")

    def test_airvla_openpi_selects_the_hybrid_mpc_worker(self):
        config = {"benchmark": "air-vla", "platform": "quad_panda", "air_vla": {}}
        baselines.resolve(config, Path.cwd(), policy="openpi", url="ws://127.0.0.1:8000")
        self.assertEqual(config["policy_options"]["action_semantics"], baselines.AIRVLA_HYBRID_ACTIONS)
        self.assertFalse(baselines.uses_native_baseline(config))
        self.assertTrue(baselines.uses_native_baseline({"benchmark": "ambench", "policy": "openpi"}))

    def test_airvla_requires_panda_for_the_native_action_contract(self):
        config = {"benchmark": "air-vla", "platform": "amg", "air_vla": {}}
        with self.assertRaisesRegex(ValueError, "quad_panda"):
            baselines.resolve(config, Path.cwd(), policy="airvla_vla")

    def test_native_airvla_uses_the_same_task_index_with_non_generated_scene(self):
        with TemporaryDirectory() as tmp:
            task_file = Path(tmp) / "tasks.json"
            task_file.write_text(json.dumps([{"usd": "object_room.usd", "cmd": "other"},
                                             {"usd": "long_room_local.usd", "cmd": "target"}]))
            task = native_task({
                "config": {"air_vla": {"task_file": str(task_file)}}, "task_index": 0, "scene": "long_room",
            })
        self.assertEqual(task, {"usd": "long_room.usd", "cmd": "target"})

    def test_original_judge_does_not_score_drawer_closure(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_file = root / "tasks.json"
            task_file.write_text(json.dumps([
                {"usd": "object_room.usd", "cmd": "open drawer", "type": "drawer", "operation": "open"},
                {"usd": "object_room.usd", "cmd": "close drawer", "type": "drawer", "operation": "close"},
            ]))
            config = {"benchmark": "air-vla", "platform": "quad_panda", "air_vla": {"task_file": str(task_file)},
                      "tasks": list(airvla.catalogue(task_file))}
            baselines.resolve(config, root, policy="airvla_vla", all_tasks=True)
        self.assertEqual(config["tasks"], ["object_room__open_drawer"])
        self.assertIn("object_room__close_drawer", config["unscored_tasks"])

    def test_native_ambench_result_records_requested_policy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eval_summary.json").write_text(json.dumps({
                "status": "completed", "summary": {"eval_wall_time_s": 1.4}, "rollouts": [{
                    "success": True, "termination_reason": "success", "executed_steps": 90,
                    "criteria": {"held": True},
                }],
            }))
            (root / "baseline_runtime.json").write_text(json.dumps({"sim_step_s": 0.01}))
            result = baselines.read_result({
                "task": "LemonHarvesting", "env_id": "demo", "seed": 1,
                "output_dir": tmp, "config": {"policy": "act"},
            })
        self.assertEqual(result["policy"], "act")
        self.assertEqual(result["official_subtasks"], {"held": True})
        self.assertAlmostEqual(result["sim_seconds"], .9)
        self.assertAlmostEqual(result["wall_seconds"], 1.4)

    def test_dry_run_policy_config_can_show_unavailable_model(self):
        config = {"benchmark": "ambench"}
        baselines.resolve(config, Path.cwd(), policy="act")
        self.assertEqual(config["policy"], "act")
        with self.assertRaisesRegex(ValueError, "--checkpoint"):
            baselines.require_policy_source(config)
