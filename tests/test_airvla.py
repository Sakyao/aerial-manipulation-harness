import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ambench_harness.airvla import catalogue, schedule
from ambench_harness.airvla_worker import normalize_result
from ambench_harness.cli import _run_episode


class AirVlaTest(unittest.TestCase):
    def test_schedule_uses_native_scene_indices_and_labels_repeats(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "tasks.json"
            path.write_text(json.dumps([
                {"usd": "object_room.usd", "cmd": "open_drawer"},
                {"usd": "manipulation_room.usd", "cmd": "place_cube"},
                {"usd": "object_room.usd", "cmd": "place_mug"},
            ]))
            self.assertEqual(len(catalogue(path)), 3)
            tasks = ["object_room__place_mug", "manipulation_room__place_cube"]
            plan = schedule({"tasks": tasks, "seeds": [3, 4],
                             "platform": "quad_panda", "air_vla": {"task_file": str(path)}})
        self.assertEqual([item["task_index"] for item in plan], [1, 1, 0, 0])
        self.assertEqual([item["seed"] for item in plan], [3, 4, 3, 4])
        self.assertEqual(plan[0]["prompt"], "place mug")
        self.assertEqual(plan[0]["seed_semantics"], "replicate_id_fixed_scene")

    def test_native_physics_result_not_legacy_score_sets_success(self):
        request = {"task": "example", "env_id": "AIR-VLA/test", "seed": 0, "benchmark": "air-vla",
                   "seed_semantics": "replicate_id_fixed_scene", "output_dir": "/example"}
        native = {"success": False, "legacy_success": True, "success_protocol": "airvla_amg_physical_v1",
                  "physical_verification": {"subtasks_done": [True, False]}, "video": "overview.mp4"}
        result = normalize_result(request, native, {"failure": "motion_unreached"}, 5., 0)
        self.assertEqual(result["status"], "policy_failed")
        self.assertEqual(result["official_subtasks"], {"subtask_1": True, "subtask_2": False})
        self.assertEqual(result["videos"]["scene_camera"], "/example/overview.mp4")
        self.assertTrue(result["legacy_success"])
        self.assertFalse(result["success"])

    def test_scheduler_preserves_native_result_when_simulator_closes_the_process(self):
        child = (
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "native = Path(json.loads(Path(sys.argv[1]).read_text())['output_dir'])\n"
            "(native / 'result.json').write_text(json.dumps({'success': True, "
            "'physical_verification': {'subtasks_done': [True]}}))\n"
            "(native / 'harness_events.json').write_text(json.dumps({'skill': 'acquire_and_place'}))\n"
            "os._exit(0)\n"
        )
        planned = {"task": "example", "env_id": "AIR-VLA/test", "seed": 0, "benchmark": "air-vla",
                   "seed_semantics": "replicate_id_fixed_scene"}
        with TemporaryDirectory() as directory:
            base = Path(directory)
            config = {"benchmark": "air-vla", "device": "cuda:0", "worker_timeout_s": 5,
                      "air_vla": {"python": sys.executable, "acados": "/example"}}
            with patch("ambench_harness.airvla.worker_command",
                       side_effect=lambda _, path: [sys.executable, "-c", child, str(path)]):
                result = _run_episode(planned, config, base)
            self.assertTrue((base / "episodes/example/0/result.json").is_file())
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["official_subtasks"], {"subtask_1": True})
