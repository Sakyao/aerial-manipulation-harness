"""Checks for target identity, matched resets, and the paired denominator."""

from contextlib import redirect_stdout
from io import StringIO
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ambench_harness.adapters.ambench_ee_policy import AmbenchEndEffectorPolicy
from ambench_harness.airvla_grasp import ZERO_SHOT, GraspTrial, instance_mask, matches_reset
from ambench_harness.grasp_eval import ROOT, build_cases, main, native_row, run_batches, summarize, wait_for_worker, worker
from ambench_harness.tools.backends import GRASP_POSE_BACKENDS
from ambench_harness.tools.backends.grasp import plan_ranked_grasps
from ambench_harness.tools import Step, ToolUnavailable


class GraspEvalTest(unittest.TestCase):
    def test_contact_thresholds_are_recorded_before_trials_start(self):
        def plan(*options):
            with redirect_stdout(StringIO()) as log:
                main(["--config", str(ROOT / "configs/air-vla.json"), "--dry-run",
                      "--cases", str(ROOT / "configs/grasp-meat-can-seeded.json"),
                      "--methods", "ggcnn", "grconvnet_v2", "--case-limit", "1", *options])
            return json.loads(log.getvalue())

        self.assertNotIn("contact_stop_n", plan())
        guarded = ["--approach", "force_guarded", "--closure-check", "position_or_contact"]
        self.assertNotIn("contact_stop_n", plan(*guarded, "--references-only"))
        from ambench_harness.tools.contact_guard import TOUCH
        self.assertEqual(plan(*guarded)["contact_stop_n"], {"ggcnn": TOUCH, "grconvnet_v2": TOUCH})

    def test_parallel_solver_metadata_is_opt_in(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ACADOS_SOURCE_DIR=tmp):
            def plan():
                with redirect_stdout(StringIO()) as log:
                    main(["--config", str(ROOT / "configs/air-vla.json"), "--dry-run",
                          "--cases", str(ROOT / "configs/grasp-meat-can-seeded.json"),
                          "--methods", "grconvnet_v2", "--case-limit", "1"])
                return json.loads(log.getvalue())

            default = plan()
            self.assertNotIn("parallel_acados", default)
            (Path(tmp) / "lib").mkdir()
            (Path(tmp) / "lib/libacados.so").write_bytes(b"fixture")
            (Path(tmp) / "solver-threads").write_text("4\n")
            parallel = plan()
            self.assertEqual(parallel.pop("parallel_acados"), {
                "path": str(Path(tmp).resolve()), "compiled_threads": 4,
                "library_sha256": hashlib.sha256(b"fixture").hexdigest(),
            })
            self.assertEqual(default, parallel)

    def test_batch_watchdog_times_out_on_stalled_trial(self):
        with TemporaryDirectory() as tmp:
            process = Mock(args=["worker"])
            process.wait.side_effect = subprocess.TimeoutExpired(process.args, 1)
            requests = [Path(tmp) / case / "request.json" for case in ("a", "b")]
            requests[0].parent.mkdir()
            (requests[0].parent / "result.json").write_text("{}")
            with patch("ambench_harness.grasp_eval.monotonic", side_effect=[0., 8., 10., 19.]):
                with self.assertRaises(subprocess.TimeoutExpired):
                    wait_for_worker(process, 10, requests)
            process.wait.assert_called_once_with(timeout=1.)

    def test_batch_requires_frozen_references_and_one_planar_backend(self):
        for args in (["--methods", "ggcnn"],
                     ["--methods", "ggcnn", "grconvnet_v2", "--references-from", "."],
                     ["--methods", "gpd", "--references-from", "."]):
            with self.assertRaises(SystemExit):
                main(["--batch-size", "2", "--dry-run", *args])

    def test_batch_uses_native_rates_and_rejects_rate_overrides(self):
        for configuration, cases, hz, render in (
            ("ambench-lemon-grasp", "grasp-lemon-cases", 120, 120),
            ("air-vla", "grasp-meat-can-seeded", 50, "on_demand"),
        ):
            base = ["--config", str(ROOT / f"configs/{configuration}.json"),
                    "--cases", str(ROOT / f"configs/{cases}.json"), "--methods", "grconvnet_v2",
                    "--case-limit", "2", "--dry-run"]

            def plan(*options):
                with redirect_stdout(StringIO()) as log:
                    self.assertEqual(main([*base, *options]), 0)
                return json.loads(log.getvalue())

            with TemporaryDirectory() as tmp:
                native = plan()
                self.assertNotIn("grasp_mpc_hz", native)
                (Path(tmp) / "manifest.json").write_text(json.dumps(native))
                batch = ["--references-from", tmp, "--batch-size", "2"]
                result = plan(*batch)
                self.assertEqual((result["grasp_mpc_hz"], result["render_hz"]), (hz, render))
                for option in ("--mpc-hz", "--render-hz"):
                    with self.assertRaises(SystemExit):
                        plan(*batch, option, "60")

    def test_air_batch_restores_free_bodies_without_accumulating_seed_offsets(self):
        from scipy.spatial.transform import Rotation
        with patch.object(sys, "path", [str(ROOT / "benchmarks/air_vla/scripts"), *sys.path]):
            from amg_airvla.runtime import BatchScene
        target = "/World/meat_can"
        source = np.array([[1., 2., 3., *Rotation.from_euler("x", 90, degrees=True).as_quat()]])
        other = source.copy()
        views = {}
        for path, transform in ((target, source), ("/World/box", other)):
            view = Mock()
            view.get_transforms.return_value.numpy.return_value = transform
            view.get_velocities.return_value.numpy.return_value = np.zeros((1, 6))
            views[path] = SimpleNamespace(view=view)
        trial = SimpleNamespace(target=target, case={"offset": [.1, -.2, -60.]})
        with patch("amg_airvla.settling.dynamic_scene_views", return_value=views):
            batch = BatchScene(None, {"robot": SimpleNamespace(device="cpu")}, None, trial)
        source[0, 0] = 55.
        other[0, 2] = 4.
        batch.save_settled_background()
        other[0, 2] = 55.
        fake_warp = SimpleNamespace(array=lambda data, **kwargs: np.array(data), uint32=int, float32=float)
        with patch.dict(sys.modules, warp=fake_warp):
            for offset in ([.2, .2, 55.], [.3, -.1, 30.]):
                trial.case["offset"] = offset
                batch.restore(trial)
        pose = views[target].view.set_transforms.call_args.args[0][0]
        np.testing.assert_allclose(pose[:3], [1.2, 2.1, 3.])
        np.testing.assert_allclose(Rotation.from_quat(pose[3:]).as_matrix(),
                                   Rotation.from_euler("xz", [90, 90], degrees=True).as_matrix(), atol=1e-7)
        self.assertEqual(views["/World/box"].view.set_transforms.call_args.args[0][0, 2], 4.)
        for body in views.values():
            self.assertEqual(body.view.set_velocities.call_count, 2)

    def test_batch_reads_requests_in_order_and_keeps_distinct_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [{"id": str(n), "seed": n, "target": "lemon"} for n in (101, 103, 105)]
            for case in cases:
                ref = root / "refs" / case["id"] / "reference"
                ref.mkdir(parents=True)
                (ref / "grasp.json").write_text(json.dumps(dict(
                    case_id=case["id"], method="capture", outcome="reference_ready")))
                for name in ("observation.npz", "target_mask.png", "initial_rgb.png"):
                    (ref / name).write_text(case["id"])
            args = SimpleNamespace(methods=["ggcnn"], references_from=root / "refs", batch_size=2,
                                   worker_timeout=300, duration=18, video=True, policy_url=None)
            groups = []

            def simulate(requests):
                groups.append([req["case"]["seed"] for req in requests])
                for req in requests:
                    uid = req["case"]["id"]
                    self.assertEqual((Path(req["reference"]) / "observation.npz").read_text(), uid)
                    trial = dict(case_id=uid, method="ggcnn", outcome="no_grasp", success=False)
                    (Path(req["output"]) / "result.json").write_text(json.dumps(dict(grasp_trial=trial)))
                return 0

            with patch("ambench_harness.ambench_grasp.worker", side_effect=simulate), \
                 patch("ambench_harness.grasp_eval.run_worker", side_effect=lambda p, t, paths: (worker(p), None)):
                self.assertEqual(run_batches(root, cases, {"benchmark": "ambench"}, args), 0)
            self.assertEqual(groups, [[101, 103], [105]])
            summary = json.loads((root / "results.json").read_text())
            self.assertEqual(summary["paired_case_ids"], ["101", "103", "105"])
            self.assertEqual(summary["methods"]["ggcnn"]["no_grasp"], 3)
            timings = json.loads((root / "batch-timings.json").read_text())
            self.assertEqual([r["cases"] for r in timings], [["101", "103"], ["105"]])

    def test_final_grasp_backends_match_registry_and_paired_evaluator(self):
        methods = {"geometry", "ggcnn", "grconvnet_v2", "gpd", "gpd_amg", "graspgen", "graspmolmo"}
        self.assertEqual(set(GRASP_POSE_BACKENDS), methods)
        with redirect_stdout(StringIO()) as output:
            main(["--config", str(ROOT / "configs/ambench-lemon-grasp.json"), "--methods",
                  *sorted(methods), "--case-limit", "1", "--dry-run"])
        manifest = json.loads(output.getvalue())
        self.assertEqual(set(manifest["grasp_pose_protocols"]), methods)
        self.assertEqual(manifest["grconvnet_v2_projection_depth"], "surface")
        self.assertFalse(manifest["graspgen_filter_collisions"])

    def test_weight_comparison_uses_one_adapter_for_each_benchmark(self):
        for configuration, methods, adapter_key in (
            ("air-vla.json", ("pi05_zero_shot_airvla", "pi05_airvla_meat"), "action_adapter"),
            ("ambench-lemon-grasp.json", ("pi05_zero_shot_ambench_ee", "pi05_ambench_lemon"), "openpi_config"),
        ):
            with self.subTest(configuration=configuration), redirect_stdout(StringIO()) as stream:
                self.assertEqual(main([
                    "--config", str(ROOT / "configs" / configuration), "--methods", *methods,
                    "--policy-url", "ws://127.0.0.1:8100", "--finetuned-policy-url", "ws://127.0.0.1:8101",
                    "--finetuned-checkpoint-id", "fixture-lora", "--case-limit", "1", "--dry-run",
                ]), 0)
                manifest = json.loads(stream.getvalue())
                zero, trained = (manifest[name] for name in methods)
                self.assertEqual(zero[adapter_key], trained[adapter_key])
                self.assertEqual(zero["prompt"], trained["prompt"])
                self.assertEqual(zero["checkpoint"], "pi05_base")
                self.assertEqual(trained["checkpoint"], "fixture-lora")
                self.assertNotEqual(zero["policy_url"], trained["policy_url"])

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

    def test_seeded_starts_are_independent_and_offset_the_tool_from_the_sampled_target(self):
        with TemporaryDirectory() as root:
            task_file = Path(root) / "tasks.json"
            task_file.write_text(json.dumps([
                {"usd": "manipulation_room.usd", "cmd": "pick_can", "type": "place",
                 "target": "/World/can", "container": "/World/plate"}]))
            spec = {"seeds": [101, 102], "xy_range_m": .14, "yaw_range_deg": 180,
                    "tool_xy_range_m": .09, "tool_height_range_m": [.27, .42],
                    "targets": [{"task": "manipulation_room__pick_can"}]}
            cases = build_cases(spec, task_file)
            self.assertEqual(cases[1:], build_cases({**spec, "seeds": [102]}, task_file))
        self.assertNotEqual(cases[0]["offset"], cases[1]["offset"])
        for case in cases:
            self.assertTrue(np.all(np.abs(case["offset"][:2]) <= .14))
            self.assertTrue(np.all(np.abs(np.subtract(case["tool_offset_m"][:2],
                                                      case["offset"][:2])) <= .09))
            self.assertTrue(.27 <= case["tool_offset_m"][2] <= .42)

    def test_explicit_object_and_robot_starts_make_a_paired_grid(self):
        with TemporaryDirectory() as root:
            task_file = Path(root) / "tasks.json"
            task_file.write_text(json.dumps([
                {"usd": "manipulation_room.usd", "cmd": "pick_can", "type": "place",
                 "target": "/World/can", "container": "/World/plate"}]))
            cases = build_cases({"seed": 42, "targets": [{
                "task": "manipulation_room__pick_can",
                "object_positions_m": {"original": [0., 0.], "side": [.04, 0.]},
                "tool_positions_m": {"original": [0., 0., .30], "higher": [0., 0., .35]},
            }]}, task_file)
        self.assertEqual(len({case["id"] for case in cases}), 4)
        trial = GraspTrial({"case": cases[-1], "method": "geometry", "output": ".", "reference": "."})
        task = trial.start_task({}, {"objects": {"/World/can": [1., 2., 3.]}})
        np.testing.assert_allclose(task["spawn_tool_position_m"], [1., 2., 3.35])
        self.assertEqual(cases[-1]["offset"], [.04, 0., 0.])

    def test_recorded_approach_uses_scene_spawn_and_waits_before_policy_observation(self):
        profile = {"source": "test demonstration", "spawn_base_xyz_m": [-1., 0., .8],
                   "spawn_arm_deg": [0., -45., 0., -135., 0., 90., 45.],
                   "waypoints": [[.1, 0., .3, 1., 0., 0., 0.]]}
        trial = GraspTrial({"case": {"target": "/World/can", "approach_profile": profile},
                            "method": "geometry", "output": ".", "reference": "."})
        task = trial.start_task({}, {"objects": {"/World/can": [0., 0., .1]}})
        self.assertEqual(task["spawn_base_position_m"], [-1., 0., .8])
        self.assertNotIn("spawn_tool_position_m", task)
        pose = Mock(side_effect=AssertionError("recorded approach must not query target truth"))
        goal = np.array([.1, 0., .3, 1., 0., 0., 0., 1.])
        robot = {"gripper_finger_m": .04}
        for t in (0., .1):
            np.testing.assert_allclose(trial._approach_action(t, pose, robot, goal[:3], goal[3:7], goal), goal)
            self.assertFalse(trial.needs_observation(t))
        trial._approach_action(.2, pose, robot, goal[:3], goal[3:7], goal)
        self.assertTrue(trial.needs_observation(.22))
        pose.assert_not_called()
        self.assertEqual(trial.diagnostics["approach_alignment"], "recorded_waypoints")
        self.assertIsNone(trial.initial)

    def test_zero_shot_scores_the_first_close_and_stops_on_reopen(self):
        trial = GraspTrial({"case": {"target": "/World/can"}, "method": ZERO_SHOT,
                            "output": ".", "reference": "."})
        trial.initial = {"poses": {"/World/can": [0., 0., .2]}}
        open_jaw = np.array([0., 0., .5, 1., 0., 0., 0., 1.])
        close_jaw = open_jaw.copy()
        close_jaw[-1] = -1.
        trial.vla = Mock(side_effect=[close_jaw, open_jaw])
        obs = {"time_s": .20, "robot": {"gripper_finger_m": .04}}
        target = np.array([0., 0., .2])
        np.testing.assert_equal(trial._vla_command(obs, open_jaw, target, open_jaw), close_jaw)
        obs["time_s"] = .31
        np.testing.assert_equal(trial._vla_command(obs, close_jaw, target, close_jaw), close_jaw)
        self.assertEqual(trial.outcome, "first_grasp_reopened")
        self.assertFalse(trial.success)

    def test_ambench_vla_preserves_the_official_absolute_ee8_targets(self):
        client = Mock()
        actions = np.zeros((50, 8))
        actions[:, 0] = np.arange(50) / 100.
        actions[:, 3] = 1.
        actions[:, -1] = -.5
        client.infer.return_value = {"actions": actions}
        policy = AmbenchEndEffectorPolicy(client, "pick the lemon", Path("."))
        payload = {"am_bench/ee_pos": np.array([1., 0., .4]), "prompt": "pick the lemon"}
        rows = [policy({"robot": payload, "cameras": {}}) for _ in range(9)]
        np.testing.assert_array_equal(rows, actions[[0, 1, 2, 3, 4, 5, 6, 7, 0]])
        self.assertEqual(client.infer.call_count, 2)
        self.assertIs(client.infer.call_args.args[0], payload)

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

    def test_out_of_range_grasp_width_is_reported_before_motion(self):
        gripper = SimpleNamespace(closed_width=0., open_width=.08)
        context = SimpleNamespace(gripper=gripper, diagnostics={})
        grasp = np.array([0., 0., .3, *np.eye(3).ravel(), .8, .1176])
        with self.assertRaisesRegex(ToolUnavailable, "no_compatible_grconvnet_v2_grasp"):
            plan_ranked_grasps([grasp], None, context, "ee_camera", "grconvnet_v2", .21)
        self.assertEqual(context.diagnostics["candidate_rejections"], {"width_outside_gripper_limits": 1})
        self.assertEqual(context.diagnostics["rejected_width_range_m"], [.1176, .1176])
        self.assertEqual(context.diagnostics["gripper_width_limits_m"], [0., .08])
        self.assertNotIn("selected_grasp", context.diagnostics)

        with TemporaryDirectory() as root:
            output = Path(root)
            reference = {"case_id": "can", "method": "capture", "outcome": "reference_ready",
                         "success": False, "result_dir": str(output / "can/reference")}
            result = {**reference, "method": "grconvnet_v2", "outcome": "no_grasp", "sim_seconds": .2,
                      "diagnostics": context.diagnostics, "result_dir": str(output / "can/grconvnet_v2")}
            self.assertTrue(summarize(output, [reference], [result], ("grconvnet_v2",)))
            report = (output / "report.md").read_text()
            self.assertIn("预测 117.6 mm，夹爪 0.0–80.0 mm", report)
            self.assertIn("| 0.20 |", report)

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
