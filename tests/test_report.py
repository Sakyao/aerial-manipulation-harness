import csv
import json
import tempfile
import unittest
from pathlib import Path

from ambench_harness.report import write_report


class ReportTest(unittest.TestCase):
    def test_preserves_outcomes_and_marks_incomplete_telemetry(self):
        episodes = [
            {
                "task": "Pick",
                "env_id": "Test-Pick-v0",
                "seed": 12,
                "status": "success",
                "success": True,
                "official_subtasks": {"pickup": True},
                "sim_seconds": 4.0,
                "wall_seconds": 10.0,
                "events": [
                    {"kind": "vlm", "duration_s": 3.0, "blocked_start_s": 0.0, "blocked_end_s": 3.0,
                     "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.02},
                    {"kind": "tool", "tool": "pick", "backend": "geometry", "outcome": "success",
                     "duration_s": 4.0, "blocked_start_s": 2.0, "blocked_end_s": 6.0},
                ],
            },
            {
                "task": "Pick",
                "env_id": "Test-Pick-v0",
                "seed": 13,
                "status": "timeout",
                "success": False,
                "official_subtasks": {"pickup": False},
                "sim_seconds": 8.0,
                "wall_seconds": 30.0,
                "events": [{"kind": "vlm", "duration_s": 1.0, "blocked_s": 1.0,
                            "input_tokens": 50, "stage": "approach"}],
            },
            {
                "task": "Inspect",
                "env_id": "Test-Inspect-v0",
                "seed": 12,
                "status": "infra_error",
                "success": False,
                "error": '<script>"will not run"</script>',
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            report = write_report(output_dir, {"seed_set": [12, 13]}, episodes)
            self.assertEqual(json.loads((output_dir / "eval_summary.json").read_text()), report)
            with (output_dir / "episodes.csv").open(newline="") as csv_file:
                csv_rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(csv_rows), 3)
            self.assertEqual(csv_rows[0]["blocked_union_seconds"], "6.0")
            self.assertEqual(csv_rows[1]["blocked_union_seconds"], "")
            self.assertEqual(csv_rows[2]["error"], episodes[2]["error"])
            html = (output_dir / "dashboard.html").read_text()
            self.assertIn("&lt;script&gt;&quot;will not run&quot;&lt;/script&gt;", html)
            self.assertNotIn("<script>", html)

        overall = report["overall"]
        self.assertEqual(overall["success_rate"], 0.5)
        self.assertEqual(overall["success_per_attempt"], 1 / 3)
        self.assertIsNone(report["by_task"]["Inspect"]["success_rate"])
        self.assertEqual(overall["timing"]["wall_seconds"], {"samples": 2, "missing": 1, "p50": 20.0, "p95": 29.0})
        self.assertEqual(overall["timing"]["blocked_union_seconds"]["samples"], 1)
        self.assertEqual(overall["official_subtasks"]["pickup"], {"passed": 1, "reported": 2})
        self.assertEqual(overall["vlm"]["input_tokens"], {"total": 150, "samples": 2, "missing": 0})
        self.assertEqual(overall["vlm"]["output_tokens"], {"total": 20, "samples": 1, "missing": 1})
        self.assertEqual(overall["vlm"]["calls_missing_tokens"], 1)
        self.assertEqual(overall["vlm"]["reported_cost_usd"], {"total": 0.02, "samples": 1, "missing": 1})
        self.assertEqual(report["by_tool"][0]["outcomes"], {"success": 1})
        self.assertEqual(report["failure_breakdown"][-1]["last_reported_stage"], "approach")

    def test_creates_artifacts_for_empty_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "evaluation"
            summary = write_report(output_dir, {}, [])
            self.assertEqual(len((output_dir / "episodes.csv").read_text().splitlines()), 1)
            self.assertTrue((output_dir / "dashboard.html").is_file())
        self.assertIsNone(summary["overall"]["success_rate"])
        self.assertIsNone(summary["overall"]["vlm"]["input_tokens"]["total"])
        self.assertEqual(summary["by_task"], {})
