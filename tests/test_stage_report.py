import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ambench_harness.stage_report import write_stage_report


class StageReportTest(unittest.TestCase):
    def test_saved_candidates_and_motion_failure_are_scored_separately(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            native = run / "episodes/Example/102/native"
            frame = native / "perception/0001"
            frame.mkdir(parents=True)
            (frame / "overlay.png").touch()
            (frame / "frame.json").write_text(json.dumps({"masks": {"1": "mask-1.png"},
                                                        "selected_mask": "selected-mask.png"}))
            trace = native / "grasp_trace/0001"
            trace.mkdir(parents=True)
            (trace / "grasps.csv").write_text("one\ntwo\n")
            (run / "manifest.json").write_text(json.dumps({"config": {"methods": {"segmentation": "sam2"}}}))
            episode = {"task": "Example", "seed": 102, "status": "policy_failed", "success": False,
                       "reason": "motion_unreached", "official_subtasks": {"placed": False}}
            (run / "episodes.jsonl").write_text(json.dumps(episode) + "\n")
            events = [
                {"kind": "transition", "stage": "select_skill", "skill": "acquire_and_place",
                 "outcome": "ok", "args": {"detach": False}},
                {"kind": "tool", "tool": "locate", "args": {"name": "object"}, "outcome": "ok",
                 "point_m": [1., 2., 3.], "proposals": {"front": {"boxes": [[1, 2, 3, 4]],
                     "visualization": "perception/0001/overlay.png"}}},
                {"kind": "tool", "tool": "grasp", "backend": "gpd", "outcome": "motion_unreached", "error_m": 0.42},
            ]
            (run / "tool_events.jsonl").write_text(
                "".join(json.dumps({"task": "Example", "seed": 102, **event}) + "\n" for event in events))

            dashboard = write_stage_report(run)
            self.assertIn("motion_unreached", dashboard.read_text())
            parsed = json.loads((run / "stage_results.json").read_text())
            rows = {row["stage"]: row for row in parsed["episodes"][0]["stages"]}
            self.assertEqual(rows["detection"]["boxes"], 1)
            self.assertEqual(rows["segmentation"]["state"], "ok")
            self.assertEqual(rows["grasp_candidates"]["candidates"], 2)
            self.assertEqual(rows["grasp_selection"]["state"], "ok")
            self.assertEqual(rows["grasp_execution"]["state"], "failed")
            self.assertEqual(rows["extract"]["state"], "not_applicable")
            self.assertEqual(rows["place"]["state"], "not_reached")
