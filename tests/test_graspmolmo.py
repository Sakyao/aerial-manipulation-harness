"""GraspMolmo interface checks. No simulator or model downloads required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ambench_harness.tools import ToolUnavailable, make_episode_registry
from ambench_harness.tools.backends.m2t2_graspmolmo import grasp_row, load_choice


class GraspMolmoTest(unittest.TestCase):
    def test_replay_checks_frame_seed_and_task(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            choice = dict(seed=101, prompt="pick", ref_sha256="abc", idx=8)
            (root / "a-101.json").write_text(json.dumps(choice))
            (root / "b-101.json").write_text(json.dumps(dict(choice, ref_sha256="xyz")))
            self.assertEqual(load_choice(root, 101, "pick", "abc"), choice)
            for args in [(102, "pick", "abc"), (101, "move", "abc"), (101, "pick", "def"),
                         (101, "pick", None)]:
                with self.assertRaises(ValueError):
                    load_choice(root, *args)
            (root / "c-101.json").write_text(json.dumps(choice))
            with self.assertRaises(ValueError):
                load_choice(root, 101, "pick", "abc")

    def test_selected_pose_axes_and_tcp(self):
        pose = np.eye(4)
        pose[:3, 3] = [.01, .02, .3]
        choice = dict(idx=2, count=4, T_cam=pose.tolist(), score=.42)
        for platform, tip, offset in [("quad_panda", .047, .065), ("fa_hexa", .180, -.0406)]:
            hand = SimpleNamespace(center=.144, tip_offset=[tip, 0., 0.])
            row, shift = grasp_row(choice, hand, platform)
            self.assertAlmostEqual(shift, offset)
            np.testing.assert_allclose(row[:3], [.01, .02, .3 + offset + tip])
            np.testing.assert_array_equal(row[3:12].reshape(3, 3), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
            self.assertEqual(row[12], .42)
            self.assertTrue(np.isnan(row[13]))

    def test_missing_choice_never_substitutes_a_pose(self):
        for count, reason in [(0, "m2t2_no_candidate"), (2, "graspmolmo_no_point")]:
            with self.assertRaisesRegex(ToolUnavailable, reason):
                grasp_row(dict(count=count, idx=None), None, "quad_panda")
        with self.assertRaises(ValueError):
            grasp_row(dict(idx=3, count=3, T_cam=np.eye(4)), None, "quad_panda")

    def test_registration_does_not_mutate_shared_preset(self):
        with TemporaryDirectory() as tmp:
            config = dict(platform="quad_panda", methods={"grasp_pose": "graspmolmo"},
                          device="cuda:0", backends={"graspmolmo": {"_choices": tmp}})
            registry = make_episode_registry(config, Path(tmp), 101)
            self.assertIn("graspmolmo", registry.backends()["grasp_pose"])
            self.assertEqual(config["backends"]["graspmolmo"], {"_choices": tmp})
