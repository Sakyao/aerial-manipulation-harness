"""Regression tests for independent GPD selection, no Isaac or GPU required."""

import unittest

from ambench_harness.tools.backends.gpd import full_config
from ambench_harness.tools.backends.gpd.score import Candidate, select


def pick(*items):
    return select(
        items,
        gravity=(0.0, 0.0, -1.0),
        nominal_joints=(0.0, 0.0),
        joint_diameter=10.0,
        width_limits=(0.0, 0.08),
    )


class GpdSelectionTest(unittest.TestCase):
    def test_equation_one(self):
        # One side grasp halfway across joint space and halfway up the pile.
        a = Candidate(4, 0.04, (1, 0, 0), 0.5, ((3.0, 4.0),))
        b = Candidate(9, 0.04, (0, 0, -1), 1.0, ((0.0, 0.0),))
        c = Candidate(10, 0.09, (0, 0, 1), 100.0, ((0.0, 0.0),))
        d = Candidate(11, 0.04, (0, 0, 1), 100.0, ())
        (w,) = pick(a, b, c, d)
        self.assertEqual(w.source_id, 4)
        self.assertAlmostEqual(w.score, 0.5 * 0.5 * 0.95)
        self.assertEqual(pick(c, d), ())

    def test_branch_and_symmetry(self):
        a = Candidate(0, 0.04, (0, 0, 1), 0.25, ((5.0, 0.0),))
        b = Candidate(1, 0.04, (0, 0, 1), 0.25, ((4.0, 0.0), (1.0, 0.0)))
        (w,) = pick(a, b)
        self.assertEqual((w.source_id, w.joints), (1, (1.0, 0.0)))
        self.assertAlmostEqual(w.score, 0.9)

    def test_no_unchecked_ik(self):
        with self.assertRaises(ValueError):
            pick(Candidate(1, 0.04, (0, 0, 1), 0.25, None))

    def test_detector_config(self):
        source = "num_selected = 5\nnum_threads = 4\nweights_file = x\n"
        self.assertEqual(full_config(source), source.replace("= 5", "= 10000"))
        with self.assertRaises(ValueError):
            full_config("num_threads = 4")
