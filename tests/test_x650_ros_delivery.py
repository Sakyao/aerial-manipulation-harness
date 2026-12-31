"""The I1 simulator must not advance on stale or incomplete ROS commands."""
import numpy as np
import pytest

from ambench_harness.x650 import ros_i1


STATE = (np.array([0., 0., 1.]), np.eye(3), np.zeros(3), np.zeros(3),
         np.array([-.9, .6, -1.2]), np.array([.021, .020]), np.zeros(4))
EXPECTED = np.array([1., .5, .3, 1.1, -.1, 0., .1, -.3, -.9, .6, -1.2, .015])


class Endpoint:
    def __init__(self, issue=None):
        self.issue = issue
        self.reference_seq = 15
        self.ref_stamp = .99
        self.polls = 0

    def send_state(self, **values):
        np.testing.assert_array_equal(values["orientation"], [1., 0., 0., 0.])
        np.testing.assert_array_equal(values["gripper"], STATE[5])
        assert values["stamp"] == 1.

    def poll_reference(self, stamp):
        self.polls += 1
        if self.polls == 1 or self.issue == "stale":
            return {"position": [0., 0., 0.]}
        self.reference_seq += 1
        self.ref_stamp = stamp
        if self.issue == "stop":
            return None
        ref = dict(position=EXPECTED[1:4], velocity=EXPECTED[4:7], yaw=EXPECTED[7],
                   arm=EXPECTED[8:11], gripper=EXPECTED[11])
        if self.issue == "missing":
            del ref["gripper"]
        if self.issue == "wrong":
            ref["velocity"] = np.zeros(3)
        return ref


def test_lockstep_receives_current_pair(tmp_path):
    p = ros_i1.plan(tmp_path, EXPECTED[:1], EXPECTED[None, 1:4], EXPECTED[None, 4:7],
                    EXPECTED[7:8], EXPECTED[8:11], EXPECTED[11:])
    np.testing.assert_array_equal(np.loadtxt(tmp_path / "ros_plan.csv", delimiter=",", skiprows=1), EXPECTED)
    endpoint = Endpoint()
    row = ros_i1.exchange(endpoint, STATE, p[0])
    np.testing.assert_array_equal(row, np.r_[EXPECTED, 16, 1.])
    assert endpoint.polls == 2


@pytest.mark.parametrize("issue", ["stop", "missing", "wrong", "stale"])
def test_no_local_fallback_for_bad_commands(issue):
    with pytest.raises(TimeoutError if issue == "stale" else RuntimeError):
        ros_i1.exchange(Endpoint(issue), STATE, EXPECTED, timeout=.02 if issue == "stale" else 1.)
