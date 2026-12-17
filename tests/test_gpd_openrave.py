"""The two native tests require the isolated OpenRAVE build. No simulator."""
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.tools.backends import GRASP_POSE_BACKENDS, gpd
from ambench_harness.tools.backends.gpd.kinematics import pitch_solutions, rotations

native = pytest.mark.skipif("GPD_OPENRAVE_ROOT" not in os.environ, reason="native build not set")


def test_independent_selection():
    assert {x for x in GRASP_POSE_BACKENDS if x.startswith("gpd")} == {"gpd", "gpd_amg"}
    for name in ("gpd", "gpd_amg"):
        with pytest.raises(ValueError, match="live detector"):
            gpd.register(None, name, {"platform": "fa_hexa", "_choices": "old"}, "cpu", 101)


def test_parallel_axes():
    ref = np.array([1.51, 1.42, -0.09])
    limits = np.array([[-.4, 3.], [-np.pi, np.pi], [-np.pi, np.pi]])
    qs = np.array(list(pitch_solutions(1.2, ref, limits)))
    assert len(qs) > 1
    assert np.allclose(np.exp(1j*(qs @ [1., -1., 1.] - 1.2)), 1.)
    assert ((qs >= limits[:, 0]) & (qs <= limits[:, 1])).all()


@native
@pytest.mark.parametrize("seq", ["ZYX", "ZYZ"])
def test_ikfast_rotations(seq):
    root = Path(os.environ["GPD_OPENRAVE_ROOT"]) / "bin"
    for pitch in [0., np.pi/2, -np.pi/2, np.pi, .42]:
        r = Rotation.from_euler(seq, [.13, pitch, -.21]).as_matrix()
        q = rotations(root, seq, r)
        assert len(q)
        assert np.allclose(Rotation.from_euler(seq, q).as_matrix(), r, atol=2e-5, rtol=0)


@native
def test_openrave_self_and_point():
    from ambench_harness.tools.backends.gpd.collision import Checker
    from ambench_harness.tools.backends.gpd.model import tf

    class Model:
        names = ["a", "skip", "b"]
        palm = "skip"
        vertices = np.indices((2, 2, 2)).reshape(3, -1).T * .02 - .01
        mesh = {"a": vertices, "b": vertices}

    checker = Checker(Path(os.environ["GPD_OPENRAVE_ROOT"]))
    try:
        checker.start(Model(), np.array([[0., 0., 0.]]), .003)
        assert checker.hit({"a": tf(), "b": tf(x=[1., 0., 0.])}) == "a"
        assert checker.hit({"a": tf(x=[.011, 0., 0.]), "b": tf(x=[1., 0., 0.])}) is None
        assert checker.hit({"a": tf(x=[.99, .003, 0.]), "b": tf(x=[1., 0., 0.])}) == "a+b"
    finally:
        checker.close()
