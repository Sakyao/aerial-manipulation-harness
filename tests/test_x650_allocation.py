import numpy as np
import pytest

from ambench_harness.x650.model import X650Model
from ambench_harness.x650.allocation import Allocator, KF, OMEGA_MAX, KM


@pytest.mark.parametrize("variant", ["quad", "tilt"])
def test_allocation_reconstruct_real_rotor_wrench(variant):
    model = X650Model(variant)
    mass, com, _ = model.inertial()
    mixer = Allocator(model)
    request = np.array([1.2 if variant == "tilt" else 0., 0., mass * 9.81, .1, -.07, .05])
    angles = None
    for _ in range(15):
        output = mixer.allocate(request, com, angles)
        angles = output.tilt
    hubs, axes = model.rotors(angles)
    forces = axes * (KF * output.speed**2)[:, None]
    torques = np.cross(hubs - com, forces) - model.spin_signs[:, None] * KM * forces
    actual = np.r_[forces.sum(axis=0), torques.sum(axis=0)]
    np.testing.assert_allclose(actual, output.achieved, atol=1e-8)
    np.testing.assert_allclose(actual, request, atol=1e-7)
    assert np.ptp(output.thrust) > .5


def test_allocator_saturation_and_tilt_step():
    mixer = Allocator(X650Model("tilt"))
    command = mixer.allocate([200., 200., 450., 2., 0., 0.], np.zeros(3))
    assert np.max(np.abs(command.tilt)) <= .05
    assert np.all(command.speed <= OMEGA_MAX)
    assert np.all(command.speed >= 0)
    assert command.achieved[2] < 130
    with pytest.raises(ValueError):
        mixer.allocate([np.nan] * 6, np.zeros(3))
