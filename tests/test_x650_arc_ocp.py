"""Independent checks for ARC-style X650 code generation. No physics engine."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ambench_harness.x650 import arc_ocp as arc
from ambench_harness.x650.model import X650Model


def robot():
    model = X650Model("tilt")
    arm = np.deg2rad([-55., 35., -70.])
    m, com, inertia = model.inertial(arm)
    return m, inertia, model.fk(arm)["gripper_tcp_link"][:3, 3] - com


def test_batch_layout_including_terminal_reference():
    m, inertia, offset = robot()
    ref = np.zeros((arc.N+1, arc.NX))
    ref[:, 9] = 1.
    ref[:, 0] = np.arange(len(ref))*arc.DT
    params = arc.parameters(m, inertia, ref, offset)
    assert params.shape == (33, 26)
    np.testing.assert_allclose(params[-1], np.r_[m, inertia.ravel(), ref[-1], offset])
    np.testing.assert_array_equal(params[0], arc.parameters(m, inertia, ref[0], offset))


@pytest.mark.parametrize("index,bad", [(0, 0.), (1, np.diag([0., .2, .3])),
                                       (1, np.triu(np.ones((3, 3)))), (2, np.zeros(13)),
                                       (2, np.ones(12)), (3, np.full(3, np.nan))])
def test_invalid_model_parameters(index, bad):
    m, tensor, arm = robot()
    values = [m, tensor, np.r_[np.zeros(9), 1., np.zeros(3)], arm]
    values[index] = bad
    with pytest.raises(ValueError):
        arc.parameters(*values)


@pytest.fixture(scope="module")
def evaluate():
    ca = pytest.importorskip("casadi")
    x, u, p = ca.SX.sym("x", arc.NX), ca.SX.sym("u", arc.NU), ca.SX.sym("p", arc.NP)
    f = ca.Function("evaluate", [x, u, p], arc._expressions(x, u, p))

    def run(*args):
        return tuple(np.asarray(v).ravel() for v in f(*args))

    return run


def test_hover_zero_residual_across_quaternion_signs(evaluate):
    mass, tensor, offset = robot()
    x = np.r_[.3, -.2, 1., np.zeros(3), Rotation.from_euler("z", 1.3).as_quat(), np.zeros(3)]
    ref = x.copy()
    ref[6:10] *= -1
    u = np.r_[0., 0., mass*9.81, np.zeros(3)]
    for vector in evaluate(x, u, arc.parameters(mass, tensor, ref, offset)):
        np.testing.assert_allclose(vector, 0., atol=1e-12)


def test_world_force_body_gyro_quaternion_and_offset_velocity(evaluate):
    m, inertia, arm = robot()
    r = Rotation.from_rotvec([.3, -.6, .45])
    rr = Rotation.from_rotvec([-.23, .1, .07])
    x = np.r_[.2, -.1, .9, .3, .6, -.1, r.as_quat(), .12, -.71, .56]
    ref = np.r_[.1, -.3, 1., .5, .4, -.3, rr.as_quat(), .05, .03, .19]
    u = np.array([7., -3., 38., .2, -.01, .14])
    dx, stage, terminal = evaluate(x, u, arc.parameters(m, inertia, ref, arm))
    w = x[10:]
    np.testing.assert_allclose(dx[:3], x[3:6])
    np.testing.assert_allclose(dx[3:6], r.apply(u[:3])/m - [0., 0., 9.81])
    np.testing.assert_allclose(inertia @ dx[10:] + np.cross(w, inertia @ w), u[3:])
    step = 1.e-6
    qdot = ((r * Rotation.from_rotvec(w*step)).as_quat()
            - (r * Rotation.from_rotvec(-w*step)).as_quat()) / (2*step)
    np.testing.assert_allclose(dx[6:10], qdot, atol=1e-9)
    expected_v = x[3:6] + np.cross(r.apply(w), r.apply(arm))
    target_v = ref[3:6] + np.cross(rr.apply(ref[10:]), rr.apply(arm))
    np.testing.assert_allclose(terminal[:3], x[:3] + r.apply(arm) - ref[:3] - rr.apply(arm))
    np.testing.assert_allclose(terminal[3:6], expected_v - target_v)
    np.testing.assert_allclose(terminal[12:15], 2*(rr.inv()*r).as_quat()[:3])
    np.testing.assert_allclose(stage, np.r_[terminal, dx[3:6], dx[10:]])


def test_acados_formulation(tmp_path):
    pytest.importorskip("acados_template")
    ocp = arc.build_ocp(tmp_path)
    ocp.make_consistent()
    opts = ocp.solver_options
    assert opts.N_horizon == arc.N and opts.tf == arc.TF
    assert (opts.nlp_solver_type, opts.qp_solver) == ("SQP_RTI", "PARTIAL_CONDENSING_HPIPM")
    assert opts.integrator_type == "ERK" and opts.hessian_approx == "GAUSS_NEWTON"
    assert ocp.model.name == "x650_arc"
    assert (ocp.dims.nx, ocp.dims.nu, ocp.dims.np) == (13, 6, 26)
    assert (ocp.dims.ny, ocp.dims.ny_e) == (24, 18)
    assert ocp.cost.cost_type == ocp.cost.cost_type_e == "NONLINEAR_LS"
    hover = np.r_[0., 0., robot()[0]*9.81, np.zeros(3)]
    assert np.all(ocp.constraints.lbu < hover) and np.all(hover < ocp.constraints.ubu)
