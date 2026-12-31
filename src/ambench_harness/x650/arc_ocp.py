"""Generate an ARC-style nonlinear OCP for the simulated X650 tilt platform.

The measured arm geometry and inertia are frozen over one prediction horizon.
The arm servos, load observer and rotor/tilt allocation remain outside the OCP.
State: world COM position/velocity, body-to-world quaternion (xyzw), body rates.
Control: absolute body force (N) and torque at the COM (N m).
"""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np

from .model import X650Model

NAME = "x650_arc"
N, TF = 32, .64
DT = TF / N
NX, NU, NP = 13, 6, 26
GRAVITY = 9.81


def parameters(mass, inertia, reference, tcp_offset):
    """Pack [mass, row-major locked inertia, reference state, COM-to-TCP in body].

    The reference may be one state or a batch including the terminal node.
    """
    tensor, ref, arm = (np.asarray(v, float) for v in (inertia, reference, tcp_offset))
    if (not np.isscalar(mass) or not np.isfinite(mass) or mass <= 0 or tensor.shape != (3, 3)
            or not np.isfinite(tensor).all() or not np.allclose(tensor, tensor.T, atol=1e-10, rtol=0)
            or np.linalg.eigvalsh(tensor)[0] <= 0):
        raise ValueError("Expected positive mass and symmetric positive definite locked inertia")
    if (ref.ndim not in (1, 2) or ref.shape[-1] != NX or not ref.size or not np.isfinite(ref).all()
            or not np.allclose(np.linalg.norm(ref[..., 6:10], axis=-1), 1., atol=1e-5, rtol=0)
            or arm.shape != (3,) or not np.isfinite(arm).all()):
        raise ValueError("Expected finite 13-state references with unit xyzw and a 3-vector TCP offset")
    p = np.empty((*ref.shape[:-1], NP))
    p[..., 0], p[..., 1:10], p[..., 10:23], p[..., 23:] = mass, tensor.ravel(), ref, arm
    return p


def _expressions(x, u, p):
    """Rigid-body equations and nonlinear least-squares residuals in SI units."""
    import casadi as ca

    def rotate(q, v):
        return v + 2 * ca.cross(q[:3], q[3]*v + ca.cross(q[:3], v))

    mass, inertia = p[0], ca.reshape(p[1:10], 3, 3).T
    ref, arm = p[10:23], p[23:]
    q, w = x[6:10], x[10:]
    qr, wr = ref[6:10], ref[10:]
    accel = rotate(q, u[:3]) / mass - ca.vertcat(0., 0., GRAVITY)
    alpha = ca.solve(inertia, u[3:] - ca.cross(w, inertia @ w))
    dq = .5 * ca.vertcat(q[3]*w + ca.cross(q[:3], w), -ca.dot(q[:3], w))
    derivative = ca.vertcat(x[3:6], accel, dq, alpha)

    # Track the tool and COM together, including velocity induced by body rotation.
    dp, dv = x[:3] - ref[:3], x[3:6] - ref[3:6]
    tool_p = dp + rotate(q, arm) - rotate(qr, arm)
    tool_v = dv + rotate(q, ca.cross(w, arm)) - rotate(qr, ca.cross(wr, arm))
    # Twice the vector part of conj(q_ref) * q approximates radians near hover.
    error = qr[3]*q[:3] - q[3]*qr[:3] - ca.cross(qr[:3], q[:3])
    angle = ca.if_else(ca.dot(qr, q) < 0., -2., 2.) * error
    terminal = ca.vertcat(tool_p, tool_v, dp, dv, angle, w - wr)
    # Direct wrench commands replace ARC's rotor increments. Penalize net
    # acceleration so that stationary hover itself has zero effort residual.
    return derivative, ca.vertcat(terminal, accel, alpha), terminal


def build_ocp(output_dir):
    """Construct a parameterized OCP without compiling or running a controller."""
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp

    root = Path(output_dir).resolve()
    model = AcadosModel()
    model.name = NAME
    model.x, model.u, model.p = ca.SX.sym("x", NX), ca.SX.sym("u", NU), ca.SX.sym("p", NP)
    model.xdot = ca.SX.sym("xdot", NX)
    model.f_expl_expr, model.cost_y_expr, model.cost_y_expr_e = _expressions(model.x, model.u, model.p)
    model.f_impl_expr = model.xdot - model.f_expl_expr
    ocp = AcadosOcp()
    ocp.model = model
    if hasattr(ocp, "name"):
        ocp.name = NAME
    # Older acados templates take json_file in the solver constructor.
    code = getattr(ocp, "code_gen_options", ocp)
    code.code_export_directory = str(root / "c_generated_code")
    if code is not ocp:
        code.json_file = str(root / "c_generated_code" / f"{NAME}.json")

    vehicle = X650Model("tilt")
    mass, com, inertia = vehicle.inertial()
    x0 = np.zeros(NX)
    x0[9] = 1.
    ocp.parameter_values = parameters(mass, inertia, x0, vehicle.fk()["gripper_tcp_link"][:3, 3] - com)
    ocp.constraints.x0 = x0
    # Near-hover request envelope in body axes. Feasibility for each physical
    # rotor and tilt rate is checked by the existing bounded allocator.
    ocp.constraints.idxbu = np.arange(NU)
    ocp.constraints.lbu = np.array([-15., -15., 0., -3., -4., -1.8])
    ocp.constraints.ubu = np.array([15., 15., 66., 3., 4., 1.8])

    # ARC's tool/position tracking weights, with the tilt platform's stronger
    # level-attitude preference and separate angular acceleration penalty.
    weights = np.repeat([150., 40., 25., 8., 6400., 115.], 3)
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.W = np.diag(np.r_[weights, np.repeat([2.7, 1.], 3)])
    ocp.cost.W_e = np.diag(10. * weights)
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(len(weights)+NU), np.zeros(len(weights))
    opts = ocp.solver_options
    opts.N_horizon, opts.tf = N, TF
    opts.nlp_solver_type, opts.qp_solver = "SQP_RTI", "PARTIAL_CONDENSING_HPIPM"
    opts.hessian_approx, opts.integrator_type = "GAUSS_NEWTON", "ERK"
    opts.qp_solver_warm_start = 1
    opts.print_level = 0
    return ocp


def generate(output_dir):
    """Generate and compile the solver once, returning its absolute JSON path."""
    from acados_template import AcadosOcpSolver

    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{NAME}.json"
    ocp = build_ocp(root)
    kwargs = {} if hasattr(ocp, "code_gen_options") else {"json_file": str(path)}
    AcadosOcpSolver(ocp, generate=True, build=True, **kwargs)
    if hasattr(ocp, "code_gen_options"):
        # Recent templates require the original JSON to remain alongside the C files.
        copyfile(ocp.code_gen_options.json_file, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(generate(parser.parse_args().output))
