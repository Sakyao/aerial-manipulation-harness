"""Base-only MPC for navigation tasks that do not use the arm.

State (12):  [p(3), v(3), base_euler(3), base_ang_vel(3)]
Control (6): [force(3), torque(3)]

The arm is deliberately absent: exploration and obstacle avoidance only need the
camera-carrying base, so the arm is held by a position servo at its stowed posture.
The grasping/tracking controllers keep using the whole-body EeCentricMpc.
"""

import os
import shutil

import casadi as ca
import numpy as np

from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

DEGREE_TO_RADIAN = np.pi / 180.0
GRAVITY_WORLD = np.array([0.0, 0.0, -9.81])


class BaseMpcConfig:
    N = 32
    T = 0.64
    posWeight = 50.0
    velWeight = 8.0
    rollPitchWeight = 50.0
    yawWeight = 30.0
    angVelWeight = 20.0
    forceWeight = 0.1
    torqueWeight = 0.1
    deltaWeight = 0.5
    pos_min = [-100.0, -100.0, -100.0]
    pos_max = [100.0, 100.0, 100.0]
    vel_min = [-10.5, -10.5, -10.5]
    vel_max = [10.5, 10.5, 10.5]
    acc_min = [-20.0, -20.0, -20.0]
    acc_max = [20.0, 20.0, 20.0]
    torque_min = [-20.0, -20.0, -20.0]
    torque_max = [20.0, 20.0, 20.0]
    euler_min = [-0.5, -0.5, -np.pi]
    euler_max = [0.5, 0.5, np.pi]
    ang_vel_min = [-10.0, -10.0, -10.0]
    ang_vel_max = [10.0, 10.0, 10.0]
    output_filter_gain = 0.6
    avoidEnabled = False
    avoidWeight = 20.0
    avoidClearance = 0.35
    avoidHingeBeta = 5.0
    # Clearance is enforced as a slack nonlinear constraint, like the EE MPC. The slack
    # keeps the QP feasible when the current state is already inside the band; when a
    # feasible solution exists the penalty keeps the slack at zero.
    avoidHardConstraint = False
    avoidSlackPenalty = 1.0e4


class BaseMpc:
    nx = 12
    nu = 6
    nparam = 18
    ny = 25
    ny_e = 13

    def __init__(self, mass, inertia, config=None, compileDir=None, modelName="uam_base_mpc"):
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64)
        self.cfg = config if config is not None else BaseMpcConfig()
        if compileDir is None:
            raise ValueError("compileDir must be provided")
        self.compileDir = compileDir
        self.modelName = modelName
        self.uCmdLast = None
        self.prepareCompileDir()
        self.build()

    def configSignature(self):
        cfg = self.cfg
        items = []
        for key in sorted(dir(type(cfg))):
            if key.startswith("_"):
                continue
            value = getattr(cfg, key)
            if callable(value):
                continue
            items.append("{}={}".format(key, value))
        items.append("mass={:.9f}".format(self.mass))
        items.append("inertia={}".format(np.asarray(self.inertia).reshape(-1).tolist()))
        items.append("nx={},nu={},ny={}".format(self.nx, self.nu, self.ny))
        return ";".join(items)

    def prepareCompileDir(self):
        os.makedirs(self.compileDir, exist_ok=True)
        signature = self.configSignature()
        sigFile = os.path.join(self.compileDir, "config_signature.txt")
        if os.path.exists(sigFile):
            with open(sigFile, "r") as handle:
                previous = handle.read().strip()
            if previous != signature:
                shutil.rmtree(self.compileDir)
                os.makedirs(self.compileDir, exist_ok=True)
        with open(sigFile, "w") as handle:
            handle.write(signature)

    def smoothHinge(self, value):
        beta = float(self.cfg.avoidHingeBeta)
        arg = ca.fmin(beta * value, 20.0)
        return ca.log(1.0 + ca.exp(arg)) / beta

    def buildDynamics(self, x, u):
        force = u[0:3]
        torque = u[3:6]
        dp = x[3:6]
        dv = force / self.mass + GRAVITY_WORLD
        dEuler = x[9:12]
        dAngVel = ca.vertcat(
            torque[0] / self.inertia[0],
            torque[1] / self.inertia[1],
            torque[2] / self.inertia[2],
        )
        return ca.vertcat(dp, dv, dEuler, dAngVel)

    def build(self):
        cfg = self.cfg
        x = ca.MX.sym("x", self.nx)
        u = ca.MX.sym("u", self.nu)
        uPrev = ca.MX.sym("u_prev", self.nu)
        basePosRef = ca.MX.sym("base_pos_ref", 3)
        velRef = ca.MX.sym("vel_ref", 3)
        yawRef = ca.MX.sym("yaw_ref", 1)
        esdfBase = ca.MX.sym("esdf_base", 4)
        clearance = ca.MX.sym("clearance", 1)
        param = ca.vertcat(basePosRef, velRef, yawRef, uPrev, esdfBase, clearance)

        xDot = self.buildDynamics(x, u)
        xDotSym = ca.MX.sym("x_dot", self.nx)
        fExplicit = xDot
        fImplicit = xDotSym - fExplicit

        posErr = x[0:3] - basePosRef
        velErr = x[3:6] - velRef
        yawErr = ca.atan2(ca.sin(x[8] - yawRef[0]), ca.cos(x[8] - yawRef[0]))
        orientationErr = ca.vertcat(x[6], x[7], yawErr)
        angVel = x[9:12]

        baseClearance = esdfBase[0] + ca.dot(esdfBase[1:4], x[0:3] - basePosRef)
        avoidErr = self.smoothHinge(clearance[0] - baseClearance)
        clearanceExpr = ca.vertcat(baseClearance - clearance[0])

        deltaU = u - uPrev
        costY = ca.vertcat(
            posErr,
            velErr,
            orientationErr,
            angVel,
            u,
            deltaU,
            avoidErr,
        )
        costYe = ca.vertcat(posErr, velErr, orientationErr, angVel, avoidErr)

        model = AcadosModel()
        model.f_expl_expr = fExplicit
        model.f_impl_expr = fImplicit
        model.x = x
        model.xdot = xDotSym
        model.u = u
        model.p = param
        model.cost_y_expr = costY
        model.cost_y_expr_e = costYe
        model.con_h_expr = clearanceExpr
        model.con_h_expr_e = clearanceExpr
        model.name = self.modelName

        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = cfg.N
        ocp.dims.np = self.nparam
        ocp.parameter_values = np.zeros(self.nparam)
        ocp.solver_options.tf = cfg.T
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"

        qDiag = np.concatenate([
            np.full(3, cfg.posWeight),
            np.full(3, cfg.velWeight),
            np.array([cfg.rollPitchWeight, cfg.rollPitchWeight, cfg.yawWeight]),
            np.full(3, cfg.angVelWeight),
            np.full(6, cfg.forceWeight),
            np.full(6, cfg.deltaWeight),
            [cfg.avoidWeight],
        ])
        qeDiag = np.concatenate([
            np.full(3, 10.0 * cfg.posWeight),
            np.full(3, 10.0 * cfg.velWeight),
            np.array([10.0 * cfg.rollPitchWeight, 10.0 * cfg.rollPitchWeight, 10.0 * cfg.yawWeight]),
            np.full(3, 10.0 * cfg.angVelWeight),
            [cfg.avoidWeight],
        ])
        ocp.cost.W = np.diag(qDiag)
        ocp.cost.W_e = np.diag(qeDiag)
        self.ny = qDiag.size
        self.ny_e = qeDiag.size
        ocp.cost.yref = np.zeros(self.ny)
        ocp.cost.yref_e = np.zeros(self.ny_e)

        xMin = np.concatenate([cfg.pos_min, cfg.vel_min, cfg.euler_min, cfg.ang_vel_min])
        xMax = np.concatenate([cfg.pos_max, cfg.vel_max, cfg.euler_max, cfg.ang_vel_max])
        forceMin = np.array(cfg.acc_min) * self.mass
        forceMax = np.array(cfg.acc_max) * self.mass
        uMin = np.concatenate([forceMin, cfg.torque_min])
        uMax = np.concatenate([forceMax, cfg.torque_max])

        ocp.constraints.lbx = xMin
        ocp.constraints.ubx = xMax
        ocp.constraints.idxbx = np.arange(self.nx)
        ocp.constraints.lbu = uMin
        ocp.constraints.ubu = uMax
        ocp.constraints.idxbu = np.arange(self.nu)
        ocp.constraints.x0 = np.zeros(self.nx)

        if cfg.avoidHardConstraint and cfg.avoidEnabled:
            hLower = np.array([0.0])
            hUpper = np.array([1.0e9])
        else:
            hLower = np.array([-1.0e9])
            hUpper = np.array([1.0e9])
        ocp.constraints.lh = hLower
        ocp.constraints.uh = hUpper
        ocp.constraints.lh_e = hLower
        ocp.constraints.uh_e = hUpper
        if cfg.avoidHardConstraint and cfg.avoidEnabled:
            slackPenalty = float(cfg.avoidSlackPenalty)
            ocp.constraints.idxsh = np.array([0])
            ocp.constraints.idxsh_e = np.array([0])
            ocp.cost.Zl = slackPenalty * np.ones(1)
            ocp.cost.Zu = slackPenalty * np.ones(1)
            ocp.cost.zl = np.zeros(1)
            ocp.cost.zu = np.zeros(1)
            ocp.cost.Zl_e = slackPenalty * np.ones(1)
            ocp.cost.Zu_e = slackPenalty * np.ones(1)
            ocp.cost.zl_e = np.zeros(1)
            ocp.cost.zu_e = np.zeros(1)

        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
        ocp.solver_options.integrator_type = "ERK"
        ocp.solver_options.nlp_solver_type = "SQP_RTI"
        ocp.solver_options.qp_solver_iter_max = 1000
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.qp_solver_tol_stat = 1e-6
        ocp.solver_options.qp_solver_tol_eq = 1e-6
        ocp.solver_options.qp_solver_tol_ineq = 1e-6
        ocp.solver_options.qp_solver_tol_comp = 1e-6
        ocp.solver_options.qp_solver_warm_start = 1
        ocp.solver_options.print_level = 0
        ocp.code_export_directory = self.compileDir

        jsonFile = os.path.join(self.compileDir, "acados_ocp_{}.json".format(self.modelName))
        self.ocpSolver = AcadosOcpSolver(ocp, json_file=jsonFile, generate=True, build=True)

    def setReferenceSequence(self, basePosRefs, velRefs, yawRefs, uPrev, esdfBase=None, clearance=None):
        cfg = self.cfg
        if esdfBase is None:
            esdfBase = np.zeros((cfg.N + 1, 4))
        if clearance is None:
            clearance = np.zeros(cfg.N + 1)
        for i in range(cfg.N):
            yref = np.concatenate([
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                np.zeros(6),
                np.zeros(6),
                np.zeros(1),
            ])
            params = np.concatenate([
                basePosRefs[i], velRefs[i], [yawRefs[i]], uPrev, esdfBase[i],
                [clearance[i]],
            ])
            self.ocpSolver.set(i, "yref", yref)
            self.ocpSolver.set(i, "p", params)
        yrefE = np.concatenate([
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
            np.zeros(3),
            np.zeros(1),
        ])
        paramsE = np.concatenate([
            basePosRefs[-1], velRefs[-1], [yawRefs[-1]], uPrev, esdfBase[-1],
            [clearance[-1]],
        ])
        self.ocpSolver.set(cfg.N, "yref", yrefE)
        self.ocpSolver.set(cfg.N, "p", paramsE)

    def solve(self, x0):
        self.ocpSolver.set(0, "lbx", np.asarray(x0, dtype=np.float64))
        self.ocpSolver.set(0, "ubx", np.asarray(x0, dtype=np.float64))
        status = self.ocpSolver.solve()
        uOpt = np.array([self.ocpSolver.get(i, "u") for i in range(self.cfg.N)])
        xOpt = np.array([self.ocpSolver.get(i, "x") for i in range(self.cfg.N + 1)])
        return status, uOpt, xOpt, self.ocpSolver.get_cost()

    def optimize(self, x0, basePosRefs, velRefs, yawRefs, uPrev, esdfBase=None, clearance=None):
        self.setReferenceSequence(basePosRefs, velRefs, yawRefs, uPrev,
                                  esdfBase=esdfBase, clearance=clearance)
        status, uOpt, xOpt, cost = self.solve(x0)
        uCmd = uOpt[0].copy()
        if self.uCmdLast is None:
            self.uCmdLast = uCmd
        else:
            uCmd = self.cfg.output_filter_gain * uCmd + (1.0 - self.cfg.output_filter_gain) * self.uCmdLast
            self.uCmdLast = uCmd
        return {
            "status": status,
            "force": uCmd[0:3],
            "torque": uCmd[3:6],
            "cost": cost,
            "uOpt": uOpt,
            "xOpt": xOpt,
        }

    def reset(self):
        self.ocpSolver.reset(1)
        self.uCmdLast = None