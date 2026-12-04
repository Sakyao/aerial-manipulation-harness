"""End-effector-centric whole-body MPC for the hexa_scorpion UAM.

Ported from the UMI-on-Air reference (``ee_mpc_acado_4dof.py``) with two adaptations for
Isaac Sim:

1. Gravity is included in the translational dynamics, so the commanded force is a true
   Newton value (``acc2thrust_gain = 1``).
2. The base mass and inertia are taken from the loaded asset at runtime.

State (16):  [p(3), v(3), base_euler(3), base_ang_vel(3), arm_angle(4)]
Control (10): [force(3), torque(3), arm_angle_ref(4)]
Params (25 + 9): [ee_pos_ref(3), ee_quat_ref(4), arm_angle_ref(4), u_prev(10), base_pos_ref(3),
                  esdf_base(4), esdf_ee(4), clearance(1), terminal_gate(1)]

``esdf_base`` / ``esdf_ee`` are the first-order ESDF linearisation at the base and
end-effector reference positions: ``[distance, grad_x, grad_y, grad_z]`` (world frame).
When avoidance is disabled these are zeroed and the extra cost/constraint terms are
inactive (the soft cost is zero and the clearance constraints are relaxed to +inf).
When enabled, the clearance constraints are slack-softened (large penalty) rather than
truly hard, so an infeasible state or reference cannot stall the QP (ACADOS_MINSTEP).

The base translational frame is the world frame; the commanded force is applied globally.
The base angular velocity and torque are in the body frame.
"""

import os
import shutil

import casadi as ca
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

DEGREE_TO_RADIAN = np.pi / 180.0
GRAVITY_WORLD = np.array([0.0, 0.0, -9.81])


class MpcConfig:
    N = 32
    T = 0.64
    Q = [48.0, 48.0, 48.0, 32.0, 32.0, 32.0, 1.0, 1.0, 1.0, 50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0]
    R = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0]
    R_delta = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01, 0.01]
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
    joint_min_deg = [0.0, 0.0, 0.0, -360.0]
    joint_max_deg = [130.0, 130.0, 150.0, 360.0]
    default_arm_angle_deg = [30.0, 32.0, 0.0, 0.0]
    output_filter_gain = 0.6
    # Penalise changes of the arm target between MPC steps. The default R_delta arm
    # entries (0.01) are too weak to stop the redundant IK solution from switching.
    armDeltaWeight = 5.0
    # Soft terminal-only preference for the stowed posture. It yields to EE tracking
    # when the base cannot descend next to the obstacle.
    terminalArmWeight = 1.0
    arm_vel_limit_deg = [5.0, 5.0, 10.0, 10.0]
    path_h_min = -0.35
    path_h_max = 1.0
    arm_delay_gain = 12.0
    # Obstacle avoidance (ESDF). When avoidEnabled is False the extra terms are inert.
    avoidEnabled = False
    avoidWeight = 20.0
    avoidClearance = 0.35
    # The clearance constraint is enabled per-scenario. It is imposed as a slack (soft)
    # constraint with a large penalty, so the QP stays feasible even when the reference or
    # the current state already violates it (true hard bounds caused ACADOS_MINSTEP); when
    # feasible it behaves like a hard constraint. Tune avoidSlackMargin / avoidSlackPenalty.
    avoidHardConstraint = False
    avoidSlackMargin = 0.15
    avoidSlackPenalty = 1e4
    avoidHingeBeta = 5.0


class LevelMpcConfig(MpcConfig):
    # Strongly penalise base roll/pitch and tighten the limits to keep the fuselage near level.
    Q = [48.0, 48.0, 48.0, 32.0, 32.0, 32.0, 1.0, 1.0, 1.0, 400.0, 400.0, 400.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0]
    euler_min = [-0.2, -0.2, -np.pi]
    euler_max = [0.2, 0.2, np.pi]


class EeCentricMpc:
    nx = 16
    nu = 10
    nparam = 34
    ny = 48
    ny_e = 28
    # Avoidance adds one ESDF residual for the base and one for the end-effector to the
    # stage cost, and two horizon constraints (base / EE clearance) when enabled.
    avoidResiduals = 2

    def __init__(self, mass, inertia, config=None, compileDir=None, modelName="uam_ee_mpc"):
        self.mass = float(mass)
        self.inertia = np.asarray(inertia, dtype=np.float64)
        self.cfg = config if config is not None else MpcConfig()
        if compileDir is None:
            raise ValueError("compileDir must be provided (generated code lives outside the source tree)")
        self.compileDir = compileDir
        self.modelName = modelName
        self.uCmdLast = None
        self.defaultEeOffset = self.computeDefaultEeOffset()
        self.prepareCompileDir()
        self.build()

    def computeDefaultEeOffset(self):
        from amg.core.model.kinematics import UamKinematics

        armRad = np.array(self.cfg.default_arm_angle_deg) * DEGREE_TO_RADIAN
        eePos, _, _ = UamKinematics().forwardKinematics(
            np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), armRad
        )
        return eePos

    def configSignature(self):
        cfg = self.cfg
        items = []
        for key in sorted(dir(type(cfg))):
            if key.startswith("_"):
                continue
            value = getattr(cfg, key)
            if callable(value):
                continue
            items.append(f"{key}={value}")
        items.append(f"mass={self.mass:.9f}")
        items.append(f"inertia={np.asarray(self.inertia).reshape(-1).tolist()}")
        items.append(f"nx={self.nx},nu={self.nu},ny={self.ny}")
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

    def rotationMatrixFromEuler(self, euler):
        roll, pitch, yaw = euler[0], euler[1], euler[2]
        c1, c2, c3 = ca.cos(yaw), ca.cos(pitch), ca.cos(roll)
        s1, s2, s3 = ca.sin(yaw), ca.sin(pitch), ca.sin(roll)
        return ca.vertcat(
            ca.horzcat(c1 * c2, c1 * s2 * s3 - s1 * c3, c1 * s2 * c3 + s1 * s3),
            ca.horzcat(s1 * c2, s1 * s2 * s3 + c1 * c3, s1 * s2 * c3 - c1 * s3),
            ca.horzcat(-s2, c2 * s3, c2 * c3),
        )

    def quaternionFromRotationMatrix(self, rot):
        qw = 0.5 * ca.sqrt(ca.fmax(1e-6, 1 + rot[0, 0] + rot[1, 1] + rot[2, 2]))
        qx = 0.5 * ca.sqrt(ca.fmax(1e-6, 1 + rot[0, 0] - rot[1, 1] - rot[2, 2]))
        qy = 0.5 * ca.sqrt(ca.fmax(1e-6, 1 - rot[0, 0] + rot[1, 1] - rot[2, 2]))
        qz = 0.5 * ca.sqrt(ca.fmax(1e-6, 1 - rot[0, 0] - rot[1, 1] + rot[2, 2]))
        qx = ca.if_else((rot[2, 1] - rot[1, 2]) < 0, -qx, qx)
        qy = ca.if_else((rot[0, 2] - rot[2, 0]) < 0, -qy, qy)
        qz = ca.if_else((rot[1, 0] - rot[0, 1]) < 0, -qz, qz)
        return ca.vertcat(qw, qx, qy, qz)

    def quaternionToRpy(self, quat):
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        roll = ca.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = ca.asin(ca.fmax(-1.0, ca.fmin(1.0, 2 * (w * y - z * x))))
        yaw = ca.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return ca.vertcat(roll, pitch, yaw)

    def armForwardKinematics(self, basePos, armAngle, baseEuler):
        jointAngles = armAngle
        baseRot = self.rotationMatrixFromEuler(baseEuler)

        posArmBase = ca.vertcat(0.088, 0.0, 0.0)
        posLink1 = posArmBase + ca.vertcat(0.0, 0.0, 0.06475)

        c1, s1 = ca.cos(jointAngles[0]), ca.sin(jointAngles[0])
        rotJoint1 = ca.vertcat(
            ca.horzcat(c1, 0, s1),
            ca.horzcat(0, 1, 0),
            ca.horzcat(-s1, 0, c1),
        )
        posLink2 = posLink1 + ca.mtimes(rotJoint1, ca.vertcat(-0.3795, 0.0, 0.059))

        rotLink2Init = ca.vertcat(
            ca.horzcat(1, 0, 0),
            ca.horzcat(0, 0, -1),
            ca.horzcat(0, 1, 0),
        )
        c2, s2 = ca.cos(jointAngles[1]), ca.sin(jointAngles[1])
        rotJoint2 = ca.vertcat(
            ca.horzcat(c2, -s2, 0),
            ca.horzcat(s2, c2, 0),
            ca.horzcat(0, 0, 1),
        )
        rotLink2 = ca.mtimes(ca.mtimes(rotJoint1, rotLink2Init), rotJoint2)
        posLink3 = posLink2 + ca.mtimes(rotLink2, ca.vertcat(0.4475, 0.0, 0.0))

        c3, s3 = ca.cos(jointAngles[2]), ca.sin(jointAngles[2])
        rotJoint3 = ca.vertcat(
            ca.horzcat(c3, -s3, 0),
            ca.horzcat(s3, c3, 0),
            ca.horzcat(0, 0, 1),
        )
        rotLink3 = ca.mtimes(rotLink2, rotJoint3)
        posLink4 = posLink3 + ca.mtimes(rotLink3, ca.vertcat(0.071, 0.0, 0.0))

        c4, s4 = ca.cos(jointAngles[3]), ca.sin(jointAngles[3])
        rotJoint4 = ca.vertcat(
            ca.horzcat(1, 0, 0),
            ca.horzcat(0, c4, s4),
            ca.horzcat(0, -s4, c4),
        )
        rotLink4 = ca.mtimes(rotLink3, rotJoint4)

        posEe = posLink4 + ca.mtimes(rotLink4, ca.vertcat(0.15, 0.0, 0.0))
        eePosWorld = ca.mtimes(baseRot, posEe) + basePos
        eeRotWorld = ca.mtimes(baseRot, rotLink4)
        eeQuat = self.quaternionFromRotationMatrix(eeRotWorld)
        return ca.vertcat(eePosWorld, eeQuat)

    def smoothHinge(self, value):
        # Softplus hinge: ~max(0, value) for large positive value, smooth everywhere. The
        # sharpness keeps the transition local while staying numerically tame. The argument is
        # capped so exp() cannot overflow when the clearance is large.
        beta = float(self.cfg.avoidHingeBeta)
        arg = ca.fmin(beta * value, 20.0)
        return ca.log(1.0 + ca.exp(arg)) / beta

    def buildDynamics(self, x, u):
        v = x[3:6]
        baseAngVel = x[9:12]
        armAngle = x[12:16]
        force = u[0:3]
        torques = u[3:6]
        armAngleRef = u[6:10]
        dp = v
        dv = force / self.mass + GRAVITY_WORLD
        dBaseEuler = baseAngVel
        dBaseAngVel = ca.vertcat(
            torques[0] / self.inertia[0],
            torques[1] / self.inertia[1],
            torques[2] / self.inertia[2],
        )
        dArmAngle = (armAngleRef - armAngle) * self.cfg.arm_delay_gain
        return ca.vertcat(dp, dv, dBaseEuler, dBaseAngVel, dArmAngle)

    def build(self):
        from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

        cfg = self.cfg
        x = ca.MX.sym("x", self.nx)
        u = ca.MX.sym("u", self.nu)
        uPrev = ca.MX.sym("u_prev", self.nu)
        eePosRef = ca.MX.sym("ee_pos_ref", 3)
        eeQuatRef = ca.MX.sym("ee_quat_ref", 4)
        armAngleRefParam = ca.MX.sym("arm_angle_ref", 4)
        basePosRef = ca.MX.sym("base_pos_ref", 3)
        esdfBase = ca.MX.sym("esdf_base", 4)
        esdfEe = ca.MX.sym("esdf_ee", 4)
        clearance = ca.MX.sym("clearance", 1)
        terminalGate = ca.MX.sym("terminal_gate", 1)
        self.nparam = 25 + 9
        param = ca.vertcat(eePosRef, eeQuatRef, armAngleRefParam, uPrev, basePosRef,
                           esdfBase, esdfEe, clearance, terminalGate)

        xDot = self.buildDynamics(x, u)
        xDotSym = ca.MX.sym("x_dot", self.nx)
        fExplicit = xDot
        fImplicit = xDotSym - fExplicit

        eeState = self.armForwardKinematics(x[0:3], x[12:16], x[6:9])
        eePos = eeState[0:3]
        eeQuat = eeState[3:7]
        eeEulerRef = self.quaternionToRpy(eeQuatRef)
        eeEuler = self.quaternionToRpy(eeQuat)
        eePosErr = eePos - eePosRef
        eeRollErr = eeEuler[0] - eeEulerRef[0]
        eePitchErr = eeEuler[1] - eeEulerRef[1]
        eeYawErr = eeEuler[2] - eeEulerRef[2]

        basePosErr = x[0:3] - basePosRef

        # Linearised ESDF clearance residual: positive when inside the safety margin.
        # d(p) ~= d0 + g . (p - p0). A smooth hinge (softplus) is used instead of max(0, -) so
        # the SQP QP does not get a non-smooth cost kink at the clearance boundary (which caused
        # ACADOS_MINSTEP).
        baseClearance = esdfBase[0] + ca.dot(esdfBase[1:4], x[0:3] - basePosRef)
        eeClearance = esdfEe[0] + ca.dot(esdfEe[1:4], eePos - eePosRef)
        baseAvoidErr = self.smoothHinge(clearance[0] - baseClearance)
        eeAvoidErr = self.smoothHinge(clearance[0] - eeClearance)

        deltaU = u - uPrev
        gatedDeltaU = ca.vertcat(deltaU[0:6], terminalGate * deltaU[6:10])
        defaultArmConst = ca.DM(np.array(cfg.default_arm_angle_deg) * DEGREE_TO_RADIAN)
        terminalArmErr = terminalGate * (x[12:16] - defaultArmConst)
        costY = ca.vertcat(
            eePosErr,
            eeRollErr,
            eePitchErr,
            eeYawErr,
            x[3:6],
            x[6:9],
            x[9:12],
            x[12:16],
            basePosErr,
            u,
            gatedDeltaU,
            terminalArmErr,
            baseAvoidErr,
            eeAvoidErr,
        )
        costYe = ca.vertcat(eePosErr, eeRollErr, eePitchErr, eeYawErr, x[3:6], x[6:9], x[9:12], x[12:16], basePosErr, terminalArmErr, baseAvoidErr, eeAvoidErr)

        model = AcadosModel()
        model.f_expl_expr = fExplicit
        model.f_impl_expr = fImplicit
        model.x = x
        model.xdot = xDotSym
        model.u = u
        model.p = param
        model.cost_y_expr = costY
        model.cost_y_expr_e = costYe
        model.name = self.modelName

        ocp = AcadosOcp()
        ocp.model = model
        ocp.dims.N = cfg.N
        ocp.dims.np = self.nparam
        ocp.parameter_values = np.zeros(self.nparam)
        ocp.solver_options.tf = cfg.T

        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        Q = np.diag(cfg.Q)
        R = np.diag(cfg.R)
        RDelta = np.diag(cfg.R_delta)
        RDelta[6:10, 6:10] = np.eye(4) * float(cfg.armDeltaWeight)
        QTermArm = np.eye(4) * float(cfg.terminalArmWeight)
        QAvoid = np.diag([cfg.avoidWeight, cfg.avoidWeight])
        ocp.cost.W = block_diag(Q, R, RDelta, QTermArm, QAvoid)
        ocp.cost.W_e = block_diag(10.0 * Q, QTermArm, QAvoid)
        self.ny = ocp.cost.W.shape[0]
        self.ny_e = ocp.cost.W_e.shape[0]
        ocp.cost.yref = np.zeros(self.ny)
        ocp.cost.yref_e = np.zeros(self.ny_e)

        jointMin = np.array(cfg.joint_min_deg) * DEGREE_TO_RADIAN
        jointMax = np.array(cfg.joint_max_deg) * DEGREE_TO_RADIAN
        xMin = np.concatenate([cfg.pos_min, cfg.vel_min, cfg.euler_min, cfg.ang_vel_min, jointMin])
        xMax = np.concatenate([cfg.pos_max, cfg.vel_max, cfg.euler_max, cfg.ang_vel_max, jointMax])
        forceMin = np.array(cfg.acc_min) * self.mass
        forceMax = np.array(cfg.acc_max) * self.mass
        uMin = np.concatenate([forceMin, cfg.torque_min, jointMin])
        uMax = np.concatenate([forceMax, cfg.torque_max, jointMax])

        ocp.constraints.lbx = xMin
        ocp.constraints.ubx = xMax
        ocp.constraints.idxbx = np.arange(self.nx)
        ocp.constraints.lbu = uMin
        ocp.constraints.ubu = uMax
        ocp.constraints.idxbu = np.arange(self.nu)

        eeStateH = self.armForwardKinematics(x[0:3], x[12:16], x[6:9])
        hExpr = ca.vertcat(
            (eeStateH[0:3] - x[0:3])[2],
            baseClearance - clearance[0],
            eeClearance - clearance[0],
        )
        ocp.model.con_h_expr = hExpr
        if cfg.avoidHardConstraint and cfg.avoidEnabled:
            hLower = np.array([cfg.path_h_min, 0.0, 0.0 - cfg.avoidSlackMargin])
            hUpper = np.array([cfg.path_h_max, 1e9, 1e9])
        else:
            hLower = np.array([cfg.path_h_min, -1e9, -1e9])
            hUpper = np.array([cfg.path_h_max, 1e9, 1e9])
        ocp.constraints.lh = hLower
        ocp.constraints.uh = hUpper
        if cfg.avoidHardConstraint and cfg.avoidEnabled:
            # Slack the two clearance constraints (idxsh) with a large quadratic penalty: the QP
            # stays feasible when the reference or the current state already violates them (hard
            # bounds made the QP infeasible and triggered ACADOS_MINSTEP); when a feasible
            # solution exists the slacks stay at zero and the constraint acts as hard.
            slackPenalty = float(cfg.avoidSlackPenalty)
            ocp.constraints.idxsh = np.array([1, 2])
            ocp.cost.Zl = slackPenalty * np.ones(2)
            ocp.cost.Zu = slackPenalty * np.ones(2)
            ocp.cost.zl = np.zeros(2)
            ocp.cost.zu = np.zeros(2)

        ocp.constraints.x0 = np.zeros(self.nx)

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

        self.armMin = jointMin
        self.armMax = jointMax
        jsonFile = os.path.join(self.compileDir, f"acados_ocp_{self.modelName}.json")
        self.ocpSolver = AcadosOcpSolver(ocp, json_file=jsonFile, generate=True, build=True)

    def setReferenceSequence(self, eePosRefs, eeQuatRefs, uPrev, esdfBase=None, esdfEe=None,
                             clearance=None, basePosRefs=None, terminalGate=0.0, armPosRefs=None):
        cfg = self.cfg
        defaultArm = np.array(cfg.default_arm_angle_deg) * DEGREE_TO_RADIAN
        if esdfBase is None:
            esdfBase = np.zeros((cfg.N + 1, 4))
        if esdfEe is None:
            esdfEe = np.zeros((cfg.N + 1, 4))
        if clearance is None:
            clearance = np.zeros(cfg.N + 1)
        if basePosRefs is None:
            basePosRefs = np.asarray(eePosRefs, dtype=np.float64) - self.defaultEeOffset
        else:
            basePosRefs = np.asarray(basePosRefs, dtype=np.float64).reshape(-1, 3)

        if armPosRefs is None:
            armPosRefs = np.broadcast_to(defaultArm, (cfg.N, 4))
        else:
            armPosRefs = np.asarray(armPosRefs, dtype=np.float64).reshape(cfg.N, 4)

        for i in range(cfg.N):
            rot = Rotation.from_quat(
                [eeQuatRefs[i][1], eeQuatRefs[i][2], eeQuatRefs[i][3], eeQuatRefs[i][0]]
            )
            eeEulerRef = rot.as_euler("xyz")
            baseEulerRef = np.array([0.0, 0.0, eeEulerRef[2]])
            basePosRef = basePosRefs[i]
            armPosRef = armPosRefs[i]
            uRef = np.zeros(self.nu)
            # The dynamics use absolute world-frame force. Zero acceleration at
            # a stationary reference requires gravity compensation in the cost.
            uRef[0:3] = -self.mass * GRAVITY_WORLD
            uRef[6:10] = armPosRef
            costRef = np.concatenate(
                [
                    np.zeros(3),
                    np.zeros(3),
                    np.zeros(3),
                    baseEulerRef,
                    np.zeros(3),
                    armPosRef,
                    np.zeros(3),
                    uRef,
                    np.zeros(self.nu),
                    np.zeros(4),
                    np.zeros(self.avoidResiduals),
                ]
            )
            params = np.concatenate(
                [eePosRefs[i], eeQuatRefs[i], armPosRef, uPrev, basePosRef, esdfBase[i],
                 esdfEe[i], [clearance[i]], [terminalGate]]
            )
            self.ocpSolver.set(i, "yref", costRef)
            self.ocpSolver.set(i, "p", params)

        rot = Rotation.from_quat(
            [eeQuatRefs[-1][1], eeQuatRefs[-1][2], eeQuatRefs[-1][3], eeQuatRefs[-1][0]]
        )
        eeEulerRef = rot.as_euler("xyz")
        baseEulerRef = np.array([0.0, 0.0, eeEulerRef[2]])
        basePosRef = basePosRefs[-1]
        finalCostRef = np.concatenate(
            [
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                baseEulerRef,
                np.zeros(3),
                armPosRefs[-1],
                np.zeros(3),
                np.zeros(4),
                np.zeros(self.avoidResiduals),
            ]
        )
        params = np.concatenate(
            [eePosRefs[-1], eeQuatRefs[-1], armPosRefs[-1], uPrev, basePosRef, esdfBase[-1],
             esdfEe[-1], [clearance[-1]], [terminalGate]]
        )
        self.ocpSolver.set(cfg.N, "yref", finalCostRef)
        self.ocpSolver.set(cfg.N, "p", params)

    def solve(self, x0):
        self.ocpSolver.set(0, "lbx", np.asarray(x0, dtype=np.float64))
        self.ocpSolver.set(0, "ubx", np.asarray(x0, dtype=np.float64))
        status = self.ocpSolver.solve()
        cost = self.ocpSolver.get_cost()
        uOpt = np.array([self.ocpSolver.get(i, "u") for i in range(self.cfg.N)])
        xOpt = np.array([self.ocpSolver.get(i, "x") for i in range(self.cfg.N + 1)])
        return status, uOpt, xOpt, cost

    def optimize(self, x0, eePosRefs, eeQuatRefs, uPrev, esdfBase=None, esdfEe=None,
                 clearance=None, basePosRefs=None, terminalGate=0.0, armPosRefs=None):
        self.setReferenceSequence(eePosRefs, eeQuatRefs, uPrev, esdfBase=esdfBase,
                                  esdfEe=esdfEe, clearance=clearance,
                                  basePosRefs=basePosRefs, terminalGate=terminalGate,
                                  armPosRefs=armPosRefs)
        status, uOpt, xOpt, cost = self.solve(x0)
        uCmd = uOpt[0].copy()
        if self.uCmdLast is None:
            self.uCmdLast = uCmd
        else:
            uCmd = self.cfg.output_filter_gain * uCmd + (1.0 - self.cfg.output_filter_gain) * self.uCmdLast
            self.uCmdLast = uCmd

        forceCmd = uCmd[0:3]
        torqueCmd = uCmd[3:6]
        armCmd = np.clip(uCmd[6:10], self.armMin, self.armMax)
        armVelLimit = np.array(self.cfg.arm_vel_limit_deg) * DEGREE_TO_RADIAN
        armDelta = np.clip(armCmd - x0[12:16], -armVelLimit, armVelLimit)
        armCmd = x0[12:16] + armDelta
        return {
            "status": status,
            "force": forceCmd,
            "torque": torqueCmd,
            "armCmd": armCmd,
            "cost": cost,
            "uOpt": uOpt,
            "xOpt": xOpt,
        }

    def reset(self):
        self.ocpSolver.reset(1)
        self.uCmdLast = None
