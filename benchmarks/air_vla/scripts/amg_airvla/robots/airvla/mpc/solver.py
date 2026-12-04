"""One acados optimal-control problem for the floating base and all seven joints."""
from pathlib import Path
import fcntl
import hashlib
import json
import time
import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from .model import euler_rotation

# Parameter layout: tool pose, nominal posture/base/yaw, velocity, previous and
# hover actuation, and a constant predicted generalized external disturbance.
POSITION=slice(0,3); ROTATION=slice(3,12); ARM=slice(12,19)
BASE=slice(19,22); YAW=22; VELOCITY=slice(23,26)
PREVIOUS=slice(26,37); HOVER=slice(37,48); DISTURBANCE=slice(48,61)
NP=61


class WholeBodyMpc:
    def __init__(self, dynamics, config, cache_root):
        self.model = dynamics
        self.cfg = config
        model_digest=hashlib.sha256((Path(__file__).parent/'model.py').read_bytes())
        model_digest.update(dynamics.asset.read_bytes())
        model_digest.update((Path(__file__).parent.parent/'kinematics.py').read_bytes())
        model_digest.update(json.dumps(dynamics.bodies,sort_keys=True).encode())
        model_digest.update(np.asarray(np.r_[dynamics.armature,dynamics.damping],dtype=np.float64).tobytes())
        model_digest.update(str((NP,DISTURBANCE.start,DISTURBANCE.stop,ca.__version__)).encode())
        self.model_signature=model_digest.hexdigest()[:16]
        digest=hashlib.sha256(self.model_signature.encode())
        for name in ['solver.py','config.py','cache.py']:
            digest.update((Path(__file__).parent/name).read_bytes())
        digest.update(json.dumps(config.dictionary(),sort_keys=True).encode())
        digest.update(np.asarray(dynamics.effort_limits,dtype=np.float64).tobytes())
        self.signature=digest.hexdigest()[:16]
        self.directory = Path(cache_root)/self.signature
        self.directory.mkdir(parents=True,exist_ok=True)
        self.N=config.horizon_steps
        self.grid=np.r_[config.control_seconds,np.full(self.N-1,config.horizon_step_seconds)]
        self.upper=np.r_[np.full(4,dynamics.metadata['simulation_parameters']['maximum_thrust_per_rotor_n']),dynamics.effort_limits]
        self.lower=np.r_[np.zeros(4),-dynamics.effort_limits]
        self.change=np.r_[np.full(4,config.motor_force_rate_n_s),np.full(4,config.shoulder_torque_rate_nm_s),np.full(3,config.wrist_torque_rate_nm_s)]*config.control_seconds
        self._build()
        self.initialized=False
        self.calls=0

    def _build(self):
        cfg=self.cfg
        x,xd,u,external,residual=self.model.implicit_model()
        p=ca.MX.sym('reference',NP)
        residual=ca.substitute(residual,external,p[DISTURBANCE])
        q,v=x[:13],x[13:26]
        tool,rotation,tool_velocity,_=self.model.features(q,v)
        target_rotation=ca.reshape(p[ROTATION],3,3)
        yaw_error=q[5]-p[YAW]
        body_omega=v[3:6]
        world_linear=euler_rotation(q[3:6])@v[:3]
        motion=ca.vertcat(tool-p[POSITION],ca.reshape(rotation-target_rotation,9,1),
            tool_velocity-p[VELOCITY],q[6:13]-p[ARM],q[:3]-p[BASE],q[3:5],
            ca.sin(yaw_error),1-ca.cos(yaw_error),world_linear-p[VELOCITY],body_omega,v[6:13])
        scale=ca.DM(self.upper)
        delta_scale=ca.DM(np.r_[np.full(4,10.),np.ones(7)])
        cost=ca.vertcat(motion,(u-p[HOVER])/scale,(u-p[PREVIOUS])/delta_scale)
        weights=np.r_[np.full(3,cfg.position_weight),np.full(9,cfg.orientation_weight),
            np.full(3,cfg.tool_velocity_weight),np.full(7,cfg.arm_posture_weight),
            np.full(3,cfg.base_position_weight),np.full(2,cfg.level_weight),
            np.full(2,cfg.yaw_weight),np.full(3,cfg.base_velocity_weight),
            np.full(3,cfg.angular_velocity_weight),np.full(7,cfg.arm_velocity_weight)]
        acados_model=AcadosModel()
        acados_model.name='quad_panda_wb_'+self.model_signature
        acados_model.x=x;acados_model.xdot=xd;acados_model.u=u;acados_model.p=p
        acados_model.f_impl_expr=residual
        acados_model.cost_y_expr=cost;acados_model.cost_y_expr_e=motion
        ocp=AcadosOcp();ocp.model=acados_model
        ocp.solver_options.N_horizon=self.N
        ocp.parameter_values=np.zeros(NP)
        ocp.cost.cost_type='NONLINEAR_LS';ocp.cost.cost_type_e='NONLINEAR_LS'
        ocp.cost.W=np.diag(np.r_[weights,np.full(11,cfg.effort_weight),np.full(11,cfg.input_change_weight)])
        ocp.cost.W_e=np.diag(weights*cfg.terminal_multiplier)
        ocp.cost.yref=np.zeros(len(weights)+22);ocp.cost.yref_e=np.zeros(len(weights))
        ocp.constraints.x0=np.zeros(26)
        ocp.constraints.idxbu=np.arange(11);ocp.constraints.lbu=self.lower;ocp.constraints.ubu=self.upper
        indices=np.r_[3,4,np.arange(6,13),np.arange(13,26)].astype(int)
        bounds=np.r_[np.full(2,cfg.tilt_limit_rad),self.model.kin.upper-.001,
            np.full(3,1.5),np.full(3,1.5),np.full(7,cfg.joint_velocity_limit_rad_s)]
        lows=np.r_[np.full(2,-cfg.tilt_limit_rad),self.model.kin.lower+.001,
            np.full(3,-1.5),np.full(3,-1.5),np.full(7,-cfg.joint_velocity_limit_rad_s)]
        ocp.constraints.idxbx=indices;ocp.constraints.lbx=lows;ocp.constraints.ubx=bounds
        ocp.constraints.idxsbx=np.arange(len(indices));ocp.constraints.lsbx=np.zeros(len(indices));ocp.constraints.usbx=np.zeros(len(indices))
        ocp.cost.Zl=np.full(len(indices),cfg.constraint_slack_weight);ocp.cost.Zu=ocp.cost.Zl.copy()
        ocp.cost.zl=np.zeros(len(indices));ocp.cost.zu=np.zeros(len(indices))
        ocp.constraints.idxbx_e=indices;ocp.constraints.lbx_e=lows;ocp.constraints.ubx_e=bounds
        ocp.constraints.idxsbx_e=np.arange(len(indices))
        ocp.cost.Zl_e=ocp.cost.Zl.copy();ocp.cost.Zu_e=ocp.cost.Zu.copy()
        ocp.cost.zl_e=np.zeros(len(indices));ocp.cost.zu_e=np.zeros(len(indices))
        options=ocp.solver_options
        options.tf=float(self.grid.sum());options.time_steps=self.grid
        options.integrator_type='IRK';options.sim_method_num_stages=2
        options.sim_method_num_steps=1;options.sim_method_newton_iter=4
        options.collocation_type='GAUSS_RADAU_IIA'
        options.hessian_approx='GAUSS_NEWTON';options.nlp_solver_type='SQP_RTI'
        options.qp_solver='PARTIAL_CONDENSING_HPIPM';options.qp_solver_cond_N=4
        options.qp_solver_iter_max=100;options.qp_solver_warm_start=1
        options.levenberg_marquardt=1e-4;options.print_level=0
        ocp.code_export_directory=str(self.directory/'code')
        ocp.code_gen_options.json_file='ocp.json'
        with (self.directory/'build.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            from .cache import make_solver
            build=not (self.directory/'built.json').exists()
            self.solver=make_solver(ocp,self.directory,self.model_signature)
            if build:
                (self.directory/'built.json').write_text(json.dumps(dict(signature=self.signature,config=cfg.dictionary())))
        self.ocp=ocp

    def solve(self,state,parameters,previous):
        start=time.perf_counter()
        lower=np.maximum(self.lower,previous-self.change)
        upper=np.minimum(self.upper,previous+self.change)
        self.solver.set(0,'lbx',state);self.solver.set(0,'ubx',state)
        if not self.initialized:
            for i in range(self.N+1):self.solver.set(i,'x',state)
            for i in range(self.N):self.solver.set(i,'u',previous)
            self.initialized=True
        for i in range(self.N):
            self.solver.set(i,'p',parameters)
            self.solver.set(i,'lbu',lower);self.solver.set(i,'ubu',upper)
        self.solver.set(self.N,'p',parameters)
        passes=0
        recovered=False
        residual=np.full(4,np.inf)
        # RTI status alone certifies the QP, not the nonlinear shooting defects.
        # Contact can invalidate its linearization even when HPIPM reports 0.
        for attempt in range(2):
            limit=self.cfg.maximum_recovery_iterations if attempt else self.cfg.maximum_rti_iterations
            for _ in range(limit):
                status=self.solver.solve();passes+=1
                if status!=0:break
                residual=np.asarray(self.solver.get_residuals(recompute=True)).reshape(-1)
                if np.isfinite(residual).all() and max(residual[1],residual[2])<=self.cfg.nonlinear_feasibility_tolerance:
                    break
            feasible=status==0 and np.isfinite(residual).all() and max(residual[1],residual[2])<=self.cfg.nonlinear_feasibility_tolerance
            if feasible:break
            if attempt==0:
                # Reinitialize this same OCP; this never substitutes a controller.
                self.solver.reset(reset_qp_solver_mem=1)
                for i in range(self.N+1):self.solver.set(i,'x',state)
                for i in range(self.N):self.solver.set(i,'u',previous)
                recovered=True
        if not feasible:
            raise RuntimeError(f'Whole-body NMPC failed nonlinear feasibility: status={status}, residuals={residual.tolist()}')
        command=np.asarray(self.solver.get(0,'u'))
        predicted=np.asarray(self.solver.get(1,'x'))
        if status!=0 or not np.isfinite(command).all() or not np.isfinite(predicted).all():
            raise RuntimeError(f'Whole-body NMPC failed, acados status={status}')
        if np.any(command<lower-1e-4) or np.any(command>upper+1e-4):
            raise RuntimeError('Whole-body NMPC returned infeasible motor forces/joint torques')
        command=np.clip(command,lower,upper)
        self.calls+=1
        logged_residual=residual.tolist() if (self.calls-1)%self.cfg.residual_log_stride==0 or passes>1 else []
        diagnostics=dict(solve_time_s=time.perf_counter()-start,acados_status=int(status),
                         residuals=logged_residual,cost=float(self.solver.get_cost()),
                         rti_passes=passes,warm_start_recovery=recovered)
        return command,predicted,diagnostics
