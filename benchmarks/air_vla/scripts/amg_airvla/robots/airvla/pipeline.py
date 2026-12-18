"""Torque-level whole-body NMPC for the native quadrotor and seven-joint Panda.

The only arm actuator commands are the seven torques jointly optimized with
four physical rotor thrusts. No flight-PID/IK fallback is used.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import numpy as np
from scipy.spatial.transform import Rotation
from amg.platform.px4_transform import Px4Allocation
from amg.platform.px4_rotor_backend import Px4RotorBackend
from amg.core.control.loop import MpcSolveError
from ...contract import action8
from .mpc.model import WholeBodyModel
from .mpc.config import MpcConfig
from .mpc.reference import WholeBodyReference
from .mpc.solver import WholeBodyMpc,NP,POSITION,ROTATION,ARM,BASE,YAW,VELOCITY,PREVIOUS,HOVER,DISTURBANCE


class NativePipeline:
    uses_expert_posture=False
    solver_name='quad_panda_whole_body_nmpc'
    actuation_mode='rotor_thrust_and_joint_torque'

    def __init__(self,io,output,config_path=None):
        self.io=io
        if config_path is None:
            default=io.asset.parent.parent/'scripts/airvla_mpc.json'
            config_path=default if default.exists() else None
        self.cfg=MpcConfig.load(config_path)
        self.dt=self.cfg.control_seconds
        self.model=WholeBodyModel(io.asset,io.body_parameters,io.armature,io.arm_damping,io.effort_limits)
        cache=Path(os.environ.get('AIRVLA_MPC_CACHE','/tmp/airvla_whole_body_mpc/cache'))
        self.output=Path(output) if output is not None else None
        if self.output is not None:
            self.output.mkdir(parents=True,exist_ok=True)
            (self.output/'physical_model_parameters.json').write_text(json.dumps(dict(bodies=io.body_parameters,armature=io.armature.tolist(),damping=io.arm_damping.tolist(),effort_limits=io.effort_limits.tolist()),indent=2)+'\n')
        self.mpc=WholeBodyMpc(self.model,self.cfg,cache)
        source=Path(__file__).resolve().parent
        digest=hashlib.sha256(self.mpc.signature.encode())
        for name in ['pipeline.py','mpc/robot_io.py','mpc/reference.py','profile.py']:
            digest.update((source/name).read_bytes())
        self.revision='native_whole_body_mpc_'+digest.hexdigest()[:12]
        state=io.whole_body_state()
        self.reference_generator=WholeBodyReference(io.kin,state,self.dt)
        self.command,error=self.model.hover_actuation(state[:13])
        if error>1e-3 or np.any(self.command<self.mpc.lower-1e-5) or np.any(self.command>self.mpc.upper+1e-5):
            raise RuntimeError(f'Initial posture cannot hover within actuator limits; residual={error}')
        metadata=self.model.metadata
        p=metadata['simulation_parameters'];positions=np.asarray(metadata['rotor_positions_body_flu_m'])@np.diag([1.,-1.,-1.])
        km=p['reaction_torque_per_thrust_m']
        allocation=Px4Allocation(positions,np.tile([0.,0.,-1.],(4,1)),np.ones(4),[km,-km,km,-km],p['maximum_thrust_per_rotor_n'],reversible=False)
        self.platform=Px4RotorBackend(io,allocation)
        self.hardware_metadata=dict(metadata,whole_body_mpc=dict(state_dimension=26,input_dimension=11,
            actuation=self.actuation_mode,parameters_source='live PhysX body mass/COM/inertia and USD joint frames',
            fingers_model='initial opening frozen in prediction; actual prismatic servos remain active',
            actuator_armature=io.armature.tolist(),actuator_damping=io.arm_damping.tolist(),joint_effort_limits_nm=io.effort_limits.tolist(),config=self.cfg.dictionary()))
        self.previous_state=None
        self.disturbance=np.zeros(13)
        ee,q,_=io.getEEPose()
        self.reference=SimpleNamespace(center=ee.copy(),levelQuat=q.copy(),openGripper=.04)
        self.controller=SimpleNamespace(lastArmCmd=state[6:13].copy(),lastGripper=.04,
            lastForce=np.zeros(3),lastTorque=np.zeros(3))
        self.predicted_state=state.copy();self.latest_diagnostics={}
        if output is not None:
            output=Path(output);output.mkdir(parents=True,exist_ok=True)
            gravity=np.asarray(self.model.bias(state[:13],np.zeros(13))).ravel()[6:13]
            if np.max(np.abs(gravity-io.gravity_joint_torques()))>.1:
                raise RuntimeError('Whole-body model gravity disagrees with PhysX; check body parameters/frames')
            snapshot=dict(control=self.solver_name,control_revision=self.revision,config=self.cfg.dictionary(),
                bodies=io.body_parameters,armature=io.armature.tolist(),damping=io.arm_damping.tolist(),
                gravity_joint_error_nm=(gravity-io.gravity_joint_torques()).tolist(),
                minimum_mass_matrix_eigenvalue=float(np.linalg.eigvalsh(np.array(self.model.mass_matrix(state[:13]))).min()))
            (output/'mpc_configuration.json').write_text(json.dumps(snapshot,indent=2)+'\n')
        self.hold()

    def start_task(self):
        """Preserve the optimizer and disturbance estimate across warm-up handover."""
        if self.output is not None:
            state=self.io.whole_body_state()
            (self.output/'dynamics_audit.json').write_text(json.dumps(self.io.dynamics_audit(self.model,state),indent=2)+'\n')

    def current_action(self):
        return action8(np.r_[self.reference.center,self.reference.levelQuat,2*self.reference.openGripper/.04-1])

    def _update_disturbance(self,state):
        if self.previous_state is not None and self.cfg.disturbance_enabled:
            midpoint=.5*(state+self.previous_state)
            acceleration=(state[13:26]-self.previous_state[13:26])/self.dt
            residual=(np.array(self.model.mass_matrix(midpoint[:13]))@acceleration+
                np.array(self.model.bias(midpoint[:13],midpoint[13:26])).ravel()-
                np.array(self.model.actuation(midpoint[:13],self.command)).ravel())
            limits=np.r_[[30.]*3,[12.]*3,[15.]*4,[4.]*3]
            residual=np.clip(residual,-limits,limits)
            alpha=1-np.exp(-self.dt/self.cfg.disturbance_time_constant_s)
            self.disturbance+=alpha*(residual-self.disturbance)
        self.previous_state=state.copy()

    def step(self,action,time_s,*,posture=None):
        a=action8(action);self.reference.center=a[:3].copy();self.reference.levelQuat=a[3:7].copy()
        self.reference.openGripper=(a[7]+1)*.02
        state=self.io.whole_body_state()
        if abs(state[3])>.8 or abs(state[4])>.8 or not np.isfinite(state).all():
            raise MpcSolveError('Whole-body NMPC flight envelope exceeded')
        self._update_disturbance(state)
        series = None if posture is None else posture.sample(np.r_[0., np.cumsum(self.mpc.grid)])
        rotation, arm, base, yaw, velocity = self.reference_generator.update(a, series)
        # Default commands share one vector. Guided commands have one row per MPC node.
        p = np.zeros(NP if series is None else (len(series), NP))
        p[..., POSITION] = a[:3]
        p[..., ROTATION] = rotation.reshape(-1, order="F")
        p[..., VELOCITY] = velocity
        p[..., PREVIOUS] = self.command
        p[..., DISTURBANCE] = self.disturbance
        p[..., ARM], p[..., BASE], p[..., YAW] = arm, base, yaw
        for row in np.atleast_2d(p):
            qref = np.r_[row[BASE], 0., 0., row[YAW], row[ARM]]
            row[HOVER] = self.model.hover_actuation(qref)[0]
        try:self.command,self.predicted_state,self.latest_diagnostics=self.mpc.solve(state,p,self.command)
        except RuntimeError as error:raise MpcSolveError(str(error)) from error
        if posture is not None:
            posture.applied(series)
        self.controller.lastArmCmd=self.predicted_state[6:13].copy()
        self.controller.lastGripper=self.reference.openGripper
        self.hold()
        return dict(status=self.latest_diagnostics['acados_status'],arm_mpc_targets=self.controller.lastArmCmd.copy(),
            arm_target_velocity=self.predicted_state[19:26].copy(),arm_slew_limited=np.zeros(7,dtype=bool),
            arm_joint_torques=self.command[4:].copy(),motor_thrusts_n=self.command[:4].copy(),
            mpc_predicted_state=self.predicted_state.copy(),mpc_disturbance=self.disturbance.copy(),
            mpc_solve_time_s=self.latest_diagnostics['solve_time_s'],mpc_cost=self.latest_diagnostics['cost'],
            mpc_residuals=self.latest_diagnostics['residuals'],
            mpc_rti_passes=self.latest_diagnostics['rti_passes'],
            mpc_warm_start_recovery=self.latest_diagnostics['warm_start_recovery'])

    def hold(self):
        rotation=self.io.kin.quaternionToMatrix(self.io.getBasePose()[1])
        force=rotation@np.array([0.,0.,self.command[:4].sum()])
        torque=self.model.motor_moments@self.command[:4]
        self.controller.lastForce=force.copy();self.controller.lastTorque=torque.copy()
        self.platform.applyBaseWrench(force,torque)
        self.io.set_arm_torques(self.command[4:])
        self.platform.setGripperTargets(self.controller.lastGripper)
