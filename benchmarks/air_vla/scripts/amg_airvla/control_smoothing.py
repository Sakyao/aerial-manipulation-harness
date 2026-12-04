"""Arm command continuity at the AMG adapter boundary; vendor files stay intact."""
import numpy as np


class ArmCommandLimiter:
    """Bound successive issued targets in rad/s and rad/s², using the real dt."""
    def __init__(self, lower, upper, velocity_deg=(20,20,30,30), acceleration_deg=(120,120,180,180)):
        self.lower=np.asarray(lower,dtype=float);self.upper=np.asarray(upper,dtype=float)
        self.vmax=np.deg2rad(velocity_deg);self.amax=np.deg2rad(acceleration_deg)
        if any(x.shape!=(4,) for x in (self.lower,self.upper,self.vmax,self.amax)) or not all(np.isfinite(x).all() for x in (self.lower,self.upper,self.vmax,self.amax)):
            raise ValueError('Expected four finite joint limits')
        if np.any(self.lower>=self.upper) or np.any(self.vmax<=0) or np.any(self.amax<=0):raise ValueError('Invalid arm limits')
        self.position=None;self.velocity=np.zeros(4)

    def reset(self, position):
        p=np.asarray(position,dtype=float)
        if p.shape!=(4,) or not np.isfinite(p).all() or np.any(p<self.lower-1e-8) or np.any(p>self.upper+1e-8):raise ValueError('Invalid initial arm target')
        self.position=np.clip(p,self.lower,self.upper).copy();self.velocity=np.zeros(4)

    def velocity_bounds(self,dt):
        if not np.isfinite(dt) or dt<=0:raise ValueError('Positive finite control dt required')
        if self.position is None:raise RuntimeError('Initialize from the last actually issued arm target')
        # Reserve enough distance to brake before a hard joint boundary.
        stop_down=np.sqrt((self.amax*dt)**2+2*self.amax*np.maximum(self.position-self.lower,0))-self.amax*dt
        stop_up=np.sqrt((self.amax*dt)**2+2*self.amax*np.maximum(self.upper-self.position,0))-self.amax*dt
        lo=np.maximum.reduce([-self.vmax,self.velocity-self.amax*dt,-stop_down])
        hi=np.minimum.reduce([self.vmax,self.velocity+self.amax*dt,stop_up])
        if np.any(lo>hi+1e-10):raise RuntimeError('No feasible bounded arm command')
        return lo,hi

    def position_bounds(self,dt):
        lo,hi=self.velocity_bounds(dt)
        return self.position+lo*dt,self.position+hi*dt

    def advance(self,target,dt):
        target=np.asarray(target,dtype=float)
        if target.shape!=(4,) or not np.isfinite(target).all():raise ValueError('Invalid arm request')
        lo,hi=self.velocity_bounds(dt);error=np.clip(target,self.lower,self.upper)-self.position
        # Brake before reaching a requested target, rather than overshooting
        # and repeatedly reversing an acceleration-limited velocity.
        stop=np.sqrt((self.amax*dt)**2+2*self.amax*np.abs(error))-self.amax*dt
        desired=np.sign(error)*np.minimum.reduce([40*np.abs(error),self.vmax,stop])
        self.velocity=np.clip(desired,lo,hi)
        self.position=self.position+self.velocity*dt
        return self.position.copy()


def continuity_cost_weights(cfg,terminal_gate):
    """Enable delta-arm residual without introducing a terminal posture in transit."""
    from scipy.linalg import block_diag
    rd=np.diag(cfg.R_delta);rd[6:10,6:10]=np.eye(4)*float(cfg.armDeltaWeight)
    terminal=np.eye(4)*float(cfg.terminalArmWeight)*float(terminal_gate)**2
    avoid=np.diag([cfg.avoidWeight,cfg.avoidWeight])
    return block_diag(np.diag(cfg.Q),np.diag(cfg.R),rd,terminal,avoid),block_diag(10*np.diag(cfg.Q),terminal,avoid)


def continuous_mpc_type():
    from .mount import mounted_mpc_type
    class ContinuousMpc(mounted_mpc_type()):
        def __init__(self,*args,control_dt=.02,**kwargs):
            self.control_dt=float(control_dt);self.arm_continuity=False;self.arm_limiter=None;self._terminal_weight_gate=None
            super().__init__(*args,**kwargs)

        def configSignature(self):return super().configSignature()+';arm_continuity=v5'

        def enable_arm_continuity(self,last_applied):
            self.arm_limiter=ArmCommandLimiter(self.armMin,self.armMax)
            self.arm_limiter.reset(last_applied);self.arm_continuity=True

        def setReferenceSequence(self,eePosRefs,eeQuatRefs,uPrev,esdfBase=None,esdfEe=None,clearance=None,basePosRefs=None,terminalGate=0.):
            if not self.arm_continuity:
                return super().setReferenceSequence(eePosRefs,eeQuatRefs,uPrev,esdfBase,esdfEe,clearance,basePosRefs,terminalGate)
            previous=np.array(uPrev,copy=True);previous[6:10]=self.arm_limiter.position
            # The vendor uses one shared gate for delta-arm and terminal posture.
            # Set the residual gate to 1, then separately restore the caller's
            # terminal-posture weight. Other costs and all constraints are unchanged.
            super().setReferenceSequence(eePosRefs,eeQuatRefs,previous,esdfBase,esdfEe,clearance,basePosRefs,1.)
            if self._terminal_weight_gate!=terminalGate:
                w,we=continuity_cost_weights(self.cfg,terminalGate)
                for i in range(self.cfg.N):self.ocpSolver.cost_set(i,'W',w)
                self.ocpSolver.cost_set(self.cfg.N,'W',we);self._terminal_weight_gate=terminalGate

        def optimize(self,*args,**kwargs):
            result=super().optimize(*args,**kwargs)
            raw=np.array(result['armCmd'],copy=True);result['arm_mpc_targets']=raw.copy()
            if self.arm_continuity:
                applied=self.arm_limiter.advance(raw,self.control_dt)
                result['armCmd']=applied;self.uCmdLast[6:10]=applied
                result['arm_target_velocity']=self.arm_limiter.velocity.copy()
                result['arm_slew_limited']=np.abs(applied-raw)>1e-10
            else:
                result['arm_target_velocity']=np.zeros(4);result['arm_slew_limited']=np.zeros(4,dtype=bool)
            return result
    return ContinuousMpc
