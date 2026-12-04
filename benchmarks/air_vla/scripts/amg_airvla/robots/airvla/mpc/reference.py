"""Common EE-action references; no IK, expert stage or private expert commands."""
import numpy as np
from scipy.spatial.transform import Rotation
from ..profile import PLACE_ARM_DEG,DRAWER_ARM_DEG


class WholeBodyReference:
    def __init__(self,kin,initial_state,dt):
        self.kin=kin;self.yaw=float(initial_state[5]);self.dt=dt
        self.previous_position=None

    def update(self,action):
        target=self.kin.quaternionToMatrix(action[3:7])
        h=float(np.linalg.norm(target[:2,0]));blend=h*h*(3-2*h)
        arm=np.deg2rad(PLACE_ARM_DEG)*(1-blend)+np.deg2rad(DRAWER_ARM_DEG)*blend
        axis=target[:2,2]
        vertical=np.arctan2(axis[1],axis[0])-np.pi/2 if np.linalg.norm(axis)>.05 else self.yaw
        horizontal=np.arctan2(target[1,0],target[0,0]) if h>.05 else vertical
        direction=(1-blend)*np.exp(1j*vertical)+blend*np.exp(1j*horizontal)
        goal=np.angle(direction) if abs(direction)>.05 else self.yaw
        delta=np.arctan2(np.sin(goal-self.yaw),np.cos(goal-self.yaw))
        self.yaw+=float(np.clip(delta,-np.deg2rad(12)*self.dt,np.deg2rad(12)*self.dt))
        r=Rotation.from_euler('z',self.yaw).as_matrix()
        base=action[:3]-r@self.kin.local(arm)[:3,3]
        velocity=np.zeros(3) if self.previous_position is None else np.clip((action[:3]-self.previous_position)/self.dt,-.2,.2)
        self.previous_position=action[:3].copy()
        return target,arm,base,self.yaw,velocity
