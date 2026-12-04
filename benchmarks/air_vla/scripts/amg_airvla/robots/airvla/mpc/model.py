"""Floating-base quad/Panda dynamics from rigid-body virtual work.

Coordinates are [world position, ZYX roll/pitch/yaw, seven arm angles].
The 13 generalized velocities are chassis-frame linear/angular velocity and
seven joint rates. This body-twist formulation retains full coupling while
avoiding redundant world-rotation terms in the mass matrix.
All bodies contribute translational, rotational, Coriolis and gravity terms.
The two lightweight fingers are frozen at the measured initial opening in
this prediction model; their actual prismatic servos remain in PhysX.
"""
from pathlib import Path
import json
import casadi as ca
import numpy as np
from ..kinematics import PandaKinematics


def skew(v):
    return ca.vertcat(ca.horzcat(0, -v[2], v[1]),
                      ca.horzcat(v[2], 0, -v[0]),
                      ca.horzcat(-v[1], v[0], 0))


def rotation(axis, angle):
    k = skew(ca.DM(axis))
    return ca.DM.eye(3) + ca.sin(angle)*k + (1-ca.cos(angle))*(k@k)


def transform(r, p=None):
    return ca.vertcat(ca.horzcat(r, ca.DM.zeros(3, 1) if p is None else p),
                      ca.horzcat(ca.DM.zeros(1, 3), 1))


def euler_rotation(rpy):
    return rotation([0, 0, 1], rpy[2]) @ rotation([0, 1, 0], rpy[1]) @ rotation([1, 0, 0], rpy[0])




class WholeBodyModel:
    nq = 13
    nx = 26
    nu = 11

    def __init__(self, asset, bodies, actuator_armature=None, actuator_damping=None, effort_limits=None):
        self.asset = Path(asset)
        self.kin = PandaKinematics(asset)
        self.bodies = bodies
        self.armature = np.asarray(actuator_armature if actuator_armature is not None else [.1]*4+[.01]*3)
        self.damping = np.asarray(actuator_damping if actuator_damping is not None else [1.]*7)
        self.effort_limits=np.asarray(effort_limits if effort_limits is not None else [87.]*4+[12.]*3)
        self.metadata = json.loads(self.asset.with_suffix('.json').read_text())
        self.mass = sum(b['mass'] for b in bodies)
        self.effective_bodies = self._merge_fixed_bodies()
        self._build()

    def _merge_fixed_bodies(self):
        """Exactly combine rigidly attached parts before symbolic differentiation."""
        def combine(name, parts):
            mass=sum(b['mass'] for b,_ in parts)
            centre=sum(b['mass']*(t[:3,3]+t[:3,:3]@np.asarray(b['com'])) for b,t in parts)/mass
            inertia=np.zeros((3,3))
            for b,t in parts:
                offset=t[:3,3]+t[:3,:3]@np.asarray(b['com'])-centre
                inertia+=t[:3,:3]@np.asarray(b['inertia'])@t[:3,:3].T+b['mass']*(np.dot(offset,offset)*np.eye(3)-np.outer(offset,offset))
            return dict(name=name,mass=mass,com=centre.tolist(),inertia=inertia.tolist())
        fixed=[];hand=[];moving=[]
        for b in self.bodies:
            if not b['name'].startswith('panda_'):
                fixed.append((b,np.asarray(b['fixed_transform'])))
            elif b['name']=='panda_link0':fixed.append((b,self.kin.mount))
            elif b['name']=='panda_hand':hand.append((b,np.eye(4)))
            elif 'finger' in b['name']:hand.append((b,np.asarray(b['fixed_transform'])))
            else:moving.append(b)
        return [combine('fixed_base',fixed),*moving,combine('panda_hand',hand)]

    def _body_frames(self, arm):
        t = ca.DM(self.kin.mount)
        frames = {'fixed_base': (ca.DM.eye(4), ca.SX.zeros(3, 7)), 'panda_link0': (t, ca.SX.zeros(3, 7))}
        axes = []
        for i, (a, b, axis) in enumerate(self.kin.frames):
            t = t @ ca.DM(a)
            axes.append(t[:3, :3] @ ca.DM(axis))
            t = t @ transform(rotation(axis, arm[i])) @ ca.DM(b)
            j = ca.horzcat(*(axes+[ca.SX.zeros(3, 1)]*(6-i)))
            frames['panda_link'+str(i+1)] = (t, j)
        hand = t @ ca.DM(self.kin.hand)
        frames['panda_hand'] = (hand, j)
        for b in self.bodies:
            n = b['name']
            if n.startswith('panda_'):
                if 'finger' in n:
                    frames[n] = (hand @ ca.DM(b['fixed_transform']), j)
            else:
                frames[n] = (ca.DM(b['fixed_transform']), ca.SX.zeros(3, 7))
        tool = hand @ transform(ca.DM(self.kin.tool_rotation), ca.DM([0, 0, self.kin.toolOffset]))
        return frames, tool

    def _build(self):
        q=ca.SX.sym('q',13)
        v=ca.SX.sym('body_twist_and_joint_rates',13)
        acceleration=ca.SX.sym('body_acceleration',13)
        arm=q[6:13];joint_rates=v[6:13];omega=v[3:6]
        r=euler_rotation(q[3:6])
        frames,tool_local=self._body_frames(arm)
        mass_matrix=ca.SX.zeros(13,13);bias=ca.SX.zeros(13,1)
        gravity=9.81*ca.vertcat(ca.sin(q[4]),-ca.sin(q[3])*ca.cos(q[4]),-ca.cos(q[3])*ca.cos(q[4]))
        potential=0;com=ca.SX.zeros(3,1)
        for body in self.effective_bodies:
            t,ja=frames[body['name']]
            centre=t[:3,3]+t[:3,:3]@ca.DM(body['com'])
            jr=ca.jacobian(centre,arm)
            jv=ca.horzcat(ca.DM.eye(3),-skew(centre),jr)
            jw=ca.horzcat(ca.SX.zeros(3,3),ca.DM.eye(3),ja)
            inertia=t[:3,:3]@ca.DM(body['inertia'])@t[:3,:3].T
            relative_linear=jr@joint_rates
            relative_omega=ja@joint_rates
            linear_bias=(ca.cross(omega,v[:3])+ca.cross(omega,ca.cross(omega,centre))+
                         2*ca.cross(omega,relative_linear)+ca.jtimes(relative_linear,arm,joint_rates))
            angular_bias=ca.cross(omega,relative_omega)+ca.jtimes(relative_omega,arm,joint_rates)
            body_omega=omega+relative_omega
            force_bias=body['mass']*(linear_bias-gravity)
            torque_bias=inertia@angular_bias+ca.cross(body_omega,inertia@body_omega)
            mass_matrix+=body['mass']*(jv.T@jv)+jw.T@inertia@jw
            bias+=jv.T@force_bias+jw.T@torque_bias
            world_position=q[:3]+r@centre
            potential+=body['mass']*9.81*world_position[2]
            com+=body['mass']*world_position/self.mass
        mass_matrix[6:13,6:13]+=ca.diag(ca.DM(self.armature))
        bias[6:13]+=ca.DM(self.damping)*joint_rates
        positions=np.asarray(self.metadata['rotor_positions_body_flu_m'])
        km=self.metadata['simulation_parameters']['reaction_torque_per_thrust_m']
        moments=np.stack([np.cross(p,[0,0,1]) for p in positions],axis=1)
        moments[2]+=np.array([-km,km,-km,km])
        self.motor_moments=moments
        self.input_matrix=np.zeros((13,11));self.input_matrix[2,:4]=1.
        self.input_matrix[3:6,:4]=moments;self.input_matrix[6:13,4:11]=np.eye(7)
        inputs=ca.SX.sym('actuation',11)
        tool_position=q[:3]+r@tool_local[:3,3]
        tool_rotation=r@tool_local[:3,:3]
        tool_linear=r@(v[:3]+ca.cross(omega,tool_local[:3,3])+ca.jacobian(tool_local[:3,3],arm)@joint_rates)
        roll,pitch=q[3],q[4]
        euler_rate=ca.vertcat(omega[0]+ca.tan(pitch)*(ca.sin(roll)*omega[1]+ca.cos(roll)*omega[2]),
                             ca.cos(roll)*omega[1]-ca.sin(roll)*omega[2],
                             (ca.sin(roll)*omega[1]+ca.cos(roll)*omega[2])/ca.cos(pitch))
        opts={'cse':True}
        self.mass_matrix=ca.Function('wb_mass',[q],[mass_matrix],opts)
        self.bias=ca.Function('wb_bias',[q,v],[bias],opts)
        self.actuation=ca.Function('wb_actuation',[q,inputs],[ca.DM(self.input_matrix)@inputs],opts)
        self.inverse_dynamics=ca.Function('wb_inverse',[q,v,acceleration],[mass_matrix@acceleration+bias],opts)
        self.features=ca.Function('wb_features',[q,v],[tool_position,tool_rotation,tool_linear,com],opts)
        self.kinematic_velocity=ca.Function('wb_kinematic_velocity',[q,v],[ca.vertcat(r@v[:3],euler_rate,joint_rates)],opts)
        self.energy=ca.Function('wb_energy',[q,v],[.5*ca.mtimes([v.T,mass_matrix,v])+potential],opts)

    def implicit_model(self):
        """Coupled ODE in chassis-frame twist, with world pose coordinates."""
        x=ca.MX.sym('state',26);xd=ca.MX.sym('state_derivative',26)
        u=ca.MX.sym('input',11);disturbance=ca.MX.sym('generalized_disturbance',13)
        q,v=x[:13],x[13:26]
        residual=ca.vertcat(xd[:13]-self.kinematic_velocity(q,v),
            self.mass_matrix(q)@xd[13:26]+self.bias(q,v)-self.actuation(q,u)-disturbance)
        return x,xd,u,disturbance,residual

    def hover_actuation(self,coordinates):
        g=np.asarray(self.bias(coordinates,np.zeros(13))).reshape(-1)
        value=np.linalg.lstsq(self.input_matrix,g,rcond=None)[0]
        return value,float(np.linalg.norm(self.input_matrix@value-g))
