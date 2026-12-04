"""Live state and effort interface for the torque-level whole-body controller."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from ..robot_io import NativeRobotIO
from ....robot_io import array
from .parameters import body_parameters


class WholeBodyRobotIO(NativeRobotIO):
    def __init__(self, robot, asset):
        super().__init__(robot, asset)
        centres=array(robot.data.body_com_pos_b)[0]
        orientations=array(robot.data.body_com_quat_b)[0]
        inertias=array(robot.data.default_inertia)[0].reshape(-1,3,3)
        measured={}
        for i,name in enumerate(robot.body_names):
            principal=Rotation.from_quat(orientations[i]).as_matrix()
            inertia=principal@inertias[i]@principal.T
            measured[name]=dict(mass=float(self.masses[i]),com=centres[i].tolist(),inertia=((inertia+inertia.T)*.5).tolist())
        self.body_parameters=body_parameters(asset,measured,self.getGripperPosition())
        self.armature=array(robot.data.joint_armature)[0,self.armJointIndices]
        self.arm_damping=array(robot.data.joint_damping)[0,self.armJointIndices]
        self.effort_limits=array(robot.data.joint_effort_limits)[0,self.armJointIndices]
        self.chassis_com=centres[self.baseBodyIdx]
        self.previous_yaw=None

    def whole_body_state(self):
        position,quaternion=self.getBasePose()
        rpy=Rotation.from_quat(quaternion[[1,2,3,0]]).as_euler('xyz')
        if self.previous_yaw is not None:
            rpy[2]=self.previous_yaw+np.arctan2(np.sin(rpy[2]-self.previous_yaw),np.cos(rpy[2]-self.previous_yaw))
        self.previous_yaw=float(rpy[2])
        linear=array(self.robot.data.root_link_lin_vel_b)[0]
        omega=array(self.robot.data.root_link_ang_vel_b)[0]
        return np.r_[position,rpy,self.getArmJointPositions(),linear,omega,self.getArmJointVelocities()]

    def set_arm_torques(self, torques):
        values=torch.as_tensor(np.asarray(torques),device=self.device,dtype=torch.float32).reshape(1,7)
        self.robot.actuators.target_command.set_effort_index(value=values,joint_ids=self.armJointIndices,env_ids=[0])

    def applyBaseWrenchMixed(self, forceWorld, torqueBody, envIdx=0):
        # Rotor moments are about the chassis origin; PhysX applies force at its COM.
        rotation=self.kin.quaternionToMatrix(self.getBasePose(envIdx)[1])
        corrected=np.asarray(torqueBody)-np.cross(self.chassis_com,rotation.T@forceWorld)
        return super().applyBaseWrenchMixed(forceWorld,corrected,envIdx)

    def gravity_joint_torques(self):
        values=array(self.robot.data.gravity_compensation_forces)[0][-len(self.robot.joint_names):]
        return values[self.armJointIndices]

    def dynamics_audit(self,model,state):
        matrix=array(self.robot.data.mass_matrix)[0]
        indices=np.r_[np.arange(6),6+np.array(self.armJointIndices)].astype(int)
        selected=matrix[np.ix_(indices,indices)]
        # PhysX reports bare articulation inertia, excluding actuator armature.
        augmented=selected+np.diag(np.r_[np.zeros(6),self.armature])
        predicted=np.asarray(model.mass_matrix(state[:13]))
        return dict(physx_mass_matrix=selected.tolist(),physx_with_armature=augmented.tolist(),predicted_mass_matrix=predicted.tolist(),
                    maximum_mass_matrix_difference=float(np.abs(augmented-predicted).max()),
                    gravity_joint_error_nm=(np.array(model.bias(state[:13],np.zeros(13))).ravel()[6:]-self.gravity_joint_torques()).tolist())
