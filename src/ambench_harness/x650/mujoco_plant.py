"""Free-flight regression with the supplied robot's inertias, joints and contacts."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .allocation import KM
from .model import ARM_JOINTS, GRIPPER_JOINTS, TILT_JOINTS, WORK_ARM


class MujocoPlant:
    """Diagnostic plant; motor speeds enter the aerodynamic model, not rotor animation."""
    substeps = 8

    def __init__(self, model, dt):
        xml = ET.parse(model.path).getroot()
        compiler = xml.find("mujoco/compiler")
        compiler.set("fusestatic", "false")
        compiler.set("meshdir", str(model.path.parent.parent / "meshes"))
        ET.SubElement(xml, "link", name="world")
        joint = ET.SubElement(xml, "joint", type="floating", name="flight")
        ET.SubElement(joint, "parent", link="world")
        ET.SubElement(joint, "child", link="base_link")
        self.plant = m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        m.opt.timestep = dt / self.substeps
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)  # empty free-flight diagnostic
        self.robot = model
        self.data = d = mj.MjData(m)
        self.base = m.body("base_link").id
        self.rotor = np.array([m.body(f"rotor_{i}").id for i in range(4)])
        tilt = model.variant == "tilt"
        names = ARM_JOINTS + GRIPPER_JOINTS + (TILT_JOINTS if tilt else ())
        self.q = np.array([m.joint(n).qposadr[0] for n in names])
        self.v = np.array([m.joint(n).dofadr[0] for n in names])
        self.effort = np.array([model.limits[n].effort for n in names])
        self.speed = np.array([model.limits[n].velocity for n in names])
        d.qpos[:3] = [0., 0., 1.2]
        d.qpos[self.q[:5]] = np.r_[WORK_ARM, .0156, .0156]
        self.kp = np.array([130., 80., 25., 2000., 2000.] + ([3.] * 4 if tilt else []))
        self.kd = np.array([6., 2., .22, 7., 7.] + ([.05] * 4 if tilt else []))
        mj.mj_forward(m, d)

    def state(self):
        d = self.data
        angles = d.qpos[self.q]
        return (d.qpos[:3].copy(), d.xmat[self.base].reshape(3, 3).copy(), d.qvel[:3].copy(),
                d.qvel[3:6].copy(), angles[:3], angles[3:5],
                angles[5:] if self.robot.variant == "tilt" else None)

    def step(self, command, arm_target, grip_target):
        d, m = self.data, self.plant
        targets = np.r_[arm_target, grip_target, grip_target]
        if command.tilt is not None:
            targets = np.r_[targets, command.tilt]
        for _ in range(self.substeps):
            # Apply forces at real moving hubs. Rotor drag reacts on the motor mounts.
            forces = d.xmat[self.rotor, 2::3] * command.thrust[:, None]
            d.xfrc_applied[self.rotor, :3] = forces
            d.xfrc_applied[self.base, 3:] = -KM * self.robot.spin_signs @ forces
            velocity = np.clip(self.kp / self.kd * (targets - d.qpos[self.q]), -self.speed, self.speed)
            torque = d.qfrc_bias[self.v] + self.kd * (velocity - d.qvel[self.v])
            d.qfrc_applied[self.v] = np.clip(torque, -self.effort, self.effort)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)

    def close(self):
        pass
