import numpy as np

from amg.core.planning.vla import readCameraRgb


class TransitionRecorder:
    # Samples state, action, ground truth and optional sensors at a fixed rate (default 10 Hz)
    # while the controller runs at the higher control rate. Frames are index-aligned across
    # HDF5 state, image and lidar outputs.
    def __init__(self, cfg, writer):
        self.cfg = cfg
        self.writer = writer
        self.recordHz = float(cfg.camera.fps)
        self.recordDt = 1.0 / self.recordHz
        self.lastTime = None
        self.frameCount = 0

    def shouldCapture(self, t):
        if self.lastTime is None:
            return True
        return (t - self.lastTime) >= self.recordDt - 1e-6

    def step(self, t, controller, uam, scene):
        if not self.shouldCapture(t):
            return False
        self.lastTime = t
        index = self.frameCount
        self.recordState(t, index, controller, uam, scene)
        if self.cfg.collect.recordImages:
            self.recordImages(index, scene)
        if self.cfg.collect.recordLidar:
            self.recordLidar(index, scene)
        self.writer.frameCount = index + 1
        self.frameCount += 1
        return True

    def recordState(self, t, index, controller, uam, scene):
        writer = self.writer
        writer.addTime(t)

        basePos, baseQuat = uam.getBasePose()
        linWorld, _, angBody = uam.getBaseVelocity()
        armPos = uam.getArmJointPositions()
        armVel = uam.getArmJointVelocities()
        eePos, eeQuat, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)

        writer.addVector("obs", "base_pos", basePos)
        writer.addVector("obs", "base_quat", baseQuat)
        writer.addVector("obs", "base_lin_vel", linWorld)
        writer.addVector("obs", "base_ang_vel", angBody)
        writer.addVector("obs", "arm_pos", armPos)
        writer.addVector("obs", "arm_vel", armVel)
        writer.addVector("obs", "ee_pos", eePos)
        writer.addVector("obs", "ee_quat", eeQuat)
        if getattr(self.cfg.collect, "recordGripper", False):
            writer.addScalar("obs/gripper_pos", uam.getGripperPosition())
        writer.addVector("obs", "wrench_prev", np.concatenate([controller.lastForce, controller.lastTorque]))

        writer.addVector("action/low", "force", controller.lastForce)
        writer.addVector("action/low", "torque", controller.lastTorque)
        writer.addVector("action/low", "arm_cmd", controller.lastArmCmd)
        writer.addScalar("action/low/gripper", controller.lastGripper)

        refPos, refQuat = controller.reference.at(t)
        writer.addVector("action/high", "ee_pos_ref", refPos)
        writer.addVector("action/high", "ee_quat_ref", refQuat)
        phase = controller.reference.phaseName(t) if hasattr(controller.reference, "phaseName") else ""
        writer.addLabel("phase", phase)

        self.recordGroundTruth(scene)

    def recordGroundTruth(self, scene):
        writer = self.writer
        canPos, canQuat = scene.getCanPose()
        bowlPos, bowlQuat = scene.getBowlPose()
        writer.addVector("gt", "can_pos", canPos)
        writer.addVector("gt", "can_quat", canQuat)
        writer.addVector("gt", "bowl_pos", bowlPos)
        writer.addVector("gt", "bowl_quat", bowlQuat)

    def cameraDepth(self, scene, name):
        tensor = scene[name].data.output["depth"].torch
        frame = tensor[0].detach().cpu().numpy()
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = frame[..., 0]
        depthMm = np.where(np.isfinite(frame), frame * 1000.0, 0.0)
        return np.clip(depthMm, 0.0, 65535.0).astype(np.uint16)

    def recordImages(self, index, scene):
        quality = self.cfg.camera.jpegQuality
        self.writer.writeImage("front", "rgb", index, readCameraRgb(scene, "front"), quality)
        self.writer.writeImage("front", "depth", index, self.cameraDepth(scene, "front"), quality)
        self.writer.writeImage("wrist", "rgb", index, readCameraRgb(scene, "wrist"), quality)
        self.writer.writeImage("wrist", "depth", index, self.cameraDepth(scene, "wrist"), quality)

    def recordLidar(self, index, scene):
        hits = scene["lidar"].data.ray_hits_w.torch[0].detach().cpu().numpy()
        mask = np.isfinite(hits).all(axis=1)
        points = hits[mask]
        self.writer.writeLidar(index, points)
