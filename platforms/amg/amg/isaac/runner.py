"""Reusable episode runner for tracking experiments.

Runs one tracking episode on an existing simulation/robot pair, with a clean reset in
between episodes. This lets an ablation run many configurations inside a single Isaac
session (avoiding the ~1 minute startup cost per configuration).
"""

import numpy as np
import torch

from amg.config.subconfigs import ControlParams
from amg.core.control.l1 import L1Adaptive, L1Config
from amg.core.control.loop import EeTrackingController
from amg.core.metrics.grasp import GraspMetrics
from amg.core.model.gripper import GripperConfig
from amg.core.planning.references import HoverReference
from amg.core.planning.tasks import PickPlaceReference
from amg.core.planning.vla import GRIPPER_MIDPOINT
from amg.isaac.uam import ARM_JOINT_NAMES


class GraspRunner:
    baseInitZ = ControlParams.baseInitZ
    baseInitXy = list(ControlParams.baseInitXy)
    armInitDeg = ControlParams.armInitDeg

    def __init__(self, uam, mpc, sim, scene, physicsDt=0.005, controlDt=0.02):
        self.uam = uam
        self.mpc = mpc
        self.sim = sim
        self.scene = scene
        self.physicsDt = physicsDt
        self.controlDt = controlDt
        self.decimation = max(1, round(controlDt / physicsDt))
        robot = self.uam.robot
        self.initJointPos = robot.data.joint_pos.clone()

    def resetRobot(self):
        robot = self.uam.robot
        pose = torch.tensor(
            [[self.baseInitXy[0], self.baseInitXy[1], self.baseInitZ, 0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=robot.device,
        )
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=robot.device))
        joints = self.initJointPos.clone()
        joints[0, robot.joint_names.index("arm_lfinger_joint")] = GripperConfig.openValue
        joints[0, robot.joint_names.index("arm_rfinger_joint")] = GripperConfig.openValue
        for i, name in enumerate(ARM_JOINT_NAMES):
            joints[0, robot.joint_names.index(name)] = float(np.deg2rad(self.armInitDeg[i]))
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        robot.update(self.physicsDt)

    def resetEpisode(self, plan=None):
        if plan is not None:
            self.scene.resetEpisode(plan)
        self.resetRobot()
        self.scene.resetObjects()
        return self.scene.getCanPose()[0], self.scene.getBowlPose()[0]

    def callPhysicsStep(self):
        hook = getattr(self.uam, "onPhysicsStep", None)
        if hook is not None:
            hook(self.physicsDt)

    def warmupController(self, controller, steps=80):
        for _ in range(steps):
            controller.step(0.0)
        # Warm-up does not advance physics, so the L1 observer would see "force applied,
        # zero acceleration" and build a spurious counter-disturbance. Reset only L1 (keep
        # the MPC warm-start) so adaptation starts cleanly when the loop begins stepping.
        controller.l1.reset()

    def settleController(self, controller, settleTime):
        holdRef = HoverReference(self.uam.getEEPose(toolOffset=self.uam.kin.toolOffset)[0])
        controller.reference = holdRef
        steps = int(settleTime / self.physicsDt)
        controlCounter = self.decimation
        for _ in range(steps):
            if controlCounter >= self.decimation:
                controller.step(0.0)
                controlCounter = 0
            controller.holdCommand()
            self.scene.writeData()
            self.sim.step()
            self.scene.update(self.sim.get_physics_dt())
            self.callPhysicsStep()
            controlCounter += 1

    def runEpisode(self, l1Config=None, duration=None, warmup=80, name="pick_place", plan=None, randomize=False, recorder=None, dataRecorder=None, followCamera=False, camOffset=None, settleTime=1.5, graspOnly=False, policyReferenceFactory=None, requireUprightObject=False, vlaTeacher=False):
        # The policy path needs a timeout to know when to stop, but it is not limited to grasping:
        # the demonstrations now cover lift-transfer-place, and VLAReference simply tracks the
        # policy's waypoints and gripper commands for as long as the episode runs.
        if policyReferenceFactory is not None and (duration is None or duration <= 0):
            raise ValueError("VLA requires a positive episode timeout.")
        if plan is None and randomize:
            plan = self.scene.randomizer.sampleEpisodePlan(self.scene.runPlan, 0)
        canPos, bowlPos = self.resetEpisode(plan)
        eeStart, _, _ = self.uam.getEEPose(toolOffset=self.uam.kin.toolOffset)

        cfg = l1Config if l1Config is not None else L1Config()
        l1 = L1Adaptive(
            self.uam.dynamics.totalMass,
            np.diag(self.uam.dynamics.baseInertia),
            self.controlDt,
            numJoints=4,
            cfg=cfg,
        )
        holdRef = HoverReference(eeStart)
        controller = EeTrackingController(self.uam, self.mpc, l1, holdRef, controlDt=self.controlDt)
        controller.reset()
        self.warmupController(controller, warmup)

        # Pre-settle with physics so the recorded trajectory starts from a steady state
        # (removes the power-on transient: initial force spike / base-attitude wobble).
        if settleTime > 0.0:
            self.settleController(controller, settleTime)

        # Reject the episode before a single frame is written if the object is not resting
        # upright on the tabletop. Physics occasionally topples the can during the settle (it
        # then rests on its side, one radius lower) or launches it off the table entirely; a
        # demonstration recorded from that state cannot be grasped and only teaches noise.
        # Checked here rather than after the fact because discarding a finished episode means
        # deleting hundreds of sidecar files.
        settledCan, _ = self.scene.getCanPose()
        if requireUprightObject and abs(settledCan[2] - canPos[2]) > 0.010:
            print("[runner] reject episode: object settled at z={:.3f}, expected {:.3f}".format(
                settledCan[2], canPos[2]))
            return None, controller

        # Rebuild the trajectory from the settled EE pose so its first waypoint matches.
        eeStart, _, _ = self.uam.getEEPose(toolOffset=self.uam.kin.toolOffset)
        if policyReferenceFactory is not None:
            reference = policyReferenceFactory(eeStart)
        elif vlaTeacher or graspOnly:
            from amg.core.planning.vla_teacher import PickPlacePlan, PickPlaceReference as VlaTeacher

            scriptPlan = PickPlacePlan()
            if plan is not None:
                rng = np.random.default_rng(plan.seed)
                scriptPlan.approachTime *= rng.uniform(0.80, 1.25)
                scriptPlan.descendTime *= rng.uniform(0.80, 1.25)
                # Timing alone leaves the path shape identical every episode; sample the
                # approach height, pre-lift, climb height and retreat distance too. This applies
                # to the full pick-and-place as well, not just grasp-only.
                scriptPlan.sampleGeometry(rng)
            reference = VlaTeacher(eeStart, canPos, bowlPos, plan=scriptPlan, graspOnly=graspOnly)
        else:
            reference = PickPlaceReference(eeStart, canPos, bowlPos)
        controller.reference = reference

        metrics = GraspMetrics(name, canHome=canPos, placeTolerance=self.scene.placeTolerance,
                               graspOnly=graspOnly, saveSuccess=policyReferenceFactory is not None)
        total = duration if duration is not None else reference.duration
        policyDriven = policyReferenceFactory is not None
        try:
            self.runReference(controller, metrics, total, recorder, dataRecorder, followCamera, camOffset, policyDriven)
        finally:
            if policyDriven:
                reference.close()
        return metrics, controller

    def runReference(self, controller, metrics, total, recorder, dataRecorder, followCamera, camOffset, policyDriven):
        reference = controller.reference
        time = 0.0
        controlCounter = self.decimation
        while time < total:
            if controlCounter >= self.decimation:
                if policyDriven:
                    reference.update(time, self.scene, self.uam, controller.lastGripper)
                tick = getattr(reference, "tick", None)
                if tick is not None:
                    # The scripted reference gates its gripper events on the plant state, so it
                    # needs the current end-effector and object poses before it is queried.
                    eeTick, _, _ = self.uam.getEEPose(toolOffset=self.uam.kin.toolOffset)
                    canTick, _ = self.scene.getCanPose()
                    bowlTick, _ = self.scene.getBowlPose()
                    tick(time, eeTick, canTick, bowlTick)
                result = controller.step(time, requireValidSolution=policyDriven)
                controlCounter = 0
                eePos, eeQuat, _ = self.uam.getEEPose(toolOffset=self.uam.kin.toolOffset)
                refPos, refQuat = reference.at(time)
                canNow, _ = self.scene.getCanPose()
                bowlNow, _ = self.scene.getBowlPose()
                basePos, baseQuat = self.uam.getBasePose()
                baseEuler = self.uam.kin.eulerZyxFromQuaternion(baseQuat)
                metrics.addGraspSample(
                    time, refPos, refQuat, eePos, eeQuat, canNow, bowlNow,
                    phase=reference.phaseName(time), baseEuler=baseEuler,
                    gripperClosed=controller.lastGripper < GRIPPER_MIDPOINT,
                    mpcStatus=result["status"] if metrics.graspOnly else None,
                )
                if followCamera and camOffset is not None:
                    self.sim.set_camera_view(basePos + camOffset, basePos)
                if dataRecorder is not None:
                    dataRecorder.step(time, controller, self.uam, self.scene)
            controller.holdCommand()
            self.scene.writeData()
            self.sim.step()
            self.scene.update(self.sim.get_physics_dt())
            if recorder is not None:
                recorder.capture()
            self.callPhysicsStep()
            time += self.physicsDt
            controlCounter += 1
        if policyDriven:
            medianMs = 1000.0 * np.median(reference.latencies)
            print(f"[vla] chunks applied={reference.appliedChunks}, stale={reference.staleChunks}, "
                  f"median inference={medianMs:.0f} ms, failure={reference.failed is not None}")
