"""Shelf preview, simulator demonstrations and VLA rollouts."""

import fcntl
import os

import numpy as np

from amg.cfgops.grasp.shelf import (
    ITEMS,
    PICK_CORRIDOR_HALF_WIDTH,
    PLACE_X_RANGE,
    PLACE_Y_RANGE,
    SHELF_DATASET,
    TIER_SURFACES,
)
from amg.core.data.recorder import TransitionRecorder
from amg.core.data.writer import EpisodeWriter, ManifestWriter
from amg.core.planning.references import HoverReference
from amg.core.planning.shelf_expert import ShelfExpertReference, ShelfPickPlace
from amg.core.planning.vla import GRIPPER_MIDPOINT, OpenPiGraspPolicy, VLAReference
from amg.runtime.engine import AmgEngine
from amg.runtime.isaac_session import IsaacSession


def samplePlacements(rng):
    """Sample continuous positions with a clear straight corridor for every good."""
    placed = []
    result = {}
    for name, item in ITEMS.items():
        for _ in range(400):
            tier = int(rng.integers(0, len(TIER_SURFACES)))
            x = float(rng.uniform(*PLACE_X_RANGE))
            y = float(rng.uniform(*PLACE_Y_RANGE))
            if not all(
                t != tier or abs(y - py) >= PICK_CORRIDOR_HALF_WIDTH + max(item.footprintRadius, radius)
                for t, py, radius in placed
            ):
                continue
            placed.append((tier, y, item.footprintRadius))
            result[name] = np.array([x, y, TIER_SURFACES[tier] + 0.5 * item.size[2]])
            break
        else:
            raise RuntimeError("Could not place %s with a clear insertion corridor." % name)
    return result


def sampleShelfLayout(scene, split, layoutIndex):
    # Even/odd seed indices give disjoint layouts for a shared base seed.
    if split not in ("train", "eval") or not 0 <= layoutIndex < (2 ** 31 - 1) // 2:
        raise ValueError("Invalid shelf layout split or index.")
    seedIndex = 2 * layoutIndex + (split == "eval")
    plan = scene.randomizer.sampleEpisodePlan(scene.runPlan, seedIndex)
    return plan, samplePlacements(np.random.default_rng(plan.seed))


class ShelfRecorder(TransitionRecorder):
    def recordGroundTruth(self, scene):
        for name, (position, rotation) in scene.getGoodsPoses().items():
            self.writer.addVector(f"gt/goods/{name}", "position", position)
            self.writer.addVector(f"gt/goods/{name}", "orientation", rotation)
        bowl, rotation = scene.getBowlPose()
        self.writer.addVector("gt/bowl", "floor_center", bowl)
        self.writer.addVector("gt/bowl", "orientation", rotation)


class ShelfEngine(AmgEngine):
    def execute(self):
        IsaacSession(self.cfg).run(self.runIsaac)

    def runIsaac(self, sim):
        from amg.core.control.l1 import L1Adaptive
        from amg.core.control.loop import EeTrackingController
        from amg.core.control.mpc.ee_mpc import EeCentricMpc
        from amg.isaac.runner import GraspRunner
        from amg.isaac.uam import Uam
        from amg.runtime.factory.platformfactory import AmgPlatformFactory

        cfg = self.cfg
        scene = self.buildScene()
        sim.reset()
        scene.reset()
        sim.set_camera_view(cfg.view.cameraEye, cfg.view.cameraTarget)
        backend = AmgPlatformFactory.build(cfg, Uam(scene.robot))
        try:
            mass = backend.dynamics.totalMass
            inertia = np.diag(backend.dynamics.baseInertia)
            mpc = EeCentricMpc(
                mass, inertia, cfg.mpc, compileDir=cfg.layout.acadosModelDir("uam_ee_mpc"),
                modelName="uam_ee_mpc",
            )
            controlDt, physicsDt = cfg.control.controlDt, cfg.control.physicsDt
            runner = GraspRunner(backend, mpc, sim, scene, physicsDt=physicsDt, controlDt=controlDt)
            runner.baseInitXy = list(cfg.control.baseInitXy)
            runner.baseInitZ = cfg.control.baseInitZ
            runner.armInitDeg = list(cfg.control.armInitDeg)
            l1 = L1Adaptive(mass, inertia, controlDt, numJoints=4, cfg=cfg.l1)
            controller = EeTrackingController(backend, mpc, l1, HoverReference(np.zeros(3)), controlDt=controlDt)

            self.runTrials(scene, runner, controller)
        finally:
            AmgPlatformFactory.teardown(backend)

    def buildScene(self):
        from amg.isaac.shelf_scene import ShelfScene

        return ShelfScene(self.cfg)

    def runTrials(self, scene, runner, controller):
        cfg = self.cfg
        if cfg.shelfMode == "collect":
            self.collect(scene, runner, controller)
            return
        plan, placements = sampleShelfLayout(scene, cfg.shelfSplit, cfg.shelfLayoutIndex)
        print(f"[shelf] layout={cfg.shelfLayoutIndex} layoutSeed={plan.seed}")
        scene.resetEpisode(plan, placements)
        video = self.buildRecorder(scene)
        try:
            self.runEpisode(scene, runner, controller, placements, video=video)
        finally:
            if video is not None:
                for path in video.save():
                    print(f"[shelf] saved {path}")

    def buildRecorder(self, scene):
        from amg.isaac.video import SensorSuiteRecorder

        cfg = self.cfg
        if not cfg.view.record:
            return None
        cameras = ("front", "wrist", "overview") if cfg.view.overviewEnabled() else ("front", "wrist")
        return SensorSuiteRecorder(
            scene, cfg.layout.resultsDir, cameraKeys=cameras, fps=cfg.view.recordFps,
            captureEvery=max(1, round(1.0 / (cfg.control.physicsDt * cfg.view.recordFps))),
            maxFrames=cfg.view.recordMaxFrames, depthMax=cfg.view.recordDepthMax,
        )

    def collect(self, scene, runner, controller):
        cfg = self.cfg
        total = int(os.environ.get("AMG_EPISODES", cfg.collect.episodes))
        offset = int(os.environ.get("AMG_EPISODE_OFFSET", "0"))
        if total <= 0 or offset < 0:
            raise ValueError("AMG_EPISODES must be positive and AMG_EPISODE_OFFSET nonnegative.")
        dataDir = os.path.join(cfg.layout.dataDir, SHELF_DATASET)
        os.makedirs(dataDir, exist_ok=True)
        with open(os.path.join(dataDir, ".collect.lock"), "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Collection already running in {dataDir}.") from exc
            manifest = ManifestWriter(os.path.join(dataDir, "manifest.jsonl"))
            done = manifest.completed()
            bowlCenter = list(cfg.shelfBowlCenter)
            if any(record.get("task") != SHELF_DATASET or record.get("bowlFloorCenter") != bowlCenter
                   or record.get("baseSeed") != cfg.seed or record.get("targets") != list(cfg.shelfTargets)
                   for record in done.values()):
                raise ValueError(f"{dataDir} contains a different shelf task, bowl, seed or target schedule. "
                                 "Use a separate AMG_ROOT for a different collection configuration.")
            for index in range(offset, offset + total):
                if not runner.sim.is_running():
                    break
                layoutIndex, targetIndex = divmod(index, len(cfg.shelfTargets))
                target = cfg.shelfTargets[targetIndex]
                plan, placements = sampleShelfLayout(scene, cfg.shelfSplit, layoutIndex)
                layoutInfo = {"split": cfg.shelfSplit, "layoutIndex": layoutIndex,
                              "layoutSeed": int(plan.seed), "bowlFloorCenter": bowlCenter}
                if index in done:
                    record = done[index]
                    if record.get("target") != target or any(record.get(key) != value
                                                             for key, value in layoutInfo.items()):
                        raise ValueError(f"Episode {index} already exists with a different target or layout.")
                    continue
                scene.setTarget(target)
                scene.resetEpisode(plan, placements)
                print(f"[shelf] episode={index} layout={layoutIndex} layoutSeed={plan.seed}")
                writer = EpisodeWriter(dataDir, index)
                writer.setPlan({**plan.toDict(), **layoutInfo, "task": SHELF_DATASET,
                                "target": target, "prompt": scene.instruction,
                                "placements": {name: pos.tolist() for name, pos in placements.items()}})
                writer.writePlanFile()
                data = ShelfRecorder(cfg, writer)
                outcome = self.runEpisode(scene, runner, controller, placements, data=data)
                if outcome["reason"] == "simulation_stopped":
                    break
                h5Path = writer.finalize(attrs={**outcome, "task": SHELF_DATASET,
                                "target": target, "prompt": scene.instruction,
                                                "seed": int(plan.seed)})
                manifest.append({
                    **outcome, **layoutInfo, "task": SHELF_DATASET, "baseSeed": int(cfg.seed),
                    "targets": list(cfg.shelfTargets), "episodeIndex": index,
                    "seed": int(plan.seed), "target": target,
                    "prompt": scene.instruction, "frames": data.frameCount, "h5": os.path.relpath(h5Path, dataDir),
                })

    def runEpisode(self, scene, runner, controller, placements, video=None, data=None):
        cfg = self.cfg
        backend, sim = runner.uam, runner.sim
        preview = cfg.shelfMode == "preview"
        policyDriven = cfg.shelfMode == "vla"
        if not preview and cfg.control.duration <= 0:
            raise ValueError("A shelf pick-and-place rollout needs a positive duration.")
        runner.resetRobot()
        ee = backend.getEEPose(toolOffset=backend.kin.toolOffset)[0]
        controller.reference = HoverReference(ee)
        controller.reset()
        runner.warmupController(controller, cfg.control.warmup)
        if not preview and cfg.control.settleTime > 0:
            runner.settleController(controller, cfg.control.settleTime)
        ee = backend.getEEPose(toolOffset=backend.kin.toolOffset)[0]
        item = ITEMS[scene.target]
        home = placements[scene.target]
        surfaceZ = min(TIER_SURFACES, key=lambda z: abs(z + 0.5 * item.size[2] - home[2]))
        targetPos = scene.getTargetPose()[0]
        bowlCenter = scene.getBowlPose()[0]
        print(f"[shelf] mode={cfg.shelfMode} split={cfg.shelfSplit} target={scene.target} "
              f"tierZ={surfaceZ:.3f} targetXYZ={np.round(targetPos, 3).tolist()} "
              f"bowlXYZ={bowlCenter.tolist()} prompt={scene.instruction}")
        if not preview and np.linalg.norm(targetPos - home) > 0.020:
            result = {"success": False, "extracted": False, "reason": "target_unsettled",
                      "heldSeconds": 0.0, "settledSeconds": 0.0, "duration": 0.0}
            print(f"[shelf] {result}")
            return result
        if policyDriven:
            reference = VLAReference(ee, OpenPiGraspPolicy(cfg.vlaUrl),
                                     prompt=scene.instruction, asynchronous=cfg.vlaAsync)
        elif preview:
            reference = controller.reference
        else:
            reference = ShelfExpertReference(ee, targetPos, item.size, surfaceZ, bowlCenter, item.shape)
        controller.reference = reference
        try:
            result = self.rollout(scene, runner, controller, ShelfPickPlace(item, surfaceZ, bowlCenter), video, data)
            print(f"[shelf] {result}")
            return result
        finally:
            if policyDriven:
                reference.close()

    def rollout(self, scene, runner, controller, score, video, data):
        from amg.core.control.loop import MpcSolveError

        cfg = self.cfg
        backend, sim, reference = runner.uam, runner.sim, controller.reference
        preview = cfg.shelfMode == "preview"
        expert = isinstance(reference, ShelfExpertReference)
        policyDriven = isinstance(reference, VLAReference)
        success = False
        reason = "preview" if preview else "episode_timeout"
        step = 0
        while sim.is_running() and (cfg.control.duration <= 0 or step * runner.physicsDt < cfg.control.duration):
            t = step * runner.physicsDt
            if step % runner.decimation == 0:
                if policyDriven:
                    reference.update(t, scene, backend, controller.lastGripper)
                    if reference.failed is not None:
                        reason = "policy_inference_failed"
                        break
                if not preview:
                    ee = backend.getEEPose(toolOffset=backend.kin.toolOffset)[0]
                    target, rotation = scene.getTargetPose()
                    aperture = backend.getGripperPosition()
                    if expert:
                        reference.update(t, ee, target, aperture, rotation)
                        if reference.failure:
                            reason = reference.failure
                            break
                try:
                    controller.step(t, requireValidSolution=not preview)
                except MpcSolveError as exc:
                    print(f"[shelf] {exc}")
                    success, reason = False, "mpc_failed"
                    break
                if not preview:
                    success = score.update(t, ee, target, aperture,
                                           controller.lastGripper < GRIPPER_MIDPOINT, rotation)
                if data is not None:
                    data.step(t, controller, backend, scene)
                if success:
                    reason = "placed_in_bowl"
                    break
            controller.holdCommand()
            scene.writeData()
            sim.step()
            scene.update(sim.get_physics_dt())
            runner.callPhysicsStep()
            if video is not None:
                video.capture()
            step += 1
        if not sim.is_running() and not success:
            reason = "simulation_stopped"
        return {"success": bool(success), "extracted": bool(score.extracted), "reason": reason,
                "heldSeconds": float(score.heldSeconds), "settledSeconds": float(score.settledSeconds),
                "duration": step * runner.physicsDt}
