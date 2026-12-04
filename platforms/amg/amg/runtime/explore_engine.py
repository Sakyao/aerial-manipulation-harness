"""Autonomous exploration engine: frontier exploration + asynchronous target detection.

Reuses the avoidance engine's ESDF, self-mask, recorder and MPC plumbing. The exploration
manager only swaps the avoidance goal and heading; all trajectory safety remains in
AvoidanceManager.
"""

import json
import os
import time as _wallClock

import numpy as np

from amg.core.exploration.detector import (
    CameraProjection,
    DetectionFactory,
    DetectionFrame,
    DetectionSnapshot,
    DetectionWorker,
)
from amg.core.exploration.events import ExploreEventBus
from amg.core.exploration.frontier import FrontierConfig
from amg.core.exploration.manager import ExploreConfig, ExploreManager
from amg.core.exploration.target_manager import TargetCandidateManager, TargetConfig, TargetObservation
from amg.core.exploration.viewpoint import ViewpointConfig
from amg.core.planning.explorehud import ExploreHud
from amg.runtime.avoid_engine import AvoidEngine


class ExploreEngine(AvoidEngine):
    def execute(self):
        from amg.runtime.isaac_session import IsaacSession

        IsaacSession(self.cfg).run(self.runIsaac)

    def applyExploreSafetyConfig(self):
        cfg = self.cfg
        clearance = max(float(cfg.avoidance.clearance), float(cfg.avoidance.egoInflation))
        cfg.avoidance.clearance = clearance
        cfg.avoidance.astarMargin = max(float(cfg.avoidance.astarMargin), clearance + 0.1)
        cfg.mpc.avoidClearance = max(float(cfg.mpc.avoidClearance), clearance)
        if str(cfg.explore.targetPolicy).strip().lower() == "none":
            # FUEL's ViewNode tour cost uses the map's 0.199 m inflation, not the
            # whole-body EGO safety envelope. EGO still enforces `clearance`.
            cfg.explore.pathClearance = 0.21
        else:
            cfg.explore.pathClearance = clearance

    def buildExploreConfig(self):
        cfg = self.cfg
        explore = cfg.explore
        result = ExploreConfig()
        result.exploreHz = float(explore.exploreHz)
        result.minPlanInterval = float(explore.minPlanInterval)
        result.replanPeriod = float(explore.replanPeriod)
        result.maxVel = float(cfg.avoidance.egoMaxVel)
        result.viewpointTolerance = float(explore.viewpointTolerance)
        result.minViewFinishFraction = float(explore.minViewFinishFraction)
        result.pathClearance = float(explore.pathClearance)
        result.recoveryEnabled = bool(explore.recoveryEnabled)
        result.scanEnabled = bool(explore.scanEnabled)
        result.scanTime = float(explore.scanTime)
        result.scanRangeDeg = float(explore.scanRangeDeg)
        result.headingPlanner = bool(
            cfg.avoidance.useLidar if explore.headingPlanner is None
            else explore.headingPlanner)
        if result.headingPlanner and not bool(cfg.avoidance.useLidar):
            raise ValueError("exploration heading planner requires LiDAR")
        result.heading.segmentCount = int(explore.headingSegmentCount)
        result.heading.yawStepDeg = float(explore.headingYawStepDeg)
        result.heading.yawRangeDeg = float(explore.headingYawRangeDeg)
        result.heading.maxYawRateDeg = float(explore.headingMaxYawRateDeg)
        result.heading.rateWeight = float(explore.headingRateWeight)
        result.heading.frontierMaxCells = int(explore.headingFrontierMaxCells)
        result.heading.fovMaxRange = float(explore.headingFovMaxRange)
        result.refinedTopK = int(explore.refinedTopK)
        result.refinedRadius = float(explore.refinedRadius)
        result.viewpointMaxDecay = float(explore.viewpointMaxDecay)
        result.autoTrigger = bool(explore.autoTrigger)
        result.targetPolicy = str(explore.targetPolicy)
        result.holdAfterDone = float(explore.holdAfterDone)
        result.stopAfterFound = float(explore.stopAfterFound)
        result.farGoalDistance = float(explore.farGoalDistance)
        result.intermediateDistance = float(explore.intermediateDistance)
        result.nearGoalDistance = float(explore.nearGoalDistance)

        result.frontier = FrontierConfig()
        result.frontier.resolution = float(explore.resolution)
        result.frontier.boxMin = list(explore.boxMin)
        result.frontier.boxMax = list(explore.boxMax)
        result.frontier.updateRadius = float(explore.updateRadius)
        result.frontier.clusterMin = int(explore.clusterMin)
        result.frontier.clusterSizeXy = float(explore.clusterSizeXy)
        result.frontier.clusterSizeZ = float(explore.clusterSizeZ)

        result.viewpoint = ViewpointConfig()
        result.viewpoint.radiusMin = float(explore.viewpointRadiusMin)
        result.viewpoint.radiusMax = float(explore.viewpointRadiusMax)
        result.viewpoint.radiusCount = int(explore.viewpointRadiusCount)
        result.viewpoint.angleStepDeg = float(explore.viewpointAngleStepDeg)
        result.viewpoint.minClearance = float(explore.viewpointMinClearance)
        result.viewpoint.minVisibNum = int(explore.viewpointMinVisibNum)
        result.viewpoint.minViewpointDistance = float(explore.viewpointMinDistance)
        result.viewpoint.topViewNum = int(explore.viewpointTopNum)
        result.viewpoint.minZ = float(explore.viewpointMinZ)
        result.viewpoint.maxZ = float(explore.viewpointMaxZ)
        fovDeg = 2.0 * np.degrees(np.arctan(
            0.5 * float(cfg.camera.aperture) / float(cfg.camera.frontFocalLength)))
        result.viewpoint.fovDeg = float(explore.viewpointFovDeg) if float(explore.viewpointFovDeg) > 0.0 else fovDeg
        result.viewpoint.fovMaxRange = float(explore.viewpointFovMaxRange)
        result.viewpoint.yawStepDeg = float(explore.viewpointYawStepDeg)
        result.viewpoint.yawRangeDeg = float(explore.viewpointYawRangeDeg)
        result.viewpoint.yawDeviationWeight = float(explore.viewpointYawDeviationWeight)
        result.viewpoint.downsampleStep = int(explore.viewpointDownsampleStep)
        result.viewpoint.minCandidateDist = float(explore.viewpointMinCandidateDist)
        result.viewpoint.minUnknownClearance = float(explore.viewpointMinUnknownClearance)

        result.target = TargetConfig()
        result.target.confThreshold = float(explore.targetYoloConfThreshold)
        result.target.confirmHits = int(explore.targetConfirmHits)
        result.target.confirmWindow = float(explore.targetConfirmWindow)
        result.target.confirmRange = float(explore.targetConfirmRange)
        result.target.confirmSpread = float(explore.targetConfirmSpread)
        result.target.dedupRadius = float(explore.targetDedupRadius)
        result.target.candidateTimeout = float(explore.targetCandidateTimeout)
        return result

    def buildDetectionFrame(self, perception, scene, uam, simTime, frameId):
        basePos, baseQuat = uam.getBasePose()
        cameraPos, cameraQuatXyzw = perception.cameraWorldPose(basePos, baseQuat)
        cameraQuatWxyz = self.xyzwToWxyz(cameraQuatXyzw)
        rgb = perception.cameraRgb()
        depth = perception.cameraDepth()
        targets = scene.getExploreTargets() if hasattr(scene, "getExploreTargets") else []
        return DetectionFrame(
            rgb, depth, cameraPos, cameraQuatWxyz, perception.cameraIntrinsics(),
            stamp=simTime, simTime=simTime, frameId=frameId, targets=targets)

    def projectDetections(self, frame, detections):
        observations = []
        for detection in detections:
            if not self.detectionInsideBorder(detection, frame):
                continue
            pixels = getattr(detection, "pixels", None)
            if pixels is not None and len(pixels) > 0:
                depth = CameraProjection.pixelDepth(
                    frame.depth, pixels, percentile=50.0,
                    maxDepth=float(self.cfg.explore.maxDetectionRange))
                u, v = detection.pixelCenter()
            else:
                depth = CameraProjection.centerDepth(
                    frame.depth, detection.bbox, fraction=0.40, percentile=50.0,
                    maxDepth=float(self.cfg.explore.maxDetectionRange))
                u, v = detection.center()
            if depth is None:
                continue
            position = CameraProjection.pixelToWorld(
                u, v, depth, frame.cameraPos, frame.cameraQuatWxyz, frame.intrinsics)
            if position[2] < float(self.cfg.explore.targetMinZ) \
                    or position[2] > float(self.cfg.explore.targetMaxZ):
                continue
            boxMin = self.cfg.explore.boxMin
            boxMax = self.cfg.explore.boxMax
            if (position[0] < float(boxMin[0]) or position[0] > float(boxMax[0])
                    or position[1] < float(boxMin[1]) or position[1] > float(boxMax[1])):
                continue
            observations.append(TargetObservation(
                position, detection.confidence, detection.bbox, detection.label, frame.frameId,
                distance=float(np.linalg.norm(position - frame.cameraPos))))
        return observations

    def detectionInsideBorder(self, detection, frame):
        if getattr(detection, "pixels", None) is not None:
            return True
        margin = float(getattr(self.cfg.explore, "detectionBorderMargin", 0.0))
        if margin <= 0.0 or frame.rgb is None:
            return True
        height, width = frame.rgb.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        return (x1 >= margin * width and y1 >= margin * height
                and x2 <= (1.0 - margin) * width and y2 <= (1.0 - margin) * height)

    def saveSnapshot(self, frame, detections, candidate):
        if not self.cfg.explore.snapshotEnabled:
            return None
        try:
            import imageio.v2 as imageio

            image = DetectionSnapshot.draw(frame.rgb, detections)
            snapshotDir = os.path.join(self.cfg.layout.resultsDir, "targets")
            os.makedirs(snapshotDir, exist_ok=True)
            path = os.path.join(snapshotDir, "target_{:02d}_t{:.2f}.png".format(
                candidate.id, frame.simTime))
            imageio.imwrite(path, image)
            return path
        except Exception as exc:
            print("[warn] target snapshot failed: {}".format(exc), flush=True)
            return None

    def exploreMarkers(self, exploreManager):
        cells = []
        viewpoints = []
        for cluster in exploreManager.clusters:
            if len(cluster.cells) > 0:
                stride = max(1, len(cluster.cells) // 200)
                cells.append(cluster.cells[::stride])
            for viewpoint in cluster.viewpoints:
                viewpoints.append(viewpoint.position)
        frontierCells = np.vstack(cells) if cells else None
        viewpointArray = np.asarray(viewpoints, dtype=np.float64).reshape(-1, 3) if viewpoints else None
        return frontierCells, viewpointArray

    def updateViz(self, sliceViz, sliceRecorder, mapViz, mapRecorder, manager, eePos, vizTick):
        exploreManager = getattr(self, "exploreManager", None)
        targetManager = getattr(self, "targetManager", None)
        hud = None
        if exploreManager is not None:
            hud = ExploreHud.build(exploreManager, targetManager,
                                   now=getattr(self, "vizTime", None))
        super().updateViz(sliceViz, sliceRecorder, mapViz, mapRecorder, manager, eePos,
                          vizTick, hud=hud)
        if (exploreManager is None
                or getattr(self, "globalViz", None) is None
                or getattr(self, "globalRecorder", None) is None):
            return
        mapOnly = bool(getattr(self, "mapOnlyRecord", False))
        stride2d = int(getattr(self, "global2dStride", 2))
        stride3d = int(getattr(self, "global3dStride", 2))
        want2d = (vizTick % max(1, stride2d) == 0) if mapOnly else (vizTick % 2 == 1)
        want3d = (vizTick % max(1, stride3d) == 0) if mapOnly else (vizTick % 2 == 0)
        if want2d:
            start = _wallClock.perf_counter()
            frame = self.globalViz.render(
                manager, exploreManager, targetManager, eePos, hud=hud)
            if frame is not None:
                self.globalRecorder.writeFrame(
                    self.cfg.layout.resultPath("warehouse_map_2d.mp4"), frame)
            self.addTimer("globalViz", _wallClock.perf_counter() - start)

        global3dRecorder = getattr(self, "global3dRecorder", None)
        global3dViz = getattr(self, "global3dViz", None)
        if global3dRecorder is not None and global3dViz is not None and want3d:
            start = _wallClock.perf_counter()
            frame = global3dViz.render(
                exploreManager.frontierMap, eePos, manager=manager,
                exploreManager=exploreManager, trail=getattr(self, "baseTrail", []),
                hud=hud)
            if frame is not None:
                global3dRecorder.writeFrame(
                    self.cfg.layout.resultPath("warehouse_map_3d.mp4"), frame)
            self.addTimer("global3dViz", _wallClock.perf_counter() - start)

    def compositeStreams(self, cfg):
        streams = super().compositeStreams(cfg)
        for index, (label, _) in enumerate(streams):
            if label == "lidar":
                streams[index] = ("global_2d", cfg.layout.resultPath("warehouse_map_2d.mp4"))
                break
        return streams

    def runIsaac(self, sim):
        from amg.core.control.base_loop import BaseTrackingController
        from amg.core.control.l1 import L1Adaptive
        from amg.core.control.mpc.base_mpc import BaseMpc, BaseMpcConfig
        from amg.core.metrics.tracking import TrackingMetrics
        from amg.core.planning.avoidance import AvoidanceManager
        from amg.core.planning.references import TrajectoryReference
        from amg.isaac.perception_source import IsaacPerceptionSource
        from amg.isaac.scene import AmgScene
        from amg.isaac.uam import Uam

        cfg = self.cfg
        self.exploreManager = None
        self.targetManager = None
        self.globalViz = None
        self.globalRecorder = None
        self.global3dViz = None
        self.global3dRecorder = None
        self.mapOnlyRecord = False
        self.global2dStride = 2
        self.global3dStride = 2
        self.baseTrail = []
        self.lastTrailTime = -1.0e9
        self.mapInfo = None
        self.vizTime = 0.0
        self.applyExploreSafetyConfig()
        scene = AmgScene(cfg, withTaskObjects=False)
        sim.reset()
        scene.reset()
        uam = Uam(scene.robot)
        self.resetRobot(uam, cfg)
        sim.step()
        scene.update(sim.get_physics_dt())
        sim.set_camera_view(list(cfg.view.cameraEye), list(cfg.view.cameraTarget))

        baseCfg = BaseMpcConfig()
        baseCfg.avoidEnabled = bool(cfg.mpc.avoidEnabled)
        baseCfg.avoidClearance = float(cfg.mpc.avoidClearance)
        baseCfg.avoidHardConstraint = True
        baseCfg.yawWeight = 12.0
        baseCfg.angVelWeight = 80.0
        baseCfg.ang_vel_min = list(baseCfg.ang_vel_min)
        baseCfg.ang_vel_max = list(baseCfg.ang_vel_max)
        baseCfg.ang_vel_min[2] = -0.8
        baseCfg.ang_vel_max[2] = 0.8
        mpc = BaseMpc(
            uam.dynamics.totalMass,
            np.diag(uam.dynamics.baseInertia),
            baseCfg,
            compileDir=cfg.layout.acadosModelDir("uam_base_mpc_explore"),
            modelName="uam_base_mpc_explore",
        )
        l1 = L1Adaptive(
            uam.dynamics.totalMass,
            np.diag(uam.dynamics.baseInertia),
            cfg.control.controlDt,
            numJoints=4,
            cfg=cfg.l1,
        )

        esdf = self.buildEsdf()
        self.tsdfProbe = self.buildTsdfProbe()
        perception = IsaacPerceptionSource(scene, cfg, cameraKey="front", lidarKey="lidar")
        if cfg.avoidance.useLidar and perception.hasLidar():
            perception.buildLidarProjector()

        startBase, _ = uam.getBasePose()
        reference = TrajectoryReference(center=startBase)
        manager = AvoidanceManager(cfg.avoidance, esdf, mpc, reference=reference, goal=None)
        manager.buildPlanner()
        controller = BaseTrackingController(
            uam, mpc, l1, reference, controlDt=cfg.control.controlDt,
            avoidance=manager, armDeg=cfg.explore.stowedArmDeg)

        exploreCfg = self.buildExploreConfig()
        eventBus = ExploreEventBus.buildDefault(
            cfg.layout.resultPath("explore_events.jsonl"), bool(cfg.explore.rosEvents))
        exploreManager = ExploreManager(exploreCfg, manager, eventBus)
        targetManager = TargetCandidateManager(exploreCfg.target)
        self.exploreManager = exploreManager
        self.targetManager = targetManager
        detector = DetectionFactory.build(cfg.explore)
        worker = DetectionWorker(detector)
        if worker.enabled:
            print("[explore] detector={} queries={}".format(
                detector.kind, getattr(cfg.explore, "textQueries", [])), flush=True)
        else:
            print("[explore] detector disabled", flush=True)

        decimation = max(1, round(cfg.control.controlDt / cfg.control.physicsDt))
        avoidDecimation = max(1, round((1.0 / cfg.avoidance.avoidHz) / cfg.control.controlDt))
        detectionDecimation = max(1, int(cfg.explore.detectionEvery))
        physicsDt = cfg.control.physicsDt
        duration = cfg.control.duration

        if cfg.avoidance.useLidar and perception.hasLidar():
            for _ in range(2):
                scene.writeData()
                sim.step()
                scene.update(sim.get_physics_dt())
            warmT0 = _wallClock.time()
            if cfg.avoidance.useCamera and perception.hasCamera():
                perception.cameraDepth()
            warmT1 = _wallClock.time()
            points = perception.lidarPointsWorld()
            warmT2 = _wallClock.time()
            print("[avoid] sensor warm-up: camera={:.1f}s lidar={:.1f}s ({} pts)".format(
                warmT1 - warmT0, warmT2 - warmT1, len(points)), flush=True)

        print("[avoid] warming up ({} steps)".format(cfg.control.warmup), flush=True)
        controller.avoidance = None
        for _ in range(cfg.control.warmup):
            controller.step(0.0)
        # Warm-up does not advance physics, so L1 would otherwise accumulate a spurious
        # disturbance from "force applied but zero acceleration". Keep the MPC warm start,
        # but reset the adaptive observers before the first real step.
        controller.l1.reset()
        controller.avoidance = manager
        print("[avoid] warm-up done", flush=True)

        settleTime = float(getattr(cfg.control, "startupSettle", 0.0))
        if settleTime > 0.0:
            settleSteps = max(1, int(round(settleTime / physicsDt)))
            for _ in range(settleSteps):
                controller.step(0.0)
                scene.writeData()
                sim.step()
                scene.update(sim.get_physics_dt())
            settledBase, _ = uam.getBasePose()
            reference.center = np.asarray(settledBase, dtype=np.float64).copy()
            controller.l1.reset()
            print("[avoid] startup settle {:.2f}s at base={}".format(
                settleTime, np.round(settledBase, 2)), flush=True)

        metrics = TrackingMetrics("explore")
        camOffset = np.array(cfg.view.camOffset)
        recorder = self.buildRecorder(scene)
        sliceViz = None
        sliceRecorder = None
        mapViz = None
        mapRecorder = None
        if cfg.view.record:
            from amg.core.planning.exploreviz2d import ExploreGlobalViz2D
            from amg.core.planning.mapviz3d import MapViz3D, WarehouseMapViz3D
            from amg.core.planning.sliceviz import EsdfSliceViz
            from amg.isaac.video import FrameRecorder

            self.mapOnlyRecord = not bool(cfg.view.recordOnboard)
            if not self.mapOnlyRecord:
                sliceViz = EsdfSliceViz()
                sliceRecorder = FrameRecorder(fps=max(1, int(round(cfg.avoidance.avoidHz))))
                mapViz = MapViz3D()
                mapRecorder = FrameRecorder(
                    fps=max(1, int(round(cfg.avoidance.avoidHz / 2))))
            self.global2dStride = (
                max(1, int(round(cfg.avoidance.avoidHz / 2.0)))
                if self.mapOnlyRecord else 2)
            self.global3dStride = (
                max(1, int(round(cfg.avoidance.avoidHz / 2.0)))
                if self.mapOnlyRecord else 2)
            self.globalViz = ExploreGlobalViz2D()
            self.globalRecorder = FrameRecorder(
                fps=max(1, int(round(cfg.avoidance.avoidHz / self.global2dStride))))
            self.global3dViz = WarehouseMapViz3D()
            self.global3dRecorder = FrameRecorder(
                fps=max(1, int(round(cfg.avoidance.avoidHz / self.global3dStride))))

        print("=" * 70)
        print("explore box={}..{} detector={} avoidHz={} exploreHz={}".format(
            np.round(exploreCfg.frontier.boxMin, 2), np.round(exploreCfg.frontier.boxMax, 2),
            cfg.explore.detectorKind, cfg.avoidance.avoidHz, exploreCfg.exploreHz))
        print("explore targets={}".format(np.round(scene.getExploreTargets(), 2)), flush=True)

        debugTiming = bool(os.environ.get("AMG_DEBUG_TIMING"))
        debugState = bool(os.environ.get("AMG_EXPLORE_DEBUG_STATE"))
        self.lastDebugState = -1
        self.timers = {}
        self.lastTimerDump = -1

        time = 0.0
        controlCounter = decimation
        avoidCounter = avoidDecimation
        perceptionCounter = 0
        vizTick = 0
        doneSince = None
        stopReason = "duration"
        try:
            while sim.is_running() and (duration <= 0.0 or time < duration):
                _tIter = _wallClock.perf_counter()
                if controlCounter >= decimation:
                    if avoidCounter >= avoidDecimation:
                        _tSection = _wallClock.perf_counter()
                        self.updatePerception(perception, esdf, uam, cfg, time)
                        self.addTimer("percep", _wallClock.perf_counter() - _tSection)
                        baseNow, _ = uam.getBasePose()
                        eeNow, _, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)
                        replanStart = reference.position(time + cfg.avoidance.replanLookahead)
                        willCollide, forwardMin = (
                            manager.forwardCheck(time)
                            if cfg.avoidance.safetyEnabled else (False, np.inf))
                        if willCollide:
                            speedScale = 1.0
                            if forwardMin < cfg.avoidance.slowClearance:
                                speedScale = cfg.avoidance.slowFactor
                            if np.linalg.norm(replanStart - baseNow) > cfg.avoidance.reanchorDistance:
                                replanStart = baseNow
                            print("[safety] forward collision predicted, minDist={:.3f}, replanning{}".format(
                                forwardMin, " (slow)" if speedScale < 1.0 else ""), flush=True)
                            manager.replan(replanStart, time, speedScale=speedScale)

                        perceptionCounter += 1
                        if worker.enabled and perceptionCounter % detectionDecimation == 0:
                            _tSection = _wallClock.perf_counter()
                            frame = self.buildDetectionFrame(
                                perception, scene, uam, time, perceptionCounter)
                            worker.submit(frame)
                            self.addTimer("detectSubmit", _wallClock.perf_counter() - _tSection)
                        result = worker.latest()
                        if result is not None:
                            _tSection = _wallClock.perf_counter()
                            frame, detections = result
                            if detections and os.environ.get("AMG_EXPLORE_DEBUG_DETECT"):
                                best = max(detections, key=lambda det: det.confidence)
                                print("[detect] t={:.2f} n={} best={:.3f} bbox={} label={}".format(
                                    frame.simTime, len(detections), best.confidence,
                                    [round(v) for v in best.bbox], best.label), flush=True)
                            observations = self.projectDetections(frame, detections)
                            confirmed = targetManager.addObservations(
                                observations, frame.simTime, frameId=frame.frameId)
                            for candidate in confirmed:
                                snapshot = self.saveSnapshot(frame, detections, candidate)
                                eventBus.emit("found_target", time, {
                                    "pos": candidate.position.tolist(),
                                    "conf": float(candidate.confidence),
                                    "bbox": candidate.bbox,
                                    "snapshot": snapshot,
                                    "source": detector.kind,
                                    "candidates": targetManager.summary()["candidates"],
                                })
                                if exploreCfg.targetPolicy == "first" and not exploreManager.isDone():
                                    exploreManager.interrupt(time, baseNow, candidate)
                            self.addTimer("detectHandle", _wallClock.perf_counter() - _tSection)

                        exploreReplanned = False
                        if not exploreManager.isDone():
                            _tSection = _wallClock.perf_counter()
                            exploreReplanned = exploreManager.update(
                                time, baseNow, replanStart,
                                clearance=controller.lastClearance,
                                allowReplan=not willCollide,
                                yaw=controller.referenceYaw(time))
                            self.addTimer("explore", _wallClock.perf_counter() - _tSection)

                        markers, viewpoints = self.exploreMarkers(exploreManager)
                        manager.exploreFrontiers = markers
                        manager.exploreViewpoints = viewpoints
                        vizTick += 1
                        self.vizTime = time
                        self.updateViz(sliceViz, sliceRecorder, mapViz, mapRecorder,
                                       manager, baseNow, vizTick)
                        avoidCounter = 0
                        if exploreManager.isDone():
                            if doneSince is None:
                                doneSince = time
                                print("[explore] {}".format(exploreManager.statusLine()), flush=True)
                            holdTime = (exploreCfg.stopAfterFound if exploreManager.state == exploreManager.STATE_INTERRUPTED
                                        else exploreCfg.holdAfterDone)
                            if time - doneSince > holdTime:
                                stopReason = "target" if exploreManager.state == exploreManager.STATE_INTERRUPTED else "exploration_done"
                                break
                    _tSection = _wallClock.perf_counter()
                    controller.step(time)
                    self.addTimer("control", _wallClock.perf_counter() - _tSection)
                    controlCounter = 0
                    avoidCounter += 1
                    eePos, eeQuat, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)
                    refPos, refQuat = reference.at(time)
                    basePos, baseQuat = uam.getBasePose()
                    baseEuler = uam.kin.eulerZyxFromQuaternion(baseQuat)
                    metrics.addSample(time, refPos, refQuat, eePos, eeQuat, baseEuler=baseEuler)
                    if time - self.lastTrailTime >= 0.10:
                        self.baseTrail.append([
                            float(time), float(basePos[0]), float(basePos[1]),
                            float(basePos[2]), float(baseEuler[2])])
                        self.lastTrailTime = time
                    if debugState and int(time * 2.0) != self.lastDebugState:
                        self.lastDebugState = int(time * 2.0)
                        linWorld, _, _ = uam.getBaseVelocity()
                        joints = uam.getArmJointPositions()
                        jointVel = uam.getArmJointVelocities()
                        yaw = float(baseEuler[2])
                        speed = float(np.linalg.norm(linWorld[:2]))
                        direction = (float(np.degrees(np.arctan2(linWorld[1], linWorld[0])))
                                     if speed > 0.08 else float("nan"))
                        pathYaw = getattr(manager, "pathYaw", None)
                        activeGoal = getattr(exploreManager, "activeGoal", None)
                        print("[state] t={:.1f} pos={} yaw={:.0f} vel={:.2f} dir={} pathYaw={} ee={} ref={} err={:.2f} clear={:.2f} armVel={:.2f} target={}".format(
                            time, np.round(basePos, 2), np.degrees(yaw), speed,
                            "nan" if np.isnan(direction) else "{:.0f}".format(direction),
                            "none" if pathYaw is None else "{:.0f}".format(np.degrees(pathYaw)),
                            np.round(eePos, 2), np.round(refPos, 2),
                            float(np.linalg.norm(eePos - refPos)),
                            float(getattr(manager, "lastClearance", np.inf)),
                            float(np.max(np.abs(jointVel))),
                            "none" if activeGoal is None else np.round(activeGoal, 2)),
                            flush=True)
                    if cfg.view.follow:
                        sim.set_camera_view(basePos + camOffset, basePos)
                _tSection = _wallClock.perf_counter()
                controller.holdCommand()
                self.addTimer("hold", _wallClock.perf_counter() - _tSection)
                _tSection = _wallClock.perf_counter()
                scene.writeData()
                self.addTimer("writeData", _wallClock.perf_counter() - _tSection)
                _tSection = _wallClock.perf_counter()
                sim.step()
                self.addTimer("physStep", _wallClock.perf_counter() - _tSection)
                _tSection = _wallClock.perf_counter()
                scene.update(sim.get_physics_dt())
                self.addTimer("sceneUpd", _wallClock.perf_counter() - _tSection)
                if recorder is not None:
                    _tSection = _wallClock.perf_counter()
                    recorder.lidarCenter = getattr(self, "lidarVizCenter", None)
                    recorder.lidarPoints = getattr(self, "lidarPointsCache", None)
                    recorder.capture()
                    self.addTimer("capture", _wallClock.perf_counter() - _tSection)
                time += physicsDt
                controlCounter += 1
                self.addTimer("loop", _wallClock.perf_counter() - _tIter)
                if debugTiming and int(time * 2.0) != self.lastTimerDump:
                    self.lastTimerDump = int(time * 2.0)
                    self.dumpTimers(time)
        except KeyboardInterrupt:
            print("[info] interrupted, saving partial results")
            stopReason = "interrupted"
        if debugTiming:
            self.dumpTimers(time)

        worker.close()
        finalEePos, _, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)
        if self.global3dRecorder is not None:
            for path in self.global3dRecorder.closeWriters():
                print("saved video {}".format(path))
            self.global3dRecorder = None
        self.saveWarehouseMap(exploreManager, targetManager, manager,
                              finalEePos, time, stopReason)
        self.saveExploreSummary(exploreManager, targetManager, scene, time, stopReason)
        eventBus.close()
        if len(manager.replanMillis) > 0:
            millis = np.asarray(manager.replanMillis, dtype=np.float64)
            print("[replan] total={} failed={} millis P50={:.1f} P95={:.1f} max={:.1f}".format(
                manager.replanCount, manager.failedReplans,
                float(np.percentile(millis, 50)), float(np.percentile(millis, 95)),
                float(millis.max())), flush=True)
        self.report(metrics)
        if recorder is not None:
            for path in recorder.save():
                print("saved video {} ({} frames)".format(path, recorder.frameCount()))
        if sliceRecorder is not None:
            for path in sliceRecorder.closeWriters():
                print("saved video {}".format(path))
        if mapRecorder is not None:
            for path in mapRecorder.closeWriters():
                print("saved video {}".format(path))
        if self.globalRecorder is not None:
            for path in self.globalRecorder.closeWriters():
                print("saved video {}".format(path))
            self.globalRecorder = None
        self.saveCompositeVideo(cfg)

    def report(self, metrics):
        cfg = self.cfg
        metrics.printSummary()
        npzPath = cfg.layout.resultPath("explore.npz")
        pngPath = cfg.layout.resultPath("explore.png")
        metrics.save(npzPath)
        try:
            metrics.plot(pngPath)
        except Exception as exc:
            print("[warn] plotting failed: {}".format(exc))
        print("saved {}".format(npzPath))

    def saveWarehouseMap(self, exploreManager, targetManager, manager,
                         eePos, time, stopReason):
        if exploreManager is None:
            return
        try:
            from amg.core.exploration.map_export import WarehouseMapExporter
            from amg.core.planning.exploreviz2d import ExploreGlobalViz2D
            from amg.core.planning.mapviz3d import WarehouseMapViz3D

            exporter = WarehouseMapExporter(self.cfg.layout.resultPath)
            self.mapInfo = exporter.export(
                exploreManager.frontierMap, self.baseTrail, stopReason, time)
            hud = ExploreHud.build(exploreManager, targetManager, now=time)
            if self.globalViz is None:
                self.globalViz = ExploreGlobalViz2D()
            frame = self.globalViz.render(
                manager, exploreManager, targetManager, eePos, hud=hud)
            if frame is not None:
                self.globalViz.save(
                    self.cfg.layout.resultPath("warehouse_map_2d.png"))
            if self.global3dViz is None:
                self.global3dViz = WarehouseMapViz3D()
            self.global3dViz.render(
                exploreManager.frontierMap, eePos, manager=manager,
                exploreManager=exploreManager, trail=self.baseTrail, hud=hud)
            self.global3dViz.save(
                self.cfg.layout.resultPath("warehouse_map_3d.png"))
            print("[explore] map saved {}".format(
                self.cfg.layout.resultPath("warehouse_map.npz")), flush=True)
        except Exception as exc:
            print("[warn] warehouse map export failed: {}".format(exc), flush=True)

    def saveExploreSummary(self, exploreManager, targetManager, scene, time, stopReason):
        groundTruth = scene.getExploreTargets()
        errors = []
        for candidate in targetManager.confirmed():
            if len(groundTruth) == 0:
                continue
            errors.append(min(float(np.linalg.norm(candidate.position - target))
                              for target in groundTruth))
        summary = {
            "stopReason": stopReason,
            "simTime": float(time),
            "exploration": exploreManager.summary(),
            "targets": targetManager.summary(),
            "targetErrors": errors,
            "groundTruthTargets": [list(map(float, target)) for target in groundTruth],
            "map": getattr(self, "mapInfo", None),
        }
        path = self.cfg.layout.resultPath("explore_summary.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print("[explore] summary saved {}".format(path), flush=True)