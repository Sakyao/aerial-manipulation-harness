import os
import time as _wallClock

import numpy as np

from amg.runtime.engine import AmgEngine
from amg.runtime.isaac_session import IsaacSession


class AvoidEngine(AmgEngine):
    # Obstacle-avoidance navigation: nvblox ESDF (front depth camera + LiDAR) feeds clearance
    # terms into the whole-body MPC, and a front-end planner (kinodynamic A* by default; the
    # legacy grid A* via plannerKind="grid") drives the end-effector reference so the MPC does
    # not settle into a local minimum. Replans are distance/hold/event driven -- see
    # AvoidanceManager.dueReplan and plan4.md.

    # Robot self-geometry for the depth self-mask, in the base_link frame (measured extents:
    # AGENTS.md "Camera pitfalls"). The fuselage sphere covers the body box x in [-0.122, 0.105],
    # z in [-0.104, 0.005] and reaches the rotor-disc inner edges. The front camera mounts ahead
    # of the nose (x=0.16) looking level forward, so the sphere center is behind its image plane
    # and cannot blank the forward free space; the depth-gated mask keeps the ground below.
    FUSELAGE_SPHERE = (-0.0085, 0.0, -0.0495, 0.17)
    # One sphere row per arm link would under-cover the 0.38/0.45 m links, so each segment is
    # sampled with spheres spaced 1.5*radius apart.
    ARM_RADIUS = 0.06
    # Gripper spans x in [0, 0.194] in the ee (= gripper base) frame, fingers open along +/-Z.
    GRIPPER_SPHERES = [(0.05, 0.0, 0.0, 0.10), (0.15, 0.0, 0.0, 0.10)]
    # Rotor discs: z=-0.058, r=0.15, disc centres ~0.46 m out along the six arm directions
    # (arm mesh spans 0.5 m from its root, MJCF instances at 60 deg steps). The front camera
    # sees the front discs at the bottom of its FOV; without these spheres the spinning props
    # integrate as phantom obstacles that follow the drone (cameraMinRange=0.35 used to hide
    # them, but that also hid real near obstacles).
    ROTOR_RING_RADIUS = 0.46
    ROTOR_DISC_Z = -0.058
    ROTOR_SPHERE_RADIUS = 0.17

    # Offline fusion forensics (AMG_TSDF_PROBE=1): samples the TSDF over a world-space
    # region every few perception ticks and appends statistics to a JSONL file. Used to
    # watch thin structures being eroded/rebuild by the fusion backend; see buildTsdfProbe.
    tsdfProbe = None

    def execute(self):
        IsaacSession(self.cfg).run(self.runIsaac)

    def resetRobot(self, uam, cfg):
        # Place the base at the configured spawn (baseInitXy/baseInitZ) with the arm at its
        # initial angles, mirroring GraspRunner.resetRobot. Without this the drone spawns at the
        # USD default (world origin), which in the warehouse sits inside a rack.
        import torch

        from amg.core.model.gripper import GripperConfig
        from amg.isaac.uam import ARM_JOINT_NAMES

        robot = uam.robot
        pose = torch.tensor(
            [[cfg.control.baseInitXy[0], cfg.control.baseInitXy[1], cfg.control.baseInitZ, 0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=robot.device,
        )
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(torch.zeros(1, 6, device=robot.device))
        joints = robot.data.joint_pos.clone()
        if "arm_lfinger_joint" in robot.joint_names:
            joints[0, robot.joint_names.index("arm_lfinger_joint")] = GripperConfig.openValue
            joints[0, robot.joint_names.index("arm_rfinger_joint")] = GripperConfig.openValue
        for i, name in enumerate(ARM_JOINT_NAMES):
            joints[0, robot.joint_names.index(name)] = float(np.deg2rad(cfg.control.armInitDeg[i]))
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        robot.update(cfg.control.physicsDt)

    def buildEsdf(self):
        from amg.core.perception.esdf_map import EsdfMap, EsdfMapConfig

        cfg = self.cfg
        cameraParams = cfg.camera
        mapCfg = EsdfMapConfig()
        mapCfg.voxelSize = cfg.avoidance.voxelSize
        mapCfg.maxEsdfDistance = cfg.avoidance.maxEsdfDistance
        mapCfg.maxIntegrationDistanceCamera = cfg.avoidance.maxIntegrationDistanceCamera
        mapCfg.maxIntegrationDistanceLidar = cfg.avoidance.maxIntegrationDistanceLidar
        mapCfg.truncationDistanceVox = cfg.avoidance.truncationDistanceVox
        mapCfg.maxWeight = cfg.avoidance.maxWeight
        mapCfg.weightingMode = cfg.avoidance.lidarWeightingMode
        esdf = EsdfMap(mapCfg, device=cfg.control.device)

        fu = fv = None
        width = height = None
        if cfg.avoidance.useCamera:
            width, height = cameraParams.frontRgbWidth, cameraParams.frontRgbHeight
            fu = fv = self.focalPixels(cameraParams.frontFocalLength, width)
        lidarAz = lidarEl = lidarFov = None
        lidarMinBelow = lidarMaxAbove = None
        if cfg.avoidance.useLidar:
            lidarAz = int(round(360.0 / max(cfg.lidar.horizontalRes, 1e-6)))
            if lidarAz % 2 != 0:
                lidarAz += 1
            lidarEl = int(cfg.lidar.channels)
            if cfg.avoidance.lidarAsymmetric:
                # Real beam envelope [-7, +52] deg: the sensor grid rows line up with the
                # physical channels exactly (see subconfigs). The nvblox ctor takes the
                # angles below/above zero as positive numbers.
                lidarMinBelow = float(np.deg2rad(abs(cfg.lidar.verticalFovRange[0])))
                lidarMaxAbove = float(np.deg2rad(cfg.lidar.verticalFovRange[1]))
            else:
                span = max(abs(cfg.lidar.verticalFovRange[0]), abs(cfg.lidar.verticalFovRange[1]))
                lidarFov = float(np.deg2rad(2.0 * span))
        esdf.buildMapper(
            cameraFu=fu, cameraFv=fv, cameraCu=(width / 2.0 if width else None), cameraCv=(height / 2.0 if height else None),
            cameraWidth=width, cameraHeight=height,
            lidarAzimuth=lidarAz, lidarElevation=lidarEl, lidarVerticalFovRad=lidarFov,
            lidarMinBelowRad=lidarMinBelow, lidarMaxAboveRad=lidarMaxAbove,
        )
        return esdf

    def buildTsdfProbe(self):
        # AMG_TSDF_PROBE=1 opens the offline fusion forensics tap: a fixed lattice over a
        # world-space region (default: the warehouse structural column) is sampled every
        # few perception ticks and appended to a JSONL file; see core/perception/tsdf_probe.py.
        if not os.environ.get("AMG_TSDF_PROBE"):
            return None
        from amg.core.perception.tsdf_probe import TsdfProbe

        center = [float(v) for v in os.environ.get(
            "AMG_TSDF_PROBE_CENTER", "-11.2,-13.0,3.5").split(",")]
        half = [float(v) for v in os.environ.get(
            "AMG_TSDF_PROBE_HALF", "1.2,1.2,3.5").split(",")]
        return TsdfProbe(
            center, half,
            step=float(os.environ.get("AMG_TSDF_PROBE_STEP", "0.1")),
            every=int(os.environ.get("AMG_TSDF_PROBE_EVERY", "5")),
            path=os.environ.get("AMG_TSDF_PROBE_PATH", "tsdf_probe.jsonl"))

    def focalPixels(self, focalLengthCm, widthPx, apertureCm=None):
        # PinholeCameraCfg.focal_length and horizontal_aperture are both in cm; the pixel focal
        # length is focal_length / aperture * image_width.
        if apertureCm is None:
            apertureCm = float(getattr(self.cfg.camera, "aperture", 20.955))
        return float(focalLengthCm / apertureCm * widthPx)

    def runIsaac(self, sim):
        from amg.core.control.base_loop import BaseTrackingController
        from amg.core.control.l1 import L1Adaptive
        from amg.core.control.mpc.base_mpc import BaseMpc, BaseMpcConfig
        from amg.core.metrics.tracking import TrackingMetrics
        from amg.core.planning.avoidance import AvoidanceManager
        from amg.core.planning.references import PathReference, TrajectoryReference
        from amg.isaac.perception_source import IsaacPerceptionSource
        from amg.isaac.scene import AmgScene
        from amg.isaac.uam import Uam

        cfg = self.cfg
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
        mpc = BaseMpc(
            uam.dynamics.totalMass,
            np.diag(uam.dynamics.baseInertia),
            baseCfg,
            compileDir=cfg.layout.acadosModelDir("uam_base_mpc_avoid"),
            modelName="uam_base_mpc_avoid",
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

        goal = cfg.avoidance.goal
        if goal is None:
            raise ValueError("avoidance goal is not set (cfg.avoidance.goal)")
        goal = np.asarray(goal, dtype=np.float64)

        startBase, _ = uam.getBasePose()
        avoidCfg = cfg.avoidance
        if avoidCfg.plannerKind != "grid":
            # Base-only navigation: the reference is in the base frame.
            reference = TrajectoryReference(center=startBase)
        else:
            reference = PathReference([startBase, goal], speed=cfg.avoidance.pathSpeed)
        manager = AvoidanceManager(avoidCfg, esdf, mpc, reference=reference, goal=goal)
        # Build the front end up front (lazy imports inside): the kino path additionally
        # warms up scipy's L-BFGS-B, whose first call otherwise costs ~200 ms of dynamic
        # loading inside a perception tick.
        manager.buildPlanner()
        controller = BaseTrackingController(
            uam, mpc, l1, reference, controlDt=cfg.control.controlDt,
            avoidance=manager, armDeg=cfg.control.armInitDeg)

        decimation = max(1, round(cfg.control.controlDt / cfg.control.physicsDt))
        avoidDecimation = max(1, round((1.0 / cfg.avoidance.avoidHz) / cfg.control.controlDt))
        physicsDt = cfg.control.physicsDt
        duration = cfg.control.duration

        if cfg.avoidance.useLidar and perception.hasLidar():
            # Pre-warm the sensor chain when the LiDAR is enabled: the first camera read lazily
            # allocates its render buffers and the first LiDAR read merges all target meshes
            # into one warp mesh and builds its ray-casting BVH (measured ~17.5 s for the
            # warehouse env: 4017 meshes -> 18.9M faces). Paying it here keeps the one-off cost
            # in startup instead of the first perception tick of the flight (see
            # IsaacLab_LiDAR_性能问题分析与优化方案.md).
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

        # Warm-up runs the MPC before the map exists; avoidance terms are meaningless there, so
        # skip the ESDF queries entirely (also avoids querying an empty nvblox layer repeatedly).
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

        metrics = TrackingMetrics("avoid")
        camOffset = np.array(cfg.view.camOffset)
        recorder = self.buildRecorder(scene)
        sliceViz = None
        sliceRecorder = None
        mapViz = None
        mapRecorder = None
        if cfg.view.record:
            from amg.core.planning.mapviz3d import MapViz3D
            from amg.core.planning.sliceviz import EsdfSliceViz
            from amg.isaac.video import FrameRecorder

            sliceViz = EsdfSliceViz()
            sliceRecorder = FrameRecorder(fps=max(1, int(round(cfg.avoidance.avoidHz))))
            # The 3D map view is a standalone matplotlib render (map_3d.mp4), NOT scene
            # prims: camera videos stay clean and nothing can leak into nvblox integration.
            mapViz = MapViz3D()
            mapRecorder = FrameRecorder(fps=max(1, int(round(cfg.avoidance.avoidHz / 2))))
        print("=" * 70)
        print("avoid goal={} planner={} avoidHz={} voxel={} lidarAsym={} topGuard={}".format(
            goal, avoidCfg.plannerKind, cfg.avoidance.avoidHz, cfg.avoidance.voxelSize,
            cfg.avoidance.lidarAsymmetric, cfg.avoidance.kinoTopGuard))

        debugTiming = bool(os.environ.get("AMG_DEBUG_TIMING"))
        self.timers = {}
        self.lastTimerDump = -1

        time = 0.0
        controlCounter = decimation
        avoidCounter = avoidDecimation
        vizTick = 0
        goalHoldSince = None
        try:
            while sim.is_running() and (duration <= 0.0 or time < duration):
                _tIter = _wallClock.perf_counter()
                if controlCounter >= decimation:
                    # avoidCounter counts CONTROL ticks (it increments inside this branch);
                    # avoidDecimation is in control-tick units, so perception runs at avoidHz.
                    if avoidCounter >= avoidDecimation:
                        _tSection = _wallClock.perf_counter()
                        self.updatePerception(perception, esdf, uam, cfg, time)
                        self.addTimer("percep", _wallClock.perf_counter() - _tSection)
                        baseNow, _ = uam.getBasePose()
                        # Anchor replans on the current reference trajectory, not the measured
                        # base: a persistent tracking bias re-anchored at 10 Hz ratchets the
                        # reference away from the goal (observed as an endless climb).
                        replanStart = reference.position(time + avoidCfg.replanLookahead)
                        willCollide, forwardMin = (manager.forwardCheck(time)
                                                   if avoidCfg.safetyEnabled else (False, np.inf))
                        if willCollide:
                            # Safety event: bypass the dueReplan hysteresis and replan now;
                            # slow the new reference (time dilation for kino, speed scaling for
                            # grid) when clearance is critically low. A failed replan keeps the
                            # old path and the MPC soft constraints are the fallback, so no
                            # extra handling here.
                            speedScale = 1.0
                            if forwardMin < avoidCfg.slowClearance:
                                speedScale = avoidCfg.slowFactor
                            if np.linalg.norm(replanStart - baseNow) > avoidCfg.reanchorDistance:
                                replanStart = baseNow
                            print("[safety] forward collision predicted, minDist={:.3f}, replanning{}".format(
                                forwardMin, " (slow)" if speedScale < 1.0 else ""), flush=True)
                            manager.replan(replanStart, time, speedScale=speedScale)
                        elif manager.dueReplan(time, controller.lastClearance):
                            manager.replan(replanStart, time)
                        vizTick += 1
                        self.updateViz(sliceViz, sliceRecorder, mapViz, mapRecorder,
                                       manager, baseNow, vizTick)
                        avoidCounter = 0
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
                    # Early stop: once the measured EE has sat on the goal for a few seconds
                    # the rest of the episode is just hovering; skip it (and the rendering).
                    if manager.goal is not None:
                        if np.linalg.norm(eePos - manager.goal) < avoidCfg.goalTolerance:
                            if goalHoldSince is None:
                                goalHoldSince = time
                            elif time - goalHoldSince > 3.0:
                                print("[avoid] goal reached and held, stopping early at t={:.1f}".format(time),
                                      flush=True)
                                break
                        else:
                            goalHoldSince = None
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
        if debugTiming:
            self.dumpTimers(time)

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
        self.saveCompositeVideo(cfg)

    def compositeStreams(self, cfg):
        # Fixed 2x3 dashboard (overview/front/front_depth + lidar/esdf_slice/map_3d).
        # ExploreEngine overrides this to replace the unused lidar cell with the global map.
        resultsDir = cfg.layout.resultsDir
        return [
            ("overview", os.path.join(resultsDir, "overview_rgb.mp4")),
            ("front", os.path.join(resultsDir, "front_rgb.mp4")),
            ("front_depth", os.path.join(resultsDir, "front_depth.mp4")),
            ("lidar", os.path.join(resultsDir, "lidar.mp4")),
            ("esdf_slice", os.path.join(resultsDir, "esdf_slice.mp4")),
            ("map_3d", os.path.join(resultsDir, "map_3d.mp4")),
        ]

    def saveCompositeVideo(self, cfg):
        # Fixed 2x3 dashboard (overview/front/front_depth + lidar/esdf_slice/map_3d) written
        # for every avoid run; streams missing in this run (e.g. no lidar) stay blank cells.
        from amg.isaac.video import GridVideoComposer

        streams = self.compositeStreams(cfg)
        existing = [path for _, path in streams if os.path.exists(path) and os.path.getsize(path) > 0]
        if len(existing) < 2:
            print("[video] composite skipped (no recorded videos)")
            return
        try:
            GridVideoComposer.compose(streams, os.path.join(cfg.layout.resultsDir, "composite_2x3.mp4"))
        except Exception as exc:
            print("[warn] composite video failed: {}".format(exc))

    def buildRecorder(self, scene):
        # Sensor-only recording (front RGB-D + overview follow camera), mirroring
        # GraspEngine.buildRecorder: TiledCamera is an RTX sensor, so recording works
        # headless without a capture-capable visualizer.
        from amg.isaac.video import SensorSuiteRecorder

        cfg = self.cfg
        if not cfg.view.record:
            return None
        if not cfg.view.recordOnboard:
            return None
        videoFps = cfg.view.recordFps if cfg.view.recordFps > 0 else int(round(1.0 / cfg.control.controlDt))
        captureEvery = max(1, int(round(1.0 / (cfg.control.physicsDt * videoFps))))
        cameraKeys = ["front"]
        if cfg.view.overviewEnabled():
            cameraKeys.append("overview")
        return SensorSuiteRecorder(
            scene,
            cfg.layout.resultsDir,
            cameraKeys=tuple(cameraKeys),
            fps=videoFps,
            captureEvery=captureEvery,
            maxFrames=cfg.view.recordMaxFrames,
            depthMax=cfg.view.recordDepthMax,
            lidarRadius=cfg.view.recordLidarRadius,
            lidarSize=cfg.view.recordLidarSize,
            follow=cfg.view.follow,
            followSensor="overview",
            followOffset=cfg.view.followOffset,
            followDamping=cfg.view.followDamping,
            followAimUpDeg=cfg.view.followAimUpDeg,
        )

    def updateViz(self, sliceViz, sliceRecorder, mapViz, mapRecorder, manager, eePos, vizTick,
                  hud=None):
        # Slice dashboard every perception tick (avoidHz); the 3D map view is throttled to
        # every second tick (~5 Hz) since matplotlib 3D costs ~50-100 ms per frame. Both read
        # the manager's unified grid exports, so they are planner-agnostic (kino local grid or
        # grid-A* local grid). `hud` is an optional exploration status block supplied by
        # ExploreEngine; the avoidance engine leaves it unset.
        hasGrid = manager.gridView is not None
        if sliceViz is not None and hasGrid:
            _tSection = _wallClock.perf_counter()
            frame = sliceViz.render(
                manager.gridView, manager.gridRes, manager.gridMin, eePos,
                path=manager.path, visited=manager.visited, goal=manager.goal,
                replanCount=manager.replanCount, lastClearance=manager.lastClearance,
                margin=manager.vizMargin,
                frontiers=getattr(manager, "exploreFrontiers", None),
                viewpoints=getattr(manager, "exploreViewpoints", None),
                hud=hud,
            )
            if frame is not None:
                sliceRecorder.writeFrame(self.cfg.layout.resultPath("esdf_slice.mp4"), frame)
            self.addTimer("sliceViz", _wallClock.perf_counter() - _tSection)
        if mapViz is None or vizTick % 2 != 0:
            return
        _tSection = _wallClock.perf_counter()
        frame = mapViz.render(
            eePos, path=manager.path, goal=manager.goal,
            grid=manager.gridView if hasGrid else None,
            res=manager.gridRes if hasGrid else None,
            gridMin=manager.gridMin if hasGrid else None,
            margin=manager.vizMargin,
            replanCount=manager.replanCount, clearance=manager.lastClearance,
            frontiers=getattr(manager, "exploreFrontiers", None),
            viewpoints=getattr(manager, "exploreViewpoints", None),
            hud=hud,
        )
        mapRecorder.writeFrame(self.cfg.layout.resultPath("map_3d.mp4"), frame)
        self.addTimer("mapViz", _wallClock.perf_counter() - _tSection)

    def addTimer(self, key, seconds):
        self.timers[key] = self.timers.get(key, 0.0) + seconds

    def dumpTimers(self, simTime):
        wall = self.timers.get("loop", 0.0)
        extra = wall - sum(v for k, v in self.timers.items() if k != "loop")
        parts = ["{}={:.1f}s".format(k, self.timers[k])
                 for k in sorted(self.timers, key=lambda kk: -self.timers[kk]) if k != "loop"]
        print("[timing] t={:.1f}s wall={:.0f}s misc={:.1f}s {}".format(
            simTime, wall, extra, " ".join(parts)), flush=True)

    def updatePerception(self, perception, esdf, uam, cfg, simTime=0.0):
        debugEsdf = bool(os.environ.get("AMG_DEBUG_ESDF"))
        basePos, baseQuat = uam.getBasePose()
        t0 = _wallClock.time()
        if cfg.avoidance.useCamera and perception.hasCamera():
            depth = perception.cameraDepth()
            if cfg.avoidance.edgeMaskThreshold is not None:
                depth = esdf.maskDepthEdges(depth, cfg.avoidance.edgeMaskThreshold)
            pos, quatXyzw = perception.cameraWorldPose(basePos, baseQuat)
            quatWxyz = self.xyzwToWxyz(quatXyzw)
            spheres = self.selfMaskSpheres(uam)
            if debugEsdf:
                import torch
                valid = int(np.count_nonzero(np.asarray(depth)))
                masked = esdf.maskSelfSpheres(
                    esdf.prepareDepth(depth), spheres, pos, quatWxyz)
                validAfter = int(torch.count_nonzero(masked).item())
                eePos, _, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)
                probes = np.asarray(eePos, dtype=np.float64)[None, :] + np.array(
                    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
                dProbe, _ = esdf.queryEsdf(probes)
                # Phantom check: ESDF distance in a small lattice around the EE; low values
                # with an empty scene ahead mean self-observation leaks.
                lattice = np.asarray(eePos)[None, :] + 0.5 * np.array(
                    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
                dLat, _ = esdf.queryEsdf(lattice)
                print("[esdfdbg] t_cam pos={} quat={} validPx={} afterMask={} mapMB={:.1f} "
                      "probeDists={} nearEE={:.2f}k={}".format(
                          np.round(pos, 2), np.round(quatXyzw, 3),
                          valid, validAfter, esdf.allocatedBytes() / 1e6,
                          np.round(dProbe, 2), float(dLat.min()), int(np.sum(dLat < 0.45))),
                    flush=True)
            esdf.integrateDepth(depth, pos, quatWxyz, sensor="camera", selfSpheres=spheres)
        tCam = _wallClock.time()
        if cfg.avoidance.useLidar and perception.hasLidar() and perception.lidarProjector is not None:
            pos, quatXyzw = perception.lidarWorldPose(basePos, baseQuat)
            self.lidarVizCenter = np.asarray(pos, dtype=np.float64)
            # The nvblox lidar integration is the pipeline's dominant GPU cost (async, seconds
            # per call on a grown map) and the sensor refreshes at lidar.fps while perception
            # runs at avoidHz: fuse every lidarIntegrateEvery-th tick so each scan is integrated
            # once (see subconfigs). The pose/viz center still update on every tick.
            self.lidarTick = getattr(self, "lidarTick", 0) + 1
            if self.lidarTick % max(1, int(cfg.avoidance.lidarIntegrateEvery)) == 0:
                points = perception.lidarPointsWorld()
                self.lidarPointsCache = points
                quatWxyz = self.xyzwToWxyz(quatXyzw)
                # worldToSensor feeds scipy (xyzw); the wxyz copy is only for EsdfMap.poseMatrix.
                pointsSensor = self.worldToSensor(points, pos, quatXyzw)
                depthImage = perception.lidarProjector.toDepthImage(pointsSensor)
                esdf.integrateDepth(depthImage, pos, quatWxyz, sensor="lidar")
        tLidar = _wallClock.time()
        esdf.update()
        tEsdf = _wallClock.time()
        if self.tsdfProbe is not None:
            self.tsdfProbe.sample(esdf, simTime)
        self.percepCount = getattr(self, "percepCount", 0) + 1
        if self.percepCount % 50 == 0:
            print("[percep] cam={:.3f}s lidar={:.3f}s esdf={:.3f}s".format(
                tCam - t0, tLidar - tCam, tEsdf - tLidar), flush=True)

    def xyzwToWxyz(self, quatXyzw):
        return np.array([quatXyzw[3], quatXyzw[0], quatXyzw[1], quatXyzw[2]])

    def worldToSensor(self, pointsWorld, sensorPos, sensorQuatXyzw):
        from scipy.spatial.transform import Rotation

        pts = np.asarray(pointsWorld, dtype=np.float64).reshape(-1, 3)
        rot = Rotation.from_quat(np.asarray(sensorQuatXyzw, dtype=np.float64)).as_matrix()
        return (pts - np.asarray(sensorPos, dtype=np.float64)) @ rot

    def selfMaskSpheres(self, uam):
        basePos, baseQuat = uam.getBasePose()
        joints = uam.getArmJointPositions()
        return self.bodySpheresWorld(basePos, baseQuat, joints, uam.kin)

    def bodySpheresWorld(self, basePos, baseQuat, jointAngles, kin):
        # World-frame bounding spheres (Nx4: x, y, z, radius) of fuselage, arm links and gripper.
        # The base pose and the FK chain conventions match UamKinematics.forwardKinematics.
        baseRot = kin.quaternionToMatrix(baseQuat)
        q1, q2, q3, q4 = jointAngles
        rotJoint1 = kin.rotationY(q1)
        posLink1 = kin.armBase + kin.link1Offset
        posLink2 = posLink1 + rotJoint1 @ kin.link2Offset
        rotLink2 = rotJoint1 @ kin.rotationX(np.pi / 2.0) @ kin.rotationZ(q2)
        posLink3 = posLink2 + rotLink2 @ kin.link3Offset
        rotLink3 = rotLink2 @ kin.rotationZ(q3)
        posLink4 = posLink3 + rotLink3 @ kin.link4Offset
        rotLink4 = rotLink3 @ kin.rotationX(-q4)

        body = [self.FUSELAGE_SPHERE]
        for angleDeg in (0, 60, 120, 180, 240, 300):
            theta = np.deg2rad(angleDeg)
            body.append((self.ROTOR_RING_RADIUS * -np.sin(theta),
                         self.ROTOR_RING_RADIUS * np.cos(theta),
                         self.ROTOR_DISC_Z, self.ROTOR_SPHERE_RADIUS))
        jointPoints = [np.asarray(kin.armBase, dtype=np.float64), posLink1, posLink2, posLink3, posLink4]
        for idx in range(len(jointPoints) - 1):
            body.extend(self.segmentSpheres(jointPoints[idx], jointPoints[idx + 1], self.ARM_RADIUS))
        for gx, gy, gz, gr in self.GRIPPER_SPHERES:
            center = posLink4 + rotLink4 @ np.array([gx, gy, gz])
            body.append((center[0], center[1], center[2], gr))
        spheres = np.asarray(body, dtype=np.float64)
        spheres[:, :3] = spheres[:, :3] @ baseRot.T + np.asarray(basePos, dtype=np.float64)
        return spheres

    def segmentSpheres(self, start, end, radius):
        # Cover a link segment with overlapping spheres spaced 1.5*radius apart.
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        count = max(1, int(np.ceil(length / (1.5 * radius))))
        return [tuple(start + (end - start) * (i / count)) + (radius,) for i in range(count + 1)]

    def report(self, metrics):
        cfg = self.cfg
        metrics.printSummary()
        npzPath = cfg.layout.resultPath("avoid.npz")
        pngPath = cfg.layout.resultPath("avoid.png")
        metrics.save(npzPath)
        try:
            metrics.plot(pngPath)
        except Exception as exc:
            print("[warn] plotting failed: {}".format(exc))
        print("saved {}".format(npzPath))