import numpy as np

from amg.runtime.engine import AmgEngine
from amg.runtime.isaac_session import IsaacSession
from amg.runtime.process_launcher import ProcessLauncher
from amg.runtime.factory.platformfactory import AmgPlatformFactory


class GraspEngine(AmgEngine):
    # Pick-and-place task. Platform mode "local" (offline allocator replica) or "hil"
    # (live PX4 MAVLink HIL) is chosen entirely by the config.
    def __init__(self, cfg):
        super().__init__(cfg)
        self.backend = None
        self.launcher = None
        self.torn = False

    def execute(self):
        self.launcher = ProcessLauncher(self.cfg)
        self.launcher.start()
        try:
            IsaacSession(self.cfg).run(self.runIsaac)
        finally:
            self.teardown()

    def teardown(self):
        # Idempotent; also invoked from inside the simulation body because Isaac/Kit may
        # terminate the process with os._exit and skip this outer finally.
        if self.torn:
            return
        self.torn = True
        if self.backend is not None:
            AmgPlatformFactory.teardown(self.backend)
            self.backend = None
        if self.launcher is not None:
            self.launcher.stop()
            self.launcher = None

    def runIsaac(self, sim):
        from amg.core.control.mpc.ee_mpc import EeCentricMpc
        from amg.core.planning.vla import OpenPiGraspPolicy, VLAReference
        from amg.isaac.runner import GraspRunner
        from amg.isaac.scene import AmgScene
        from amg.isaac.uam import Uam

        cfg = self.cfg
        try:
            scene = AmgScene(cfg)
            sim.reset()
            scene.reset()
            sim.set_camera_view(list(cfg.view.cameraEye), list(cfg.view.cameraTarget))

            uam = Uam(scene.robot)
            self.backend = AmgPlatformFactory.build(cfg, uam)
            backend = self.backend

            mpc = EeCentricMpc(
                uam.dynamics.totalMass,
                np.diag(uam.dynamics.baseInertia),
                cfg.mpc,
                compileDir=cfg.layout.acadosModelDir("uam_ee_mpc"),
                modelName="uam_ee_mpc",
            )
            runner = GraspRunner(backend, mpc, sim, scene, physicsDt=cfg.control.physicsDt, controlDt=cfg.control.controlDt)
            runner.baseInitZ = cfg.control.baseInitZ
            runner.baseInitXy = list(cfg.control.baseInitXy)
            runner.armInitDeg = list(cfg.control.armInitDeg)

            recorder = self.buildRecorder(sim, scene)
            duration = cfg.control.duration if cfg.control.duration > 0 else None
            policyReferenceFactory = None
            if cfg.vlaUrl is not None:
                def policyReferenceFactory(start):
                    return VLAReference(start, OpenPiGraspPolicy(cfg.vlaUrl),
                                        prompt=cfg.vlaPrompt, asynchronous=cfg.vlaAsync)

            metrics, _ = runner.runEpisode(
                l1Config=cfg.l1,
                duration=duration,
                warmup=cfg.control.warmup,
                name="grasp_vla" if policyReferenceFactory is not None else "grasp_{}".format(cfg.platform.mode),
                randomize=cfg.control.randomize,
                recorder=recorder,
                followCamera=cfg.view.follow,
                camOffset=np.array(cfg.view.camOffset),
                settleTime=cfg.control.settleTime,
                graspOnly=cfg.graspOnly,
                policyReferenceFactory=policyReferenceFactory,
                # Physics occasionally topples or launches the can during the pre-settle. The
                # collection path already rejects those episodes; without the same guard here a
                # bad spawn is scored as a grasp failure and quietly biases the evaluation.
                requireUprightObject=policyReferenceFactory is not None,
            )
            if metrics is None:
                print("[eval] episode rejected before recording: object did not settle upright "
                      "on the tabletop; rerun this scene with another seed.")
                return
            self.report(metrics, scene, backend, recorder)
        finally:
            self.teardown()

    def buildRecorder(self, sim, scene=None):
        from amg.isaac.video import SensorSuiteRecorder, ViewportRecorder

        cfg = self.cfg
        if not cfg.view.record:
            return None
        videoFps = cfg.view.recordFps if cfg.view.recordFps > 0 else int(round(1.0 / cfg.control.controlDt))
        captureEvery = max(1, int(round(1.0 / (cfg.control.physicsDt * videoFps))))
        if cfg.view.recordOnboard and scene is not None:
            cameraKeys = ["front", "wrist"]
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
            )
        recorder = ViewportRecorder(
            sim,
            cfg.layout.resultPath(self.videoName()),
            fps=videoFps,
            captureEvery=captureEvery,
            maxFrames=cfg.view.recordMaxFrames,
        )
        if recorder.resolveVisualizer() is None:
            print("[warn] no capture-capable visualizer active; recording disabled (use livestream or kit visualizer)")
        return recorder

    def videoName(self):
        return "grasp_{}.mp4".format(self.cfg.platform.mode)

    def report(self, metrics, scene, backend, recorder):
        cfg = self.cfg
        metrics.printSummary()
        canFinal, _ = scene.getCanPose()
        bowlFinal, _ = scene.getBowlPose()
        print("final can={} bowl={}".format(np.round(canFinal, 4).tolist(), np.round(bowlFinal, 4).tolist()))
        if backend.lastMotors is not None:
            print("last motors={}".format(np.round(backend.lastMotors, 4).tolist()))
        alloc = getattr(backend, "allocation", None)
        if alloc is not None:
            print("allocation scales={} thrustMax={}".format(np.round(alloc.scales, 4).tolist(), alloc.thrustMax))
        if getattr(backend, "lastWrenchFrd", None) is not None:
            print("last wrenchFrd={}".format(np.round(backend.lastWrenchFrd, 4).tolist()))
        if getattr(backend, "lastSetpoint", None) is not None:
            print("last setpoint ={}".format(np.round(backend.lastSetpoint, 4).tolist()))
        print(
            "motors source: last={} liveCount={}".format(
                backend.lastMotorsSource, backend.liveMotorCount
            )
        )
        transport = getattr(backend, "transport", None)
        if transport is not None:
            print(
                "px4 link: sentSetpoints={} receivedMotorPackets={}".format(
                    getattr(transport, "sentSetpoints", "?"), getattr(transport, "receivedMotorPackets", "?")
                )
            )
        hil = getattr(backend, "hil", None)
        if hil is not None:
            print(
                "HIL: sensors={} gps={} actuators={} armed={} offboard={}".format(
                    hil.sensorCount, hil.gpsCount, hil.actuatorCount, hil.armed, hil.offboardActive
                )
            )
        resultName = "grasp_vla" if cfg.vlaUrl is not None else "pick_place"
        npzPath = cfg.layout.resultPath(resultName + ".npz")
        pngPath = cfg.layout.resultPath(resultName + ".png")
        metrics.save(npzPath)
        try:
            metrics.plot(pngPath)
        except Exception as exc:
            print("[warn] plotting failed: {}".format(exc))
        print("saved {}".format(npzPath))
        if recorder is not None:
            saved = recorder.save()
            if isinstance(saved, (list, tuple)):
                for path in saved:
                    print("saved video {} ({} frames)".format(path, recorder.frameCount()))
            elif saved:
                print("saved video {} ({} frames)".format(saved, recorder.frameCount()))
