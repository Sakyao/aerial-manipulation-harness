import numpy as np

from amg.runtime.engine import AmgEngine
from amg.runtime.isaac_session import IsaacSession
from amg.runtime.factory.referencefactory import AmgReferenceFactory


class TrackEngine(AmgEngine):
    # End-effector trajectory tracking (hover / ellipse / figure8) with the whole-body MPC
    # and L1, driven directly against the Isaac plant (no PX4 allocation).
    def execute(self):
        IsaacSession(self.cfg).run(self.runIsaac)

    def runIsaac(self, sim):
        from amg.core.control.l1 import L1Adaptive
        from amg.core.control.loop import EeTrackingController
        from amg.core.control.mpc.ee_mpc import EeCentricMpc
        from amg.core.metrics.tracking import TrackingMetrics
        from amg.isaac.scene import AmgScene
        from amg.isaac.uam import Uam

        cfg = self.cfg
        scene = AmgScene(cfg, withTaskObjects=False)
        sim.reset()
        scene.reset()
        sim.set_camera_view(list(cfg.view.cameraEye), list(cfg.view.cameraTarget))

        uam = Uam(scene.robot)
        mpc = EeCentricMpc(
            uam.dynamics.totalMass,
            np.diag(uam.dynamics.baseInertia),
            cfg.mpc,
            compileDir=cfg.layout.acadosModelDir("uam_ee_mpc"),
            modelName="uam_ee_mpc",
        )
        l1 = L1Adaptive(
            uam.dynamics.totalMass,
            np.diag(uam.dynamics.baseInertia),
            cfg.control.controlDt,
            numJoints=4,
            cfg=cfg.l1,
        )
        reference = AmgReferenceFactory.buildTrack(cfg)
        controller = EeTrackingController(uam, mpc, l1, reference, controlDt=cfg.control.controlDt)

        decimation = max(1, round(cfg.control.controlDt / cfg.control.physicsDt))
        controlDt = cfg.control.controlDt
        physicsDt = cfg.control.physicsDt
        duration = cfg.control.duration

        for _ in range(cfg.control.warmup):
            controller.step(0.0)
        controller.l1.reset()

        metrics = TrackingMetrics(cfg.referenceName or "track")
        recorder = self.buildRecorder(sim)
        camOffset = np.array(cfg.view.camOffset)
        print("=" * 70)
        print(
            "track pattern={} duration={} physicsDt={} controlDt={} decimation={}".format(
                cfg.referenceName, duration, physicsDt, controlDt, decimation
            )
        )

        time = 0.0
        controlCounter = decimation
        try:
            while sim.is_running() and (duration <= 0.0 or time < duration):
                if controlCounter >= decimation:
                    controller.step(time)
                    controlCounter = 0
                    eePos, eeQuat, _ = uam.getEEPose(toolOffset=uam.kin.toolOffset)
                    refPos, refQuat = reference.at(time)
                    basePos, baseQuat = uam.getBasePose()
                    baseEuler = uam.kin.eulerZyxFromQuaternion(baseQuat)
                    metrics.addSample(time, refPos, refQuat, eePos, eeQuat, baseEuler=baseEuler)
                    if cfg.view.follow:
                        sim.set_camera_view(basePos + camOffset, basePos)
                    if recorder is not None:
                        recorder.capture()
                controller.holdCommand()
                scene.writeData()
                sim.step()
                scene.update(sim.get_physics_dt())
                time += physicsDt
                controlCounter += 1
        except KeyboardInterrupt:
            print("[info] interrupted, saving partial results")

        self.report(metrics, recorder)

    def buildRecorder(self, sim):
        from amg.isaac.video import ViewportRecorder

        cfg = self.cfg
        if not cfg.view.record:
            return None
        videoFps = cfg.view.recordFps if cfg.view.recordFps > 0 else int(round(1.0 / cfg.control.controlDt))
        recorder = ViewportRecorder(
            sim,
            cfg.layout.resultPath(self.videoName()),
            fps=videoFps,
            maxFrames=cfg.view.recordMaxFrames,
        )
        if recorder.resolveVisualizer() is None:
            print("[warn] no capture-capable visualizer active; recording disabled (use livestream or kit visualizer)")
        return recorder

    def videoName(self):
        return "track_{}.mp4".format(self.cfg.referenceName)

    def report(self, metrics, recorder):
        cfg = self.cfg
        metrics.printSummary()
        npzPath = cfg.layout.resultPath("track_{}.npz".format(cfg.referenceName))
        pngPath = cfg.layout.resultPath("track_{}.png".format(cfg.referenceName))
        metrics.save(npzPath)
        try:
            metrics.plot(pngPath)
        except Exception as exc:
            print("[warn] plotting failed: {}".format(exc))
        print("saved {}".format(npzPath))
        if recorder is not None:
            path = recorder.save()
            if path:
                print("saved video {} ({} frames)".format(path, recorder.frameCount()))