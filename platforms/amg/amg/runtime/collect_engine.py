import os

import numpy as np

from amg.runtime.engine import AmgEngine
from amg.runtime.isaac_session import IsaacSession
from amg.runtime.factory.platformfactory import AmgPlatformFactory


class CollectEngine(AmgEngine):
    # Multi-episode data-collection engine. Runs a bucket of episodes for a single environment
    # shell inside one Isaac session, resampling all episode-level dimensions per episode and
    # writing HDF5 + image/lidar sidecars plus a resumable manifest.
    def __init__(self, cfg):
        super().__init__(cfg)
        self.backend = None
        self.torn = False

    def execute(self):
        IsaacSession(self.cfg).run(self.runIsaac)

    def teardown(self):
        if self.torn:
            return
        self.torn = True
        if self.backend is not None:
            AmgPlatformFactory.teardown(self.backend)
            self.backend = None

    def episodeBudget(self):
        override = os.environ.get("AMG_EPISODES")
        if override is not None:
            return int(override)
        return int(self.cfg.collect.episodes)

    def episodeOffset(self):
        return int(os.environ.get("AMG_EPISODE_OFFSET", "0"))

    def runIsaac(self, sim):
        from amg.core.control.mpc.ee_mpc import EeCentricMpc
        from amg.core.data.recorder import TransitionRecorder
        from amg.core.data.writer import EpisodeWriter, ManifestWriter
        from amg.isaac.runner import GraspRunner
        from amg.isaac.scene import AmgScene
        from amg.isaac.uam import Uam

        cfg = self.cfg
        manifest = ManifestWriter(os.path.join(cfg.layout.dataDir, "manifest.jsonl"))
        done = manifest.completedIndices()
        total = self.episodeBudget()
        offset = self.episodeOffset()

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

            duration = cfg.collect.episodeDuration if cfg.collect.episodeDuration > 0 else None
            if duration is None and cfg.control.duration > 0:
                duration = cfg.control.duration

            # Every demonstration has to start from a valid scene: the object resting upright on
            # the tabletop. Physics occasionally topples or launches the can during the settle
            # (6 of 100 episodes in a generalization sweep started with the object already on the
            # floor, and toppling reproduced at 1 in 6 with a raised table). runEpisode rejects
            # those before recording; here we rerun them with a fresh seed so the batch still
            # delivers the requested number of usable demonstrations.
            expectedCanZ = cfg.scene.tableTopZ + cfg.scene.canHalfHeight
            accepted = 0
            maxAttempts = 3 * total + 10 if cfg.vlaTeacher else total
            for episodeIndex in range(offset, offset + maxAttempts):
                if accepted >= total:
                    break
                if episodeIndex in done:
                    print("[collect] skip episode {} (already done)".format(episodeIndex))
                    continue
                plan = scene.randomizer.sampleEpisodePlan(scene.runPlan, episodeIndex)
                writer = EpisodeWriter(cfg.layout.dataDir, episodeIndex)
                writer.setPlan(plan.toDict())
                writer.writePlanFile()
                dataRecorder = TransitionRecorder(cfg, writer)
                print("[collect] episode {} seed={} env={}".format(episodeIndex, plan.seed, plan.envName))
                metrics, _ = runner.runEpisode(
                    l1Config=cfg.l1,
                    duration=duration,
                    warmup=cfg.control.warmup,
                    name="collect_{}".format(episodeIndex),
                    plan=plan,
                    dataRecorder=dataRecorder,
                    settleTime=cfg.control.settleTime,
                    graspOnly=cfg.graspOnly,
                    requireUprightObject=cfg.vlaTeacher,
                    vlaTeacher=cfg.vlaTeacher,
                )
                if metrics is None:
                    # The runner rejected the episode before recording: the object was not
                    # resting upright on the tabletop. Only plan.json exists at this point.
                    print("[collect] reject episode {} (object unsettled, retrying with a new seed)".format(
                        episodeIndex))
                    planFile = os.path.join(writer.dir, "plan.json")
                    if os.path.exists(planFile):
                        os.remove(planFile)
                    if os.path.isdir(writer.dir):
                        os.rmdir(writer.dir)
                    continue
                h5Path = writer.finalize(
                    attrs={"seed": int(plan.seed), "env": plan.envName, "success": bool(metrics.taskSucceeded())}
                )
                if cfg.vlaTeacher:
                    spawnZ = float(metrics.canPositions[0][2]) if metrics.canPositions else float("nan")
                    print("[collect] episode {} object z={:.3f} (expected {:.3f})".format(
                        episodeIndex, spawnZ, expectedCanZ))
                manifest.append(
                    {
                        "episodeIndex": episodeIndex,
                        "seed": int(plan.seed),
                        "env": plan.envName,
                        "frames": dataRecorder.frameCount,
                        "success": bool(metrics.taskSucceeded()),
                        "h5": os.path.relpath(h5Path, cfg.layout.dataDir),
                        **({"prompt": cfg.vlaPrompt} if cfg.vlaPrompt else {}),
                    }
                )
                accepted += 1
                metrics.printSummary()
        finally:
            self.teardown()
