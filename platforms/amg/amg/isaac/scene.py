import numpy as np

from amg.isaac.prim_ops import PrimOps
from amg.isaac.scene_randomizer import SceneRandomizer


class AmgScene:
    # InteractiveScene-based scene: optional environment USD + ground + light + robot + task
    # objects (table/can/bowl). The environment is baked once at build (run-level);
    # resetEpisode(plan) applies the per-episode randomisation (light, materials, physics, poses).
    def __init__(self, cfg, withTaskObjects=True, sceneBuilder=None):
        from isaaclab.scene import InteractiveScene

        if sceneBuilder is None:
            from amg.isaac.scene_cfg import SceneCfgBuilder

            sceneBuilder = SceneCfgBuilder()

        self.cfg = cfg
        self.withTaskObjects = withTaskObjects
        self.randomizer = SceneRandomizer(cfg)
        self.runPlan = self.randomizer.sampleRunPlan()
        self.sceneCfg = sceneBuilder.build(cfg, self.runPlan, withTaskObjects=withTaskObjects)
        self.scene = InteractiveScene(self.sceneCfg)
        if self.runPlan.envUsd is not None and not cfg.environment.collisions:
            PrimOps.disableCollisions(cfg.environment.primPath)

        scene = cfg.scene
        self.placeTolerance = scene.placeTolerance
        self.canHomePos = np.array([scene.canBaseXy[0], scene.canBaseXy[1], scene.tableTopZ + scene.canHalfHeight])
        self.bowlHomePos = np.array([scene.bowlBaseXy[0], scene.bowlBaseXy[1], scene.tableTopZ + scene.bowlHalfHeight])
        self.canYaw = 0.0
        self.bowlYaw = 0.0
        self.hasTable = bool(withTaskObjects and cfg.scene.spawnTable)
        self.targetNames = [
            "exploreTarget%d" % index for index in range(len(cfg.scene.exploreTargets))]

    @property
    def robot(self):
        return self.scene["robot"]

    def __getitem__(self, key):
        return self.scene[key]

    def writeData(self):
        self.scene.write_data_to_sim()

    def update(self, dt):
        self.scene.update(dt)

    def reset(self):
        self.scene.reset()

    def resetEpisode(self, plan):
        if self.hasTable:
            self.canHomePos = np.array([plan.canXy[0], plan.canXy[1], self.cfg.scene.tableTopZ + self.cfg.scene.canHalfHeight])
            self.bowlHomePos = np.array([plan.bowlXy[0], plan.bowlXy[1], self.cfg.scene.tableTopZ + self.cfg.scene.bowlHalfHeight])
            self.canYaw = float(plan.canYaw)
            self.bowlYaw = float(plan.bowlYaw)
            self.resetObjects()
        PrimOps.setLight(self.cfg.environment.lightPrimPath, plan.lightIntensity, plan.lightColor, plan.lightDirection)
        if self.hasTable:
            self.applyTaskMaterials(plan)
            self.applyTaskPhysics(plan)

    def resetObjects(self):
        if not self.hasTable:
            return
        self.writePose(self.scene["can"], self.canHomePos, self.canYaw)
        self.writePose(self.scene["bowl"], self.bowlHomePos, self.bowlYaw)

    def applyTaskMaterials(self, plan):
        self.applyColorTo("Table", plan.tableColor)
        self.applyColorTo("Can", plan.canColor)
        self.applyColorTo("Bowl", plan.bowlColor)

    def applyColorTo(self, name, color):
        prims = PrimOps.prims("{{ENV_REGEX_NS}}/{}".format(name))
        if prims:
            PrimOps.setVisualColor(prims[0], color)

    def applyTaskPhysics(self, plan):
        for name in ("Table", "Can", "Bowl"):
            prims = PrimOps.prims("{{ENV_REGEX_NS}}/{}".format(name))
            if prims:
                PrimOps.setPhysicsMaterial(prims[0], plan.staticFriction, plan.dynamicFriction, plan.restitution)

    def writePose(self, obj, pos, yaw=0.0):
        import torch

        pose = torch.zeros(1, 7, device=obj.device)
        pose[0, :3] = torch.tensor(pos, dtype=torch.float32, device=obj.device)
        pose[0, 5] = float(np.sin(0.5 * yaw))
        pose[0, 6] = float(np.cos(0.5 * yaw))
        obj.write_root_pose_to_sim_index(root_pose=pose)
        obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=obj.device))
        obj.update(0.0)

    def poseOf(self, name):
        obj = self.scene[name]
        pos = obj.data.root_pos_w[0].cpu().numpy()
        quatXyzw = obj.data.root_quat_w[0].cpu().numpy()
        quat = np.array([quatXyzw[3], quatXyzw[0], quatXyzw[1], quatXyzw[2]])
        return pos, quat

    def getCanPose(self):
        if not self.hasTable:
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        return self.poseOf("can")

    def getBowlPose(self):
        if not self.hasTable:
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        return self.poseOf("bowl")

    def getExploreTargets(self):
        # Rigid targets settle under gravity after spawn; report the simulated root poses so
        # evaluation and the debug detector see the actual position rather than the spawn z.
        targets = []
        for index, target in enumerate(self.cfg.scene.exploreTargets):
            fallback = np.array([target[0], target[1], target[2]], dtype=np.float64)
            name = self.targetNames[index]
            try:
                obj = self.scene[name]
                position = obj.data.root_pos_w[0].cpu().numpy().astype(np.float64)
                if np.all(np.isfinite(position)):
                    targets.append(position)
                else:
                    targets.append(fallback)
            except Exception:
                targets.append(fallback)
        return targets
