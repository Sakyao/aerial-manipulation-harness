import copy
import os

import numpy as np

from amg.isaac.scene_store import SceneStore


class ScenePlan:
    # Sampled scene description. The environment (envUsd) is fixed per run; light, task-object
    # materials/physics and can/bowl poses are resampled per episode. Serializable to/from JSON.
    def __init__(self):
        self.seed = 0

        self.envName = "ground"
        self.envUsd = None
        self.envOffset = [0.0, 0.0, 0.0]
        self.envScale = [1.0, 1.0, 1.0]

        self.lightIntensity = 3000.0
        self.lightColor = [0.75, 0.75, 0.75]
        self.lightDirection = 0.0

        self.tableColor = [0.45, 0.3, 0.2]
        self.canColor = [1.0, 0.6, 0.1]
        self.bowlColor = [0.2, 0.4, 0.8]

        self.staticFriction = 1.0
        self.dynamicFriction = 0.8
        self.restitution = 0.0

        self.canXy = [0.28, -0.05]
        self.bowlXy = [0.28, 0.16]
        self.canYaw = 0.0
        self.bowlYaw = 0.0

    def toDict(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def fromDict(cls, data):
        plan = cls()
        for key, value in data.items():
            setattr(plan, key, value)
        return plan

    def withSeed(self, seed):
        clone = self.fromDict(self.toDict())
        clone.seed = int(seed)
        return clone


class SceneRandomizer:
    # Samples a run plan (environment) and per-episode plans (light, materials, physics, task
    # object poses). The environment is read directly from a USD file/directory configured on
    # EnvironmentParams; when none is set the run is ground-plane only.
    def __init__(self, cfg):
        self.cfg = cfg
        self.baseSeed = int(cfg.seed)

    def deriveSeed(self, episodeIndex):
        return int((self.baseSeed * 1000003 + int(episodeIndex) * 7919) % (2 ** 31 - 1))

    def localRng(self, seed):
        return np.random.RandomState(int(seed) % (2 ** 32 - 1))

    def sampleColor(self, rng, valueRange):
        low, high = float(valueRange[0]), float(valueRange[1])
        return [float(rng.uniform(low, high)) for _ in range(3)]

    def sampleUniform(self, rng, valueRange):
        return float(rng.uniform(float(valueRange[0]), float(valueRange[1])))

    def sampleEnv(self, plan):
        env = self.cfg.environment
        usd = os.environ.get("AMG_ENV_USD") or env.usd
        offset = [float(v) for v in env.offset]
        if usd:
            plan.envName = "usd:{}".format(os.path.basename(usd))
            plan.envUsd = usd
            plan.envOffset = offset
            plan.envScale = [1.0, 1.0, 1.0]
            return
        scenesDir = os.environ.get("AMG_SCENES_DIR") or env.scenesDir
        if scenesDir:
            index = int(os.environ.get("AMG_SCENE_INDEX", "0"))
            path = SceneStore.selectPath(scenesDir, index)
            if path is None:
                raise RuntimeError("No scene USD found in {}".format(scenesDir))
            plan.envName = "scene:{}".format(os.path.basename(path))
            plan.envUsd = path
            plan.envOffset = offset
            plan.envScale = [1.0, 1.0, 1.0]
            return
        plan.envName = "ground"
        plan.envUsd = None

    def sampleLight(self, plan, rng):
        env = self.cfg.environment
        if not env.randomizeLight:
            plan.lightIntensity = float(env.lightIntensityRange[1])
            plan.lightColor = [0.75, 0.75, 0.75]
            return
        plan.lightIntensity = self.sampleUniform(rng, env.lightIntensityRange)
        plan.lightColor = self.sampleColor(rng, env.lightColorRange)
        plan.lightDirection = self.sampleUniform(rng, env.lightDirectionRange)

    def sampleMaterials(self, plan, rng):
        env = self.cfg.environment
        if env.randomizeMaterials:
            plan.tableColor = self.sampleColor(rng, env.tableColorRange)
            plan.canColor = self.sampleColor(rng, env.objectColorRange)
            plan.bowlColor = self.sampleColor(rng, env.objectColorRange)

    def samplePhysics(self, plan, rng):
        env = self.cfg.environment
        if env.randomizePhysics:
            plan.staticFriction = self.sampleUniform(rng, env.frictionRange)
            plan.dynamicFriction = 0.8 * plan.staticFriction
            plan.restitution = self.sampleUniform(rng, env.restitutionRange)

    def sampleObjectPoses(self, plan, rng):
        scene = self.cfg.scene
        if not scene.randomizeObjects:
            return
        plan.canXy = [
            scene.canBaseXy[0] + rng.uniform(-scene.objectXyRange, scene.objectXyRange),
            scene.canBaseXy[1] + rng.uniform(-scene.objectXyRange, scene.objectXyRange),
        ]
        plan.bowlXy = [
            scene.bowlBaseXy[0] + rng.uniform(-scene.objectXyRange, scene.objectXyRange),
            scene.bowlBaseXy[1] + rng.uniform(-scene.objectXyRange, scene.objectXyRange),
        ]
        plan.canYaw = float(rng.uniform(-scene.objectYawRange, scene.objectYawRange))
        plan.bowlYaw = float(rng.uniform(-scene.objectYawRange, scene.objectYawRange))

    def sampleRunPlan(self):
        plan = ScenePlan()
        plan.seed = self.baseSeed
        self.sampleEnv(plan)
        return plan

    def sampleEpisodePlan(self, runPlan, episodeIndex):
        seed = self.deriveSeed(episodeIndex)
        rng = self.localRng(seed)
        plan = runPlan.withSeed(seed)
        self.sampleLight(plan, rng)
        self.sampleMaterials(plan, rng)
        self.samplePhysics(plan, rng)
        self.sampleObjectPoses(plan, rng)
        return plan