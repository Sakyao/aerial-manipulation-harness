from amg.config.subconfigs import (
    AvoidanceParams,
    CameraParams,
    CollectParams,
    ControlParams,
    EnvironmentParams,
    ExploreParams,
    HardwareParams,
    LidarParams,
    PlatformParams,
    ProcessParams,
    SceneParams,
    SensorParams,
    TrackParams,
    ViewParams,
)
from amg.runtime.layout import DirLayout


class AmgConfig:
    def __init__(self):
        self.engineName = None
        self.referenceName = None
        self.graspOnly = False
        self.vlaTeacher = False
        self.vlaUrl = None
        self.vlaPrompt = None
        self.vlaAsync = False
        self.tags = []
        self.seed = ControlParams.seed

        self.hardware = HardwareParams()
        self.control = ControlParams()
        self.scene = SceneParams()
        self.environment = EnvironmentParams()
        self.track = TrackParams()
        self.view = ViewParams()
        self.platform = PlatformParams()
        self.process = ProcessParams()
        self.sensors = SensorParams()
        self.camera = CameraParams()
        self.lidar = LidarParams()
        self.collect = CollectParams()
        self.avoidance = AvoidanceParams()
        self.explore = ExploreParams()

        self.mpc = None
        self.l1 = None

        self.root = None
        self.cfgname = None
        self.layout = None

    def enrichTags(self, tags):
        self.tags = list(tags or [])
        for tag in self.tags:
            tokens = tag.split("@")
            key = tokens[0]
            value = tokens[1] if len(tokens) > 1 else None
            if key == "livestream":
                self.view.livestream = int(value) if value is not None else 2
            elif key == "record":
                self.view.record = True if value is None else bool(int(value))
            elif key == "viz":
                self.view.visualizer = value.split(",") if value else ["kit"]
            elif key == "device":
                self.control.device = value
            elif key == "randomize":
                self.control.randomize = True
            elif key == "duration":
                self.control.duration = float(value)
            elif key == "seed":
                self.seed = int(value)
            elif key == "rand":
                self.applyRandomizationTags(value)
            elif key == "l1torque":
                if self.l1 is not None:
                    self.l1.enableDroneTorque = True
            elif key == "l1force":
                if self.l1 is not None:
                    self.l1.enableDroneForce = True
            elif key == "nol1":
                if self.l1 is not None:
                    self.l1.enableDrone = False
            elif key == "level":
                from amg.core.control.mpc.ee_mpc import LevelMpcConfig

                self.mpc = LevelMpcConfig()
            elif key == "avoid":
                self.avoidance.enabled = True if value is None else bool(int(value))
                self.applyAvoidanceToMpc()
            elif key == "avoidhz":
                self.avoidance.avoidHz = float(value)
            elif key == "clearance":
                self.avoidance.clearance = float(value)
            elif key == "explore":
                self.explore.enabled = True if value is None else bool(int(value))
            elif key == "detector":
                self.explore.detectorKind = value if value is not None else "yolo"
            elif key == "explorehz":
                self.explore.exploreHz = float(value)
        return self

    def applyAvoidanceToMpc(self):
        if self.mpc is None:
            from amg.core.control.mpc.ee_mpc import MpcConfig

            self.mpc = MpcConfig()
        self.mpc.avoidEnabled = bool(self.avoidance.enabled)
        self.mpc.avoidWeight = float(self.avoidance.softWeight)
        self.mpc.avoidClearance = float(self.avoidance.clearance)
        self.mpc.avoidHardConstraint = bool(self.avoidance.hardConstraint)

    def applyRandomizationTags(self, value):
        # "rand@light,materials,physics,objects" toggles per-episode domain randomization.
        dims = (value or "").split(",")
        if "none" in dims:
            self.environment.randomizeLight = False
            self.environment.randomizeMaterials = False
            self.environment.randomizePhysics = False
            self.scene.randomizeObjects = False
            return
        if "light" in dims:
            self.environment.randomizeLight = True
        if "materials" in dims:
            self.environment.randomizeMaterials = True
        if "physics" in dims:
            self.environment.randomizePhysics = True
        if "objects" in dims:
            self.scene.randomizeObjects = True

    def finalize(self, root, cfgname, tags):
        self.root = root
        self.cfgname = cfgname

        if not isinstance(self.engineName, str) or len(self.engineName) == 0:
            raise ValueError("engineName not set for cfg <{}>".format(cfgname))

        if self.mpc is None:
            from amg.core.control.mpc.ee_mpc import MpcConfig

            self.mpc = MpcConfig()
        if self.l1 is None:
            from amg.core.control.l1 import L1Config

            self.l1 = L1Config()

        self.enrichTags(tags)
        if self.explore.enabled:
            self.avoidance.enabled = True
        if self.explore.device is None:
            self.explore.device = self.control.device
        if self.avoidance.enabled:
            self.applyAvoidanceToMpc()
        if self.view.record or self.view.livestream > 0 or self.view.visualizer:
            self.view.enableCameras = True

        self.seed = self.control.seed if self.seed is None else self.seed
        self.layout = DirLayout(root, cfgname).finalize()
        return self
