import copy


class HardwareParams:
    # Runtime arm drive damping; default matches the converted AMG asset setup.
    armDamping = 5.0
    # Placeholder CMU tilted-hexarotor geometry (matches PX4 airframe 10046 conventions).
    mass = 6.0
    inertia = [0.20, 0.20, 0.30]
    thrustMax = 40.0
    rotorPositions = [
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.866025, -0.5, 0.0],
        [-0.866025, 0.5, 0.0],
        [0.866025, 0.5, 0.0],
        [-0.866025, -0.5, 0.0],
    ]
    rotorAxes = [
        [0.5, 0.0, -0.866025],
        [0.5, 0.0, -0.866025],
        [-0.25, -0.4330125, -0.866025],
        [-0.25, -0.4330125, -0.866025],
        [-0.25, 0.4330125, -0.866025],
        [-0.25, 0.4330125, -0.866025],
    ]
    rotorCt = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    rotorKm = [-0.05, 0.05, -0.05, 0.05, 0.05, -0.05]

    def build(self):
        from amg.core.model.hardware import HardwareConfig

        return HardwareConfig(
            self.mass,
            self.inertia,
            self.thrustMax,
            self.rotorPositions,
            self.rotorAxes,
            self.rotorCt,
            self.rotorKm,
        )


class ControlParams:
    physicsDt = 0.004
    controlDt = 0.02
    startupSettle = 0.0
    warmup = 80
    settleTime = 1.5
    device = "cuda:0"
    duration = 0.0
    randomize = False
    seed = 859
    armInitDeg = [30.0, 32.0, 0.0, 0.0]
    baseInitZ = 1.1
    baseInitXy = [0.0, 0.0]


class SceneParams:
    # Task objects (table + can + bowl) geometry and per-episode pose randomization.
    spawnTable = True
    # Keep task objects while using a support table supplied by an environment USD.
    spawnTaskTable = True
    externalTaskPaths = None
    externalTaskQuaternions = None
    initializeRobotAtControlPose = False
    excludeRobotScenery = False
    tableTopZ = 1.25
    tableSize = (0.36, 0.36, 0.04)
    canMass = 0.8
    bowlMass = 0.5
    canHalfHeight = 0.04
    bowlHalfHeight = 0.038
    canBaseXy = (0.28, -0.05)
    bowlBaseXy = (0.28, 0.16)
    placeTolerance = 0.07
    canApprox = "convexHull"
    bowlApprox = "convexHull"

    randomizeObjects = True
    objectXyRange = 0.05
    objectYawRange = 0.0

    # Extra static obstacle boxes for avoid demos: (sizeX, sizeY, sizeZ, posX, posY, posZ,
    # r, g, b) in world frame. Spawned with collision so both physics and the depth camera
    # (and hence the ESDF) see them.
    avoidObstacles = ()

    # Exploration targets: (posX, posY, posZ, yaw) in world frame. Each entry spawns the
    # configured NVIDIA USD asset as a dynamic rigid body, so it settles onto a target
    # table/shelf under gravity instead of floating. Poses are only used as the spawn
    # state and debug ground truth; the exploration planner never consumes them.
    exploreTargets = ()
    exploreTargetAsset = "assets/targets/wooden_crate_target.usd"
    exploreTargetScale = 0.55
    exploreTargetMass = 12.0

    # Low static target shelves used only when a scenario needs guaranteed support in open
    # floor space. The builder generates crate targets on top at a camera-friendly height.
    exploreTargetStands = ()
    exploreTargetCrateOffsets = (-0.36, 0.36)
    exploreTargetStandHeight = 1.48
    exploreTargetStandTopSize = (1.20, 1.40, 0.08)
    exploreTargetStandLegSize = (0.07, 0.07, 1.44)


class EnvironmentParams:
    # Environment loaded directly from a USD file. `usd` points at a single scene; `scenesDir`
    # points at a directory of scene_XXXX.usd files (one per run/bucket). `offset` shifts the
    # shell so a clear tile lands on the workspace. When neither is set the run is ground-plane
    # only. `collisions` keeps the shell physical; when False it becomes a visual-only backdrop.
    primPath = "/World/Environment"
    usd = None
    scenesDir = None
    offset = [0.0, 0.0, 0.0]
    collisions = True

    groundPlane = True
    groundColor = [0.35, 0.35, 0.35]
    groundFriction = 1.0

    randomizeLight = True
    lightPrimPath = "/World/Light"
    lightIntensityRange = [1200.0, 4000.0]
    lightColorRange = [0.6, 1.0]
    lightDirectionRange = [0.0, 6.283185307179586]

    randomizeMaterials = True
    objectColorRange = [0.2, 1.0]
    tableColorRange = [0.2, 0.8]

    randomizePhysics = True
    frictionRange = [0.4, 1.2]
    restitutionRange = [0.0, 0.2]


class TrackParams:
    # Hover/ellipse/figure8 end-effector references (world frame).
    center = [0.0, 0.0, 1.3]
    radius = 0.15
    period = 6.0


class ViewParams:
    visualizer = []
    livestream = 0
    headless = True
    overview = False
    overviewWidth = 1280
    overviewHeight = 720
    overviewFocalLength = 24.0
    enableCameras = False
    record = False
    recordFps = 0
    recordMaxFrames = 200000
    recordSensor = ""
    recordOnboard = False
    recordDepthMax = 5.0
    recordLidarRadius = 8.0
    recordLidarSize = 480
    follow = False
    followOffset = [-1.5, 0.0, 0.75]
    # Raise the follow camera's aim above the drone by tan(followAimUpDeg) x horizontal
    # offset distance (i.e. pitch the view up by this many degrees).
    followAimUpDeg = 0.0
    followDamping = 0.06
    camOffset = [1.2, 1.2, 0.6]
    cameraEye = [2.5, 0.0, 1.2]
    cameraTarget = [0.0, 0.0, 1.2]

    def overviewEnabled(self):
        return bool(self.overview or self.recordSensor == "overview")


class PlatformParams:
    # "local": offline control-allocation replica (no PX4). "hil": live PX4 MAVLink HIL.
    mode = "local"
    reversible = True
    udpHost = "127.0.0.1"
    setpointPort = 45670
    motorPort = 45671
    motorTimeout = 0.01

    px4BuildDir = "/sandbox/ame/workspace/drone/playground/PX4-Autopilot/build/px4_sitl_default"
    airframe = "gazebo-classic_hexa_tilt"
    hilPort = 4560
    gcsPort = 14550
    originLat = 0.0
    originLon = 0.0
    originAlt = 488.0
    armDelay = 3.0
    autolaunch = True


class ProcessParams:
    # External processes the engine launches for the HIL pipeline. Disabled for "local".
    launchAgent = False
    launchBridge = False

    ros2Setup = "/opt/ros/humble/setup.bash"
    ros2Src = None
    ros2Install = None
    agentExecutable = "MicroXRCEAgent"
    agentArgs = ["udp4", "-p", "8888"]
    bridgeExecutable = "px4_alloc_bridge"
    bridgePackage = "am_bridge"
    agentLogName = "microxrce_agent.log"
    bridgeLogName = "alloc_bridge.log"
    bridgeSetpointPort = 45670
    bridgeRecvHost = "127.0.0.1"
    bridgePublishRate = 100.0

    # Stale processes from a previous aborted run are killed before starting a new one.
    stalePatterns = [
        "MicroXRCEAgent",
        "px4_alloc_bridge",
        "px4_sitl_default/bin/px4",
    ]


class CameraParams:
    # Two RGB-D cameras: a forward-looking one on the base and a wrist one at the EE tool.
    frontRgbWidth = 640
    frontRgbHeight = 480
    wristRgbWidth = 320
    wristRgbHeight = 240
    fps = 10.0
    jpegQuality = 90

    frontParentPath = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
    wristParentPath = "{ENV_REGEX_NS}/Robot/Geometry/base_link/arm_base_link/manipulation_link1_pitch_link/manipulation_link2_pitch_link/manipulation_link3_pitch_link/manipulation_link4_roll_link/ee/ee_tool"
    # Front camera sits in the gap between the two front rotor arms (rotor plane z=-0.058), just
    # under the forward arm section (link3 runs at z=0.124), looking level ahead: the workspace of
    # this UAM is at arm/table height above the nose, so a level view sees both the scene and the
    # descending gripper. Wrist camera sits behind and above the gripper in the ee_tool frame
    # (ee_tool = ee = gripper_base frame; fingers extend +X and open along +/-Z), looking at the
    # grasp point between the fingers with ee+Y (world up when level) as image up.
    # Rotations are (x, y, z, w) in the OffsetCfg "world" convention: camera +X = view direction,
    # +Z = image up, expressed in the parent link frame. wristRot aims from wristOffset at the
    # grasp point (0.12, -0.005, 0).
    frontOffset = [0.16, 0.0, 0.10]
    wristOffset = [-0.12, 0.075, 0.0]
    frontRot = (0.0, 0.0, 0.0, 1.0)
    wristRot = (-0.697976, 0.113266, -0.113266, 0.697976)
    frontFocalLength = 24.0
    wristFocalLength = 18.0
    aperture = 20.955


class LidarParams:
    # 3D spinning LiDAR modelled on the Livox Mid-360 pattern (RayCaster based).
    # Cost scales with the number of rays per scan, i.e. channels * (360 / horizontalRes),
    # times the scans per second (fps). Keep all three small for fast runs.
    channels = 32
    verticalFovRange = [-7.0, 52.0]
    horizontalFovRange = [-180.0, 180.0]
    horizontalRes = 1.0
    # Ray travel limit: rays that hit nothing within this range are dropped. Lower it to shrink
    # each ray's scene query and to keep far geometry out of the point cloud.
    maxDistance = 40.0
    fps = 10.0
    parentPath = "{ENV_REGEX_NS}/Robot/Geometry/base_link"
    offset = [0.0, 0.0, 0.05]

    # Quick presets: low-load defaults for fast iteration, higher fidelity for final demos.
    def applyPreset(self, name):
        presets = {
            "fast": {"channels": 8, "horizontalRes": 6.0, "maxDistance": 8.0, "fps": 2.0},
            "balanced": {"channels": 16, "horizontalRes": 2.0, "maxDistance": 12.0, "fps": 5.0},
            "high": {"channels": 32, "horizontalRes": 1.0, "maxDistance": 40.0, "fps": 10.0},
        }
        values = presets.get(name)
        if values is None:
            raise ValueError("Unknown lidar preset: {} (expected one of {})".format(name, sorted(presets)))
        for key, value in values.items():
            setattr(self, key, value)
        return self


class CollectParams:
    # Data-collection budget: episodes per run and the per-episode duration (0 = task default).
    episodes = 5
    episodeDuration = 0.0
    recordImages = False
    recordLidar = False


class AvoidanceParams:
    # nvblox ESDF + local planner obstacle avoidance. When enabled, the perception/planning step
    # runs at avoidHz and the MPC receives ESDF clearance terms; the reference is replaced by
    # the A* path. All geometry lives in the gravity-aligned base-local frame.
    enabled = False
    avoidHz = 10.0
    goal = None
    voxelSize = 0.05
    maxEsdfDistance = 2.5
    maxIntegrationDistanceCamera = 5.0
    # nvblox integrates every block inside the sensor's view volume on each frame, so the
    # lidar cost grows with r^3. The previous 10 m panoramic ball filled the GPU queue with
    # ~5 s of async work per frame (measured 2026-10-16: 4096 -> 65536 block hash growth and
    # a 90-100x realtime slowdown), while the ESDF is never queried beyond maxEsdfDistance.
    # 3 m keeps all useful clearance information at ~3% of the block count.
    maxIntegrationDistanceLidar = 3.0
    # Integrate the lidar on every N-th avoidance tick: the sensor refreshes at lidar.fps
    # (5 Hz) while perception runs at avoidHz (10 Hz), so with 1 the same scan is fused twice.
    lidarIntegrateEvery = 2
    truncationDistanceVox = 4.0
    # --- Fusion hardening knobs (erosion experiments; see avoid.md) ---
    # Match the LiDAR sensor grid to the real beam envelope [-7, +52] deg instead of the
    # symmetric +/-52 envelope: every beam then maps 1:1 onto its grid row (zero
    # quantization error, no pixel collisions). Needs the nvblox_torch
    # Sensor.from_lidar_asymmetric binding. Default ON (promoted 2026-10-17 after the
    # long-range A/B); AMG_AVOID_LIDAR_SYM restores the legacy symmetric envelope.
    lidarAsymmetric = True
    # nvblox projective weighting mode name (None keeps the upstream kInverseSquareWeight
    # default). "kInverseSquareTsdfDistancePenalty" downweights free-space carving votes
    # to 10% of the in-truncation-band votes, so a surface survives isolated see-through
    # measurements (this is the built-in asymmetric-update switch).
    lidarWeightingMode = None
    # TSDF max fusion weight (upstream default 5.0). Higher keeps occupancy memory longer:
    # a surface needs proportionally more contradicting votes before it flips.
    maxWeight = 5.0
    # Zero out camera depth pixels on discontinuities sharper than this many meters (kills
    # the mixed-pixel free-space carving that eats thin structures' silhouettes). The pixel
    # is zeroed rather than masked: nvblox's mask_frame path STILL clears free space along
    # masked pixels' rays (see UpdateTsdfVoxelFunctor::is_active), so only depth==0
    # suppresses a pixel completely. None disables the filter.
    edgeMaskThreshold = None
    # Blade-level clearance: the MPC term applies to the base CENTRE and EE points, and the
    # rotor sweep reaches ~0.5 m beyond the base centre (arm ~0.35 m + disc r=0.15 m), so
    # 0.35 m let the blades graze obstacles on close passes (observed 2026-10-15: EE passed
    # 0.154 m from a box face). 0.55 keeps the blade sweep clear.
    clearance = 0.55
    astarResolution = 0.10
    # Kept >= clearance + 0.1 so an A*-legal path also satisfies the MPC clearance term.
    astarMargin = 0.65
    replanCollisionMargin = 0.45
    # Collision-triggered replan rate limit and hysteresis re-arm band (seconds / metres).
    # Also the minimum spacing between distance-triggered kinodynamic replans.
    minReplanInterval = 0.3
    replanHysteresis = 0.1
    # Replan anchor lookahead on the current reference (seconds); anchoring A* at the measured
    # EE pose instead ratchets steady-state tracking bias into the reference (see avoidance.py).
    # Keep 0: immediate reference replacement makes a nonzero lookahead compound into overspeed.
    replanLookahead = 0.0
    clearanceBand = 1.5
    pathSpeed = 0.5
    goalTolerance = 0.15
    useLidar = True
    useCamera = True
    softWeight = 20.0
    # Hard clearance constraint is a QP constraint; off by default (see MpcConfig note).
    hardConstraint = False
    # B-spline backend smoothing of the A* path (see
    # planners/fastplanner/bspline.py). None keeps
    # the smoother repulsion band aligned with clearance.
    smoothEnabled = True
    bsplineSafeDist = None
    bsplineMaxVel = 1.0
    bsplineMaxAcc = 1.5
    # Event-triggered safety monitor (Fast-Planner kino_replan_fsm style): each perception
    # tick forward-checks the reference path against the ESDF over
    # [now + safetySkipTime, now + safetyHorizonTime] (the committed stretch is skipped so
    # a reference that legitimately skims an obstacle is not re-triggered forever); a
    # predicted collision (min distance < safetyMargin) forces an immediate replan, slowed
    # to slowFactor so the escape is flown gently. slowClearance equals safetyMargin on
    # purpose: the kino escape ramp (rampAcc) is what pulls the replanned trajectory away
    # from the obstacle, so the slowdown does not accumulate into a crawl.
    safetyEnabled = True
    safetyHorizonTime = 2.5
    safetySkipTime = 0.3
    safetyMargin = 0.15
    slowClearance = 0.15
    slowFactor = 0.3
    # One-shot re-anchor threshold for safety-event replans (see AvoidanceManager.replanKino).
    reanchorDistance = 0.6

    # --- Planner module (core/planning/planners/{fastplanner,egoplanner}) ---
    # "fastplanner" runs the Fast-Planner kinodynamic A* with a time-parameterised B-spline
    # reference; "egoplanner" runs the EGO-Planner occupancy A* + projection-cost B-spline;
    # "grid" keeps the legacy grid A* + path-speed reference. "kino" is accepted as an
    # alias of "fastplanner".
    plannerKind = "egoplanner"
    # Fast-Planner's 3.0/2.0 exceed what the whole-body MPC tracks: measured MINSTEP
    # crashes and 10-14 m excursions with a 3 m/s reference, and 1.5/1.5 still tripped
    # MINSTEP on the deceleration tail of goal shots (plan4 Wave 3). 1.2/0.8 keeps the
    # reference inside the whole-body tracking envelope.
    kinoMaxVel = 1.2
    kinoMaxAcc = 0.8
    kinoMaxTau = 0.6
    kinoInitMaxTau = 0.8
    kinoHorizon = 7.0
    kinoWTime = 10.0
    kinoLambdaHeu = 5.0
    # Acceleration levels per axis: 2 -> 125 inputs (Fast-Planner), 1 -> 27 (cost cut).
    kinoAxisSteps = 2
    kinoCheckNum = 5
    kinoAllocateNum = 20000
    kinoMaxSearchTime = 0.05
    kinoResolution = 0.15
    # Collision-check margin for the search; None follows astarMargin. Raised above the
    # legacy 0.65 so a replanned trajectory keeps extra clearance from obstacles that the
    # map only revealed while the vehicle was already flying the previous plan (the
    # tracking error at cruise is 0.15-0.3 m, so 0.75 leaves a real safety band).
    kinoMargin = 1.0
    kinoShotEnabled = True
    # Conservative vertical guard in the local planning grid: unobserved space above an
    # observed structure is treated as blocked (see KinoAstarConfig.topGuard), so the
    # planner will not overfly a column whose top has not been observed yet. Default ON
    # (promoted 2026-10-17: 2/2 clean detours vs 2/2 collisions while gated);
    # AMG_AVOID_NOTOPGUARD restores the optimistic behaviour for A/B runs.
    kinoTopGuard = True
    kinoFloorGuardZ = 1.0
    # Local ESDF prefetch box: xy half-span = horizon + padding, fixed z half-span.
    kinoGridResolution = 0.15
    kinoGridPadding = 1.5
    # z half-span of the prefetched grid; also bounds how high a detour may climb (the
    # warehouse ceiling trusses sit close above the rack tops, and an optimistic climb
    # into them produced a burst of NO_PATH replans).
    kinoGridHalfHeight = 3.0
    kinoGridMaxPoints = 300000
    kinoGridFetchChunk = 200000
    # Query inflation for the local grid sampling (Conservative widening of thin
    # obstacle features; adds ~this much on top of kinoMargin).
    kinoGridInflation = 0.2
    # Replan from the current reference velocity (off: start from rest, conservative).
    # Replan from the current reference velocity. Starting from rest made the reference
    # speed sawtooth at every replan (accelerate from 0 each time) and the whole-body
    # MPC repeatedly tripped into ACADOS_MINSTEP on the resulting profiles (measured in
    # Isaac; keep this on).
    kinoVelocityContinuity = True
    # B-spline sampling distance; the feasibility limits follow kinoMaxVel/kinoMaxAcc.
    ctrlPointSpacing = 0.5
    wSmooth = 1.0
    wDist = 10.0
    wFeas = 1.0
    optMaxIter = 30
    optMaxFun = 60
    optTimeBudget = 0.008
    reallocIterations = 3
    reallocRatioCap = 1.1
    # Replan triggers (kino mode): distance travelled since the last anchor, remaining
    # trajectory time, fallback period. Perception/safety stay at avoidHz.
    replanDistance = 1.5
    replanHoldTime = 0.5
    replanFallbackPeriod = 1.0
    # Nose-heading lookahead (seconds) and the safety forward-check range cap (metres).
    yawLookahead = 2.0
    safetyHorizonRange = 6.0
    # Yaw the reference toward the flight direction. The EE reference for a level base at
    # yaw phi is Rz(phi) * nominalQuat: the EE frame differs from the base frame by
    # ~nominalQuat (a 90 deg roll, not a yaw -- see UamKinematics.forwardKinematics), so a
    # bare Rz(phi) demands a physically impossible attitude. pathYawBlend low-passes the
    # yaw across replans so the reference orientation cannot jump.
    facePathDirection = True
    pathYawBlend = 0.3
    pathYawRateLimit = 0.0
    # Grid fallback only: waypoint cap for the simplified A* path.
    maxPathWaypoints = 40

    # --- EGO-Planner front end (core/planning/planners/egoplanner) ---
    # Values follow ego-planner-swarm's launch file, mapped onto the amg ESDF semantics and
    # the whole-body MPC tracking envelope (maxVel/maxAcc match the kinodynamic planner).
    egoMaxVel = 1.2
    egoMaxAcc = 0.8
    egoResolution = 0.15
    # A voxel is blocked when its ESDF distance is at or below egoInflation. The EGO
    # projection clearance adds egoDist0 on top, so inflation + dist0 ≈ kinoMargin.
    egoInflation = 0.9
    egoDist0 = 0.2
    egoCtrlPointSpacing = 0.4
    egoMinCtrlPoints = 7
    egoHorizon = 7.0
    egoGridPadding = 1.5
    egoGridHalfHeight = 3.0
    egoGridMaxPoints = 300000
    egoGridFetchChunk = 200000
    egoGridInflation = 0.2
    egoMaxSearchTime = 0.15
    egoTargetHorizon = 4.0
    egoGlobalResolution = 0.5
    egoGlobalPadding = 1.5
    egoGlobalMaxPoints = 200000
    egoGlobalReplanPeriod = 30.0
    egoFloorGuardZ = 1.0
    egoTsScale = 1.0
    egoMaxIter = 100
    egoMaxFun = 2000
    egoLambdaSmooth = 1.0
    egoLambdaCollision = 0.5
    egoLambdaFeasibility = 0.1
    egoTerminalWeight = 0.5
    egoFeasibilityTolerance = 0.05
    egoOptimizeBound = 10.0
    egoRestartMax = 3
    egoMaxStretch = 3.0
    egoRefineEnabled = True
    egoRefineIterations = 200
    egoUnobservedValue = 1.1
    egoTopGuard = True


class ExploreParams:
    # Autonomous exploration on top of the avoidance stack: frontier extraction from the
    # nvblox TSDF, viewpoint/tour selection, and optional target detection. The warehouse
    # default is pure FUEL exploration with detectorKind="none".
    enabled = False
    exploreHz = 2.0
    minPlanInterval = 0.5
    replanPeriod = 1.5
    boxMin = [-18.0, -18.0, 1.0]
    boxMax = [-2.0, 2.0, 4.0]
    resolution = 0.2
    updateRadius = 8.0
    clusterMin = 8
    clusterSizeXy = 2.0
    clusterSizeZ = 1.0
    viewpointRadiusMin = 1.0
    viewpointRadiusMax = 3.0
    viewpointRadiusCount = 3
    viewpointAngleStepDeg = 30.0
    viewpointMinClearance = 1.0
    viewpointBoxMargin = 0.0
    viewpointMinVisibNum = 5
    viewpointMinDistance = 1.5
    viewpointTopNum = 3
    viewpointMinZ = 0.0
    viewpointMaxZ = 10.0
    viewpointFovDeg = 0.0
    viewpointFovMaxRange = 0.0
    viewpointYawStepDeg = 15.0
    viewpointYawRangeDeg = 90.0
    viewpointYawDeviationWeight = 0.0
    viewpointDownsampleStep = 2
    viewpointMinCandidateDist = 1.0
    viewpointMinUnknownClearance = 0.0
    viewpointTolerance = 0.5
    minViewFinishFraction = 0.2
    pathClearance = 0.9
    recoveryEnabled = True
    scanEnabled = False
    scanTime = 4.0
    scanRangeDeg = 180.0
    headingPlanner = None
    headingSegmentCount = 12
    headingYawStepDeg = 15.0
    headingYawRangeDeg = 60.0
    headingMaxYawRateDeg = 60.0
    headingRateWeight = 0.05
    headingFrontierMaxCells = 160
    headingFovMaxRange = 6.0
    refinedTopK = 7
    refinedRadius = 5.0
    viewpointMaxDecay = 0.8
    autoTrigger = True
    targetPolicy = "first"
    holdAfterDone = 5.0
    stopAfterFound = 5.0
    farGoalDistance = 5.0
    intermediateDistance = 4.0
    nearGoalDistance = 1.5
    targetMinZ = 1.60
    targetMaxZ = 1.95

    # Target detection. YOLO-World is the only runtime detector; "groundtruth"/"none" are
    # debug switches. Weights are shared run-level data so every scenario reuses one model.
    detectorKind = "yolo"
    device = None
    textQueries = ["wooden crate", "wooden shipping box"]
    yoloWeights = "/z5s/drone/data/downloads/yoloworld/yolov8s-worldv2.pt"
    detConfidence = 0.03
    detectionEvery = 1
    maxDetectionRange = 6.0
    detectionBorderMargin = 0.0
    targetYoloConfThreshold = 0.30
    targetConfirmHits = 3
    targetConfirmWindow = 1.5
    targetConfirmRange = 5.5
    targetConfirmSpread = 0.55
    targetDedupRadius = 0.45
    targetCandidateTimeout = 10.0
    targetSize = 0.55
    # Generic YOLO depth/projection gate (not colour-specific): reject detections whose
    # pixel footprint is inconsistent with a targetSize object at the measured depth.
    targetSizeFilter = True
    targetSizeMinRatio = 0.45
    targetSizeMaxRatio = 1.60
    targetAspectMin = 0.55
    targetAspectMax = 1.80
    snapshotEnabled = True
    rosEvents = False

    # Exploration flies with the arm in the normal cruise posture (the whole-body MPC
    # reference contract); a mismatch with the spawn posture would push the arm during flight.
    stowedArmDeg = [30.0, 32.0, 0.0, 0.0]


class SensorParams:
    # Sensor synthesis for the HIL bridge (mirrors configs/sensors.yaml).
    imu = {
        "update_rate": 250.0,
        "gyroscope": {"noise_density": 0.0003393695767766752, "random_walk": 3.878509448876288e-05, "bias_correlation_time": 1000.0},
        "accelerometer": {"noise_density": 0.004, "random_walk": 0.006, "bias_correlation_time": 300.0},
    }
    barometer = {
        "update_rate": 250.0,
        "origin_alt": 488.0,
        "temperature_msl": 288.15,
        "pressure_msl": 101325.0,
        "lapse_rate": 0.0065,
        "air_density_msl": 1.225,
        "absolute_zero": -273.15,
        "drift_pa_per_sec": 0.0,
    }
    magnetometer = {"update_rate": 250.0, "noise_density": 0.0004, "random_walk": 6.4e-06, "bias_correlation_time": 600.0}
    gps = {
        "update_rate": 250.0,
        "fix_type": 3,
        "eph": 1.0,
        "epv": 1.0,
        "sattelites_visible": 10,
        "gps_xy_random_walk": 2.0,
        "gps_z_random_walk": 4.0,
        "gps_xy_noise_density": 0.0002,
        "gps_z_noise_density": 0.0004,
        "gps_vxy_noise_density": 0.2,
        "gps_vz_noise_density": 0.4,
        "gps_correlation_time": 60,
    }

    def asDict(self):
        return copy.deepcopy(
            {
                "imu": self.imu,
                "barometer": self.barometer,
                "magnetometer": self.magnetometer,
                "gps": self.gps,
            }
        )
