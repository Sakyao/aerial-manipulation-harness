import os

from amg.cfgops.base import exploreConfig, scenesDir
from amg.core.exploration.warehouse_bounds import WarehouseBounds


def mcfg(tags):
    # Pure FUEL exploration in the warehouse: frontier extraction, viewpoint/tour planning,
    # and EGO/MPC execution. The legacy target scenarios remain available as explicit tags,
    # but the default run is targetless and explores the complete USD-derived warehouse.
    cfg = exploreConfig("explore")
    tagNames = [str(tag).split("@")[-1].lower() for tag in (tags or [])]
    hard = any(name in ("hard", "multi") for name in tagNames)
    multi = any(name == "multi" for name in tagNames)
    pure = not hard
    cfg.environment.scenesDir = os.path.join(scenesDir, "warehouse")

    startXy = os.environ.get("AMG_EXPLORE_START", "-16.0,0.0")
    startX, startY = [float(value) for value in startXy.split(",")]
    cfg.control.baseInitXy = [startX, startY]
    cfg.control.baseInitZ = 1.7
    cfg.control.startupSettle = 1.0
    cfg.scene.spawnTable = False
    # LiDAR is on by default for exploration: the depth-only ESDF misses transparent
    # windows and the undersides of tables, which lets EGO sample/plan into geometry it
    # cannot see. AMG_EXPLORE_LIDAR=0 keeps the legacy depth-only mode.
    lidarSetting = os.environ.get("AMG_EXPLORE_LIDAR", "1").strip().lower()
    cfg.avoidance.useLidar = lidarSetting not in ("0", "false", "off", "no")
    # @hard is the single-target regression: keep the validated depth-only path. With
    # LiDAR the tour reaches the west-side warehouse crates, where YOLO-World cannot
    # distinguish those props from the target and reports false confirmations.
    if hard and not multi:
        cfg.avoidance.useLidar = False
    cfg.avoidance.useCamera = True

    box = os.environ.get("AMG_EXPLORE_BOX")
    if box:
        values = [float(value) for value in box.split(",")]
        cfg.explore.boxMin = [values[0], values[2], values[4]]
        cfg.explore.boxMax = [values[1], values[3], values[5]]
    elif pure:
        sceneUsd = os.environ.get("AMG_ENV_USD") or cfg.environment.usd
        if sceneUsd:
            cfg.explore.boxMin, cfg.explore.boxMax = WarehouseBounds.fromUsd(sceneUsd)
        else:
            scenesRoot = os.environ.get("AMG_SCENES_DIR") or cfg.environment.scenesDir
            cfg.explore.boxMin, cfg.explore.boxMax = WarehouseBounds.fromScenes(
                scenesRoot)
    else:
        cfg.explore.boxMin = [-17.5, -17.0, 1.6]
        cfg.explore.boxMax = [-3.0, 0.5, 3.4]

    # The existing warehouse racks are already packed with random cardboard boxes, so target
    # crates live on low static target tables placed in verified-open aisle footprints.
    # Each table carries two NVIDIA wooden crates that settle under gravity; @hard keeps
    # only its historical #1 at (-9,-6), while default/@multi use the full layout.
    targets = None if pure else os.environ.get("AMG_EXPLORE_TARGETS")
    if targets:
        cfg.scene.exploreTargets = tuple(
            tuple(float(value) for value in item.split(",")) for item in targets.split(";"))
        cfg.scene.exploreTargetStands = ()
        cfg.explore.targetMinZ = 0.0
        cfg.explore.targetMaxZ = 10.0
        cfg.explore.targetSizeFilter = False
    elif pure:
        cfg.scene.exploreTargets = ()
        cfg.scene.exploreTargetStands = ()
    else:
        cfg.scene.exploreTargets = ()
        cfg.scene.exploreTargetStands = (
            (-9.0, -6.0, 0.0),
            (-5.0, -3.5, 0.0),
            (-14.0, -3.5, 0.0),
            (-8.9, -3.0, 0.0),
            (-8.9, -8.0, 0.0),
            (-8.9, -13.0, 0.0),
            (-15.5, -5.5, 0.0),
            (-15.5, -11.5, 0.0),
            (-15.5, -16.0, 0.0),
        )
        cfg.scene.exploreTargetCrateOffsets = (-0.36, 0.36)
    if hard:
        # Hard mode is the single-target regression: keep the historical #1 at (-9,-6)
        # and make it the only detectable crate, so the first confirmation unambiguously
        # validates the <0.5 m report error. The multi/default scenarios carry the full
        # distributed layout.
        if not multi and not targets:
            cfg.scene.exploreTargetStands = ((-9.0, -6.0, 0.0),)
            cfg.scene.exploreTargetCrateOffsets = (0.0,)
        # Hard mode requires a real search: YOLO-World only, a 6 m detection range, and
        # multi-frame confirmation. Exploration follows the frontier -> viewpoint ->
        # tour pipeline; detection runs asynchronously during flight.
        cfg.explore.maxDetectionRange = 6.0
        # 0.8/0.6 is the fastest validated hard-scenario envelope. Raising the speed to
        # 0.9+ or the acceleration to 0.65+ produced repeated low-clearance recoveries and
        # start-area stalls in the warehouse; use AMG_EXPLORE_MAX_VEL/ACC only for A/B.
        cfg.avoidance.egoMaxVel = 0.8
        cfg.avoidance.egoMaxAcc = 0.6
        # Physical line-of-sight blocker for target #1. It sits in the aisle between the
        # launch area and the target, so the target is genuinely hidden during the first
        # exploration phase instead of being suppressed by the detection range gate.
        cfg.scene.avoidObstacles = list(cfg.scene.avoidObstacles) + [
            (2.4, 2.4, 2.6, -11.3, -4.0, 1.3, 0.35, 0.30, 0.25),
        ]
        # The scan layer is opt-in: the normal in-flight camera already confirms targets as the
        # height-aware tour reaches their aisle side. Enable it explicitly with
        # AMG_EXPLORE_SCAN=1 when a stationary look-around is wanted.
        cfg.explore.scanEnabled = False
        cfg.explore.scanTime = 3.0
        cfg.explore.scanRangeDeg = 180.0
        cfg.explore.targetMinZ = 1.60
        cfg.explore.targetMaxZ = 1.95
        cfg.explore.detectorKind = "yolo"
        cfg.explore.targetYoloConfThreshold = 0.12
        cfg.explore.detConfidence = 0.03
        cfg.avoidance.pathYawBlend = 0.6
        cfg.explore.targetConfirmHits = 3
        cfg.explore.targetConfirmWindow = 1.5
        cfg.explore.targetConfirmRange = 5.5
        cfg.explore.targetConfirmSpread = 0.55
        cfg.explore.targetDedupRadius = 0.45
        cfg.explore.detectionEvery = 1
        cfg.explore.viewpointMinZ = 1.8
        cfg.explore.viewpointMaxZ = 2.8
        cfg.explore.detectionBorderMargin = 0.03
        # Keep the sampled viewpoints close to the target band. The old 2.2-3.2 m band put
        # viewpoints in the top-guard shadow above the racks; EGO then rejected the first
        # several trajectories and the base stalled at the start. The lower ring lets the
        # local planner stay inside the observed aisle while still looking forward.

    if multi:
        # Keep the full distributed target layout (18 crates). The additional blockers make
        # several crates visible only after the tour enters their aisle. Multi keeps flying
        # after a confirmation so all detectable crates are reported.
        cfg.scene.avoidObstacles = list(cfg.scene.avoidObstacles) + [
            (1.6, 1.6, 2.6, -7.0, -5.0, 1.3, 0.35, 0.30, 0.25),
            (1.6, 1.6, 2.6, -11.0, -5.0, 1.3, 0.35, 0.30, 0.25),
        ]
        cfg.explore.targetPolicy = "all"
        cfg.avoidance.pathYawRateLimit = 0.50

    if pure:
        # Targetless FUEL baseline: no detector, no interruption, no scan fallback. The
        # complete warehouse is mapped from LiDAR/depth and the run ends on frontier
        # exhaustion rather than a target hit.
        cfg.explore.detectorKind = "none"
        cfg.explore.targetPolicy = "none"
        cfg.explore.scanEnabled = False
        # FUEL frontier parameters. cluster_min is reduced from the 0.1 m reference
        # setting (100) by the frontier-surface area ratio (0.1/0.2)^2; cluster_size_z
        # remains the FUEL value and therefore does not cut a frontier vertically.
        cfg.explore.clusterMin = 25
        cfg.explore.clusterSizeZ = 10.0
        cfg.explore.viewpointRadiusMin = 1.5
        cfg.explore.viewpointRadiusMax = 2.5
        cfg.explore.viewpointRadiusCount = 3
        cfg.explore.viewpointAngleStepDeg = 15.0
        # EGO checks the final whole-body trajectory at 0.55 m. A viewpoint at
        # FUEL's 0.21 m clearance is often unreachable for the UAM even when the
        # local A* succeeds, so keep a small margin at target selection.
        cfg.explore.viewpointMinClearance = 0.6
        cfg.explore.viewpointBoxMargin = 0.6
        # FUEL counts 15 downsampled cells on a 0.1 m lattice. At 0.2 m the
        # same physical visibility area is about four times fewer cells.
        cfg.explore.viewpointMinVisibNum = 4
        cfg.explore.viewpointMinDistance = 0.75
        cfg.explore.viewpointTopNum = 15
        # Keep targets clear of EGO's floor guard. At z=1.15 the UAM repeatedly
# descended to z~1.0 during recovery and timed out; 1.4 leaves execution margin.
        cfg.explore.viewpointMinZ = max(float(cfg.explore.boxMin[2]), 1.4)
        # EGO's top guard rejects control points near the ceiling. A 3.48 m target
        # under a 3.6 m box max is unreachable and only burns recovery cycles.
        cfg.explore.viewpointMaxZ = min(float(cfg.explore.boxMax[2]), 3.3)
        cfg.explore.viewpointDownsampleStep = 3
        cfg.explore.viewpointMinCandidateDist = 0.75
        cfg.explore.viewpointMinUnknownClearance = 0.21
        cfg.explore.refinedTopK = 7
        cfg.explore.refinedRadius = 5.0
        cfg.explore.viewpointMaxDecay = 0.8
        cfg.explore.replanPeriod = 1.5
        cfg.explore.pathClearance = 0.21
        cfg.avoidance.replanLookahead = 0.2
        # FUEL exploration.launch uses max_vel=2.0; EGO's reference launch uses
        # max_acc=3.0 and a 0.5 m optimizer clearance. The A* inflation must not
        # consume that whole envelope: original EGO inflates obstacles by only
        # 0.099 m and leaves collision avoidance to the optimizer. We use 0.2 m
        # here because the UAM body is larger than EGO's reference quadrotor,
        # while the final trajectory is still checked at clearance=0.55 m.
        cfg.avoidance.egoMaxVel = 2.0
        cfg.avoidance.egoMaxAcc = 3.0
        cfg.avoidance.egoInflation = 0.2
        cfg.avoidance.egoDist0 = 0.5
        cfg.control.duration = 900.0

    detector = os.environ.get("AMG_EXPLORE_DETECTOR")
    if detector:
        if str(detector).strip().lower() == "color":
            raise ValueError("color detector has been removed; use YOLO-World")
        cfg.explore.detectorKind = detector
    if os.environ.get("AMG_YOLO_WEIGHTS"):
        cfg.explore.yoloWeights = os.environ["AMG_YOLO_WEIGHTS"]
    if os.environ.get("AMG_EXPLORE_QUERIES"):
        cfg.explore.textQueries = [
            item.strip() for item in os.environ["AMG_EXPLORE_QUERIES"].split(",") if item.strip()]
    if os.environ.get("AMG_EXPLORE_ROS"):
        cfg.explore.rosEvents = True
    if os.environ.get("AMG_EXPLORE_STOP_AFTER"):
        cfg.explore.stopAfterFound = float(os.environ["AMG_EXPLORE_STOP_AFTER"])
    if os.environ.get("AMG_EXPLORE_HZ"):
        cfg.explore.exploreHz = float(os.environ["AMG_EXPLORE_HZ"])
    if os.environ.get("AMG_EXPLORE_MAX_RANGE"):
        cfg.explore.maxDetectionRange = float(os.environ["AMG_EXPLORE_MAX_RANGE"])
    if os.environ.get("AMG_EXPLORE_TARGET_POLICY"):
        cfg.explore.targetPolicy = os.environ["AMG_EXPLORE_TARGET_POLICY"].strip().lower()
    if os.environ.get("AMG_EXPLORE_MAX_VEL"):
        cfg.avoidance.egoMaxVel = float(os.environ["AMG_EXPLORE_MAX_VEL"])
    if os.environ.get("AMG_EXPLORE_MAX_ACC"):
        cfg.avoidance.egoMaxAcc = float(os.environ["AMG_EXPLORE_MAX_ACC"])
    if "AMG_EXPLORE_HEADING" in os.environ:
        cfg.explore.headingPlanner = os.environ["AMG_EXPLORE_HEADING"].strip().lower() not in (
            "0", "false", "off", "no")
    if "AMG_EXPLORE_SCAN" in os.environ:
        cfg.explore.scanEnabled = os.environ["AMG_EXPLORE_SCAN"].strip().lower() not in (
            "0", "false", "off", "no")
    if os.environ.get("AMG_EXPLORE_HOLD"):
        cfg.explore.autoTrigger = False
    if os.environ.get("AMG_EXPLORE_NO_ARM_L1"):
        cfg.l1.enableArm = False

    duration = os.environ.get("AMG_DURATION")
    if duration:
        cfg.control.duration = float(duration)

    planner = os.environ.get("AMG_AVOID_PLANNER")
    if planner:
        cfg.avoidance.plannerKind = planner

    cfg.view.followOffset = [-2.5, 0.0, 0.75]
    cfg.view.followAimUpDeg = 10.0
    if os.environ.get("AMG_EXPLORE_NORECORD"):
        cfg.view.record = False
        cfg.view.follow = False
    elif pure:
        # Map-only recording: the global 2D/3D map recorders run in the exploration loop,
        # while the onboard sensor suite is left out of the default pure-FUEL run. Set
        # AMG_EXPLORE_SENSOR_VIDEO=1 to restore front/overview RGB-D videos.
        cfg.view.record = True
        sensorVideo = os.environ.get("AMG_EXPLORE_SENSOR_VIDEO", "").strip().lower()
        cfg.view.recordOnboard = sensorVideo not in ("", "0", "false", "off", "no")
        cfg.view.recordSensor = "" if not cfg.view.recordOnboard else "overview"
        cfg.view.follow = cfg.view.recordOnboard
        cfg.view.overviewWidth = 640
        cfg.view.overviewHeight = 360
        cfg.view.recordFps = 20
    else:
        cfg.view.record = True
        cfg.view.recordSensor = "overview"
        cfg.view.follow = True
        cfg.view.overviewWidth = 640
        cfg.view.overviewHeight = 360
        cfg.view.recordFps = 20
    return cfg