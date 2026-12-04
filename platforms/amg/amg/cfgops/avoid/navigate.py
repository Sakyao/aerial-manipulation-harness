import os

from amg.cfgops.base import avoidConfig, scenesDir


def mcfg(tags):
    # Obstacle-avoidance navigation through the warehouse: the base flies to a goal while the
    # nvblox ESDF (front depth camera + LiDAR) feeds clearance terms into the MPC and a local
    # planner (EGO-Planner by default; Fast-Planner/grid selectable) drives the reference.
    # Starts on the clear empty_4_0 tile, like grasp.warehouse.
    cfg = avoidConfig("avoid")
    cfg.environment.scenesDir = os.path.join(scenesDir, "warehouse")

    workspaceX, workspaceY = -16.0, 0.0
    # Optional spawn override "x,y": the rack-canyon route starts at the aisle mouth
    # (e.g. AMG_AVOID_START="-8,1.2") so the A* bbox stays narrow and replans stay fast.
    startXy = os.environ.get("AMG_AVOID_START")
    if startXy:
        workspaceX, workspaceY = [float(v) for v in startXy.split(",")]
    cfg.control.baseInitXy = [workspaceX, workspaceY]
    # Spawn at cruise altitude (EE ~2.03 m == cruise 2.0 m): a takeoff climb next to box A
    # pitches the front camera and smears the box face in the ESDF (v5 near-graze, 0.28 m).
    cfg.control.baseInitZ = 1.7
    # No task objects: pure navigation among the warehouse geometry.
    cfg.scene.spawnTable = False

    # Demo obstacle: one tall box hugging the EAST side of the rack canyon (aisle free band
    # x in [-10, -6]) that the straight start->goal line cannot clear vertically (top 3.5 m;
    # over-the-top would need EE z >= 3.95 against ceiling trusses at 3.71) -> the drone makes
    # one clean WEST dodge. A single dodge, not a slalom: with blade-level margins
    # (astarMargin=0.65) the 4 m aisle only leaves 0.85-1.30 m slalom corridors, and camera
    # integration smear (~0.3-0.7 m during turns) kept putting phantom cells on the path --
    # v4 near-miss 0.07 m, v6 near-miss 0.08 m, v7 smoothing-infeasible storm + explosion.
    # Here the west corridor is 1.25 m wide at the margin level (1.45 m at the smoother's
    # safeDist level), so even a smeared box leaves a clean route. Static collision prim: the
    # depth camera/LiDAR map it and physics collides.
    cfg.scene.avoidObstacles = (
        (0.9, 1.0, 3.5, -7.00, -10.0, 1.75, 0.90, 0.45, 0.05),
    )
    # Slower path speed: gentler turns => less integration smear of the box faces.
    cfg.avoidance.pathSpeed = 0.4

    # Goal for the A* / reference (world frame, EE target). Overridable via env for sweeps.
    # Default: down the rack canyon (aisle between single_shelf_1 (x=-4) and single_shelf_3
    # (x=-12)) to just past the two demo boxes, BEFORE the aisle pile (y=-15.15): overflying
    # the pile pitches the camera and its phantom-smear tower (map shows pile voxels up to
    # z=2.5 vs true top 1.27) triggers a climb->smear feedback loop (v6 climbed to z=2.84 and
    # passed box B at 0.08 m). z=2.0 keeps level cruise; approach to both boxes stays level.
    goal = os.environ.get("AMG_AVOID_GOAL")
    if goal:
        cfg.avoidance.goal = [float(v) for v in goal.split(",")]
    else:
        cfg.avoidance.goal = [-8.0, -14.8, 2.0]

    duration = os.environ.get("AMG_DURATION")
    if duration:
        cfg.control.duration = float(duration)

    planner = os.environ.get("AMG_AVOID_PLANNER")
    if planner:
        # "egoplanner" (default), "fastplanner" (kinodynamic A*, legacy "kino") or "grid"
        # (legacy front end, kept as a fallback for A/B runs).
        cfg.avoidance.plannerKind = planner
    if os.environ.get("AMG_AVOID_VEL"):
        # Kinodynamic front-end speed limit (default 3.0 is Fast-Planner's; the whole-body
        # MPC may track a lower cruise better -- see plan4 Wave 3).
        cfg.avoidance.kinoMaxVel = float(os.environ["AMG_AVOID_VEL"])
    if os.environ.get("AMG_AVOID_ACC"):
        cfg.avoidance.kinoMaxAcc = float(os.environ["AMG_AVOID_ACC"])
    if os.environ.get("AMG_EGO_VEL"):
        cfg.avoidance.egoMaxVel = float(os.environ["AMG_EGO_VEL"])
    if os.environ.get("AMG_EGO_ACC"):
        cfg.avoidance.egoMaxAcc = float(os.environ["AMG_EGO_ACC"])
    if os.environ.get("AMG_EGO_DIST0"):
        cfg.avoidance.egoDist0 = float(os.environ["AMG_EGO_DIST0"])
    if os.environ.get("AMG_EGO_INFLATION"):
        cfg.avoidance.egoInflation = float(os.environ["AMG_EGO_INFLATION"])
    if os.environ.get("AMG_EGO_NOREFINE"):
        cfg.avoidance.egoRefineEnabled = False

    if os.environ.get("AMG_AVOID_LIDAR"):
        cfg.avoidance.useLidar = True
    if os.environ.get("AMG_AVOID_NOLIDAR"):
        cfg.avoidance.useLidar = False
    if os.environ.get("AMG_AVOID_NOCAMERA"):
        cfg.avoidance.useCamera = False
    # The asymmetric lidar grid and the top guard are ON by default (promoted 2026-10-17
    # after the long-range A/B); the negative switches restore the legacy behaviour.
    if os.environ.get("AMG_AVOID_LIDAR_SYM"):
        cfg.avoidance.lidarAsymmetric = False
    if os.environ.get("AMG_AVOID_NOTOPGUARD"):
        cfg.avoidance.kinoTopGuard = False
    if os.environ.get("AMG_AVOID_PENALTY"):
        cfg.avoidance.lidarWeightingMode = "kInverseSquareTsdfDistancePenalty"
    if os.environ.get("AMG_AVOID_MAXWEIGHT"):
        cfg.avoidance.maxWeight = float(os.environ["AMG_AVOID_MAXWEIGHT"])
    if os.environ.get("AMG_AVOID_EDGEMASK"):
        cfg.avoidance.edgeMaskThreshold = float(os.environ["AMG_AVOID_EDGEMASK"])
    if os.environ.get("AMG_AVOID_WEIGHT"):
        cfg.avoidance.softWeight = float(os.environ["AMG_AVOID_WEIGHT"])
        cfg.mpc.avoidWeight = float(os.environ["AMG_AVOID_WEIGHT"])
    if os.environ.get("AMG_AVOID_CLEARANCE"):
        cfg.avoidance.clearance = float(os.environ["AMG_AVOID_CLEARANCE"])
        cfg.mpc.avoidClearance = float(os.environ["AMG_AVOID_CLEARANCE"])

    # Follow camera: 2.5 m behind the drone (1 m further than the default) and pitched up 10
    # deg so the forward corridor/racks stay in frame while chasing.
    cfg.view.followOffset = [-2.5, 0.0, 0.75]
    cfg.view.followAimUpDeg = 10.0
    # Recording setup aligned with grasp.warehouse: onboard front RGB-D plus the
    # drone-following overview camera (recordSensor="overview" also creates it). The map
    # views are standalone matplotlib videos (esdf_slice.mp4 / map_3d.mp4), so the camera
    # streams stay clean.
    cfg.view.record = True
    cfg.view.recordSensor = "overview"
    cfg.view.follow = True
    cfg.view.overviewWidth = 640
    cfg.view.overviewHeight = 360
    cfg.view.recordFps = 20
    return cfg