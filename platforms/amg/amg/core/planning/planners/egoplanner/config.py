"""EGO-Planner configuration defaults, mapped from the ego-planner-swarm launch file."""


class EgoPlannerConfig:
    # Local map / A* front end.
    resolution = 0.15
    horizon = 7.0
    gridPadding = 1.5
    gridHalfHeight = 3.0
    gridMaxPoints = 300000
    gridFetchChunk = 200000
    gridInflation = 0.2
    # Local target distance along the start->goal direction. The grid is larger (horizon +
    # padding) so the A* has room for detours, but a target at the grid boundary often sits
    # beyond a rack and makes the reference loop back around the near end.
    targetHorizon = 4.0
    # Coarse global guide (A* over the start..goal box). EGO's original uses a global
    # min-snap trajectory; a coarse grid path is the equivalent global hint that keeps the
    # 4 m carrot on the corridor instead of flipping between rack sides.
    globalResolution = 0.5
    globalPadding = 1.5
    globalMaxPoints = 200000
    globalReplanPeriod = 30.0
    maxSearchTime = 0.15
    # A* occupancy threshold: a voxel is blocked when its ESDF distance is at or below this
    # value. It is the EGO obstacle inflation (clearance kept by the A* front end).
    inflation = 0.9
    # Unobserved space below this world z is blocked. nvblox returns the unknown sentinel
    # underground, so without the guard the A* happily routes below the floor (observed:
    # reference z fell to -0.54 m in the warehouse).
    floorGuardZ = 1.0
    # B-spline / optimisation.
    maxVel = 1.2
    maxAcc = 0.8
    # Final safety check threshold (MPC clearance). `inflation` is the A* planning margin;
    # the sampled curve may legitimately dip below it as long as it stays above clearance.
    clearance = 0.55
    ctrlPointSpacing = 0.4
    minCtrlPoints = 7
    tsScale = 1.0
    maxIterations = 200
    maxFun = 2000
    lambdaSmooth = 1.0
    lambdaCollision = 0.5
    lambdaFeasibility = 0.1
    terminalWeight = 0.5
    feasibilityTolerance = 0.05
    optimizeBound = 10.0
    restartMax = 3
    # Time feasibility. EGO stretches the whole spline; the total-stretch guard keeps a
    # pathological map from producing a crawling reference.
    maxStretch = 3.0
    # Optional refine pass after the time stretch (smooth + feasibility).
    refineEnabled = True
    refineIterations = 200
    # Map semantics shared with the kinodynamic planner.
    unknownDistance = 10.0
    unobservedValue = 1.1
    topGuard = True
    # A* heuristic tie breaker (Fast-Planner/EGO use 1 + 1/10000).
    tieBreaker = 1.0 + 1.0 / 10000.0
    # Optional Numba compilation of the A* inner loop and trilinear ESDF lookup. Falls
    # back to the NumPy implementations when Numba is unavailable or warm-up fails.
    enableNumba = True
    # Debug logging (segments / base points / iteration counts).
    debug = False