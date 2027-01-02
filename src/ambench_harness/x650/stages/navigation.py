"""Select a trajectory generator for a measured approach."""
from ...agent.harness import Stage, Tool, backend

SPEED_FACTORS = {"nominal": 1., "cautious": .82}

STAGE = Stage(
    "navigation", "导航、抵近与对齐",
    "公开目标估计、本体状态、现场深度和剩余预算", "抵近轨迹和交接姿态", (
        Tool("navigation", "approach", (
            backend("nominal", "standard smooth transit with a settling interval", "odometry"),
            backend("cautious", "slower transit for a tight approach within the same deadline", "odometry"),
            backend("arc_astar", "ARC voxel map and A* path around visible obstacles", "depth", "odometry", "arc"),
            backend("arc_spline", "ARC FastPlanner for a smooth curved route through clutter", "depth", "odometry", "arc"))),
    ),
)


def approach(choose, rgb, execute, *, arc=False):
    channels = {"odometry", "depth", "arc"} if arc else {"odometry"}
    return choose("approach", rgb, channels, execute,
        "Select a transit algorithm only. The goal comes from sensor memory, even when off screen. "
        "Prefer standard transit for free space. A separate validator checks every route.")


def needs_transit(request, packet):
    """Only request a path when the current skill step needs a transit."""
    kind = request["kind"]
    if kind == "inventory":
        from .. import mission_policy, tabletop_policy
        try:
            item = mission_policy.parse(request["raw"], packet["depth"].shape)
        except tabletop_policy.Abstain:
            return False
        return item["kind"] != "slide"
    if kind == "survey" and "tcp" in packet:
        from .. import tabletop_policy
        try:
            fields = tabletop_policy.coordinate_list(request["raw"], "invalid_work_order", record_width=6)
        except tabletop_policy.Abstain:
            return False
        return len(fields) >= 6 and fields[5] == "insert"
    return kind in ("survey", "landing", "remaining", "position", "supports")
