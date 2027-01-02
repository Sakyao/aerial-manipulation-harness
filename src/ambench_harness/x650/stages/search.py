"""Choose a view from public sensor evidence."""
from ...agent.harness import Stage, Tool, backend


STAGE = Stage(
    "search", "建图与搜索",
    "指令、局部观测、已走路径和剩余预算", "换视角动作或候选视点", (
        Tool("search", "next_view", (
            backend("current", "keep this view (default). Preserve the source, access point and destination even near the edges", "rgb"),
            backend("left", "move left to reveal missing work on the left, losing the RIGHT edge", "depth", "odometry", "survey"),
            backend("right", "move right to reveal missing work on the right, losing the LEFT edge", "depth", "odometry", "survey"),
            backend("sweep", "scan adjacent fields in order", "odometry", "scan"),
            backend("frontier", "choose a sparse edge of the depth image", "depth", "odometry", "scan"),
            backend("arc_frontier", "scan the side with more unexplored map boundaries using ARC", "depth", "odometry", "arc"))),
    ),
)


def next_view(choose, rgb, execute, *, arc=False, scanning=False, loss=None):
    channels = {"depth", "odometry", "scan" if scanning else "survey"}
    if not scanning:
        channels.add("rgb")
    if arc:
        channels.add("arc")
    if scanning:
        evidence = "Inspect adjacent fields. Choose which policy orders the two exposures."
    else:
        evidence = ("Hold unless a required region is missing. A closed panel hides its contents by design. "
                    "Red fingers belong to the robot. One move maximum.")
        if loss is not None:
            evidence += f" Predicted view lost moving left {loss['left']}%, right {loss['right']}%."
    return choose("next_view", rgb, channels, execute, evidence)
