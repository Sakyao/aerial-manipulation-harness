"""Select a grasp proposal and enforce the perception handoff."""
from hashlib import sha256

from ...agent.harness import Stage, Tool, backend

GRASP_METHODS = {"geometry": "stable", "cloud": "cloud", "midpoint": "midpoint"}

STAGE = Stage(
    "operation", "抓取或接触操作",
    "近场观测、本体状态与允许的操作方向", "抓取、接触或交付动作", (
        Tool("operation", "grasp_pose", (
            backend("geometry", "Geometry Search, compare multiple supported contacts for partial or uncertain surfaces", "depth", "region"),
            backend("cloud", "search oriented point cloud extents for an irregular surface", "depth", "region"),
            backend("midpoint", "single midpoint proposal only for a complete, symmetric, unobstructed 3D surface", "depth", "region"))),
    ),
)


def grasp(choose, trace, rgb, patch, execute):
    """Select a proposal algorithm. Require the executor to use the same measured patch."""
    index = len(trace)
    try:
        action, arrays = choose("grasp_pose", rgb, {"region", "depth"}, execute,
            f"Measured patch: {patch['pixels']} points, observed extent {patch['extent_mm']} mm. "
            "One view, the back is unknown. Prefer multiple proposals for uncertain symmetry. "
            "Every contact needs the same safety check.")
    finally:
        if len(trace) > index:
            trace[index]["region"] = patch
    if action["skill"] != "stop" and sha256(arrays["mask"].tobytes()).hexdigest() != patch["mask_sha256"]:
        raise ValueError("Numerical worker used a different sensor region")
    return action, arrays
