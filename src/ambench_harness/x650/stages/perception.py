"""Locate objects and describe the measured surface for contact."""
from hashlib import sha256

from ...agent.harness import Stage, Tool, backend


STAGE = Stage(
    "perception", "识别、分割与三维定位",
    "目标描述、标定及近景 RGB-D", "目标像素、掩码或三维位置", (
        Tool("perception", "localize", (
            backend("joint", "locate items and destinations together for a simple order", "rgb"),
            backend("roles", "decompose prerequisites, multiple items or small distant targets into separate questions", "rgb"))),
        Tool("perception", "segment", (
            backend("surface", "grow a coherent surface from the selected pixel using depth and color", "depth", "rgb"),
            backend("depth", "extract a distinct range component at the selected pixel", "depth", "rgb"))),
    ),
)


def localize(choose, rgb, joint, roles):
    return choose("localize", rgb, {"rgb"}, lambda key: {"joint": joint, "roles": roles}[key](),
                       "Select a localization algorithm only. It can report missing points later. "
                       "Use separate questions for hidden items, opening a panel, multiple steps or small features. "
                       "Use joint for a simple visible pair.")


def segment(choose, rgb, use_region):
    """Pass the chosen estimator to the operation only after it has been selected."""
    return choose("segment", rgb, {"depth", "rgb"}, lambda key: use_region(mode=key))


def measure_region(request, packet, mode):
    """Describe the actual input to grasp selection, without consulting any actor."""
    import numpy as np
    from .. import cloud_grasp, horizontal_policy, tabletop_policy
    overhead = request["kind"] == "acquire"
    if set(packet) != tabletop_policy.FIELDS | ({"base"} if overhead else {"tcp"}):
        raise ValueError("Unexpected observation fields")
    frame = tabletop_policy.public_frame({k:packet[k] for k in tabletop_policy.FIELDS})
    if overhead:
        marked, _ = tabletop_policy.track(frame, request["localization"])
    else:
        marked, _ = horizontal_policy.patch(frame, request["raw"], mode)
    mask = marked["mask"]
    cloud, valid = tabletop_policy.project(frame)
    points = cloud[mask & valid]
    tabletop_policy.require(len(points) >= cloud_grasp.MIN_POINTS, "insufficient_range_on_patch")
    return dict(pixels=len(points), extent_mm=np.rint(1000*np.ptp(points,axis=0)).astype(int).tolist(),
                mask_sha256=sha256(mask.tobytes()).hexdigest())
