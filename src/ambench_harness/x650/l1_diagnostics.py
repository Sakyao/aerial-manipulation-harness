"""Shape-independent X650 hold measurements for L1. No additional success rule."""
import numpy as np
from scipy.spatial.transform import Rotation

from .model import X650Model
from .search import calibrated_hand
from .workcell import _observations


def metrics(case, report, trace, phases):
    """Measure drift from each window's first sample, and lift from the settled centre.

    'lift' excludes the initial approach. 'transport' spans carry and lower so a
    slip at their boundary is visible even if the object stays still afterwards.
    """
    a = _observations(case, report, trace, phases)
    phase = np.asarray(phases)
    anchor = np.asarray(report["anchors"][case["target"]], float)
    axis = np.asarray(case["axis"], float)
    if (anchor.shape != (3,) or not np.isfinite(anchor).all() or axis.shape != (3,)
            or not np.isclose(np.linalg.norm(axis), 1.)):
        raise ValueError("Expected a finite object anchor and unit extraction axis")
    obj = Rotation.from_quat(a[:, 4:8])
    tool_inv = Rotation.from_quat(a[:, 11:15]).inv()
    center = a[:, 1:4] + obj.apply(anchor)
    offset = tool_inv.apply(center - a[:, 8:11])
    orientation = tool_inv * obj
    height = (center - center[0]) @ axis
    hand = calibrated_hand(X650Model("tilt"))
    # benchmark compares joint travel. Actual opposing faces retain a gap at the stop.
    travel = a[:, 15] + a[:, 16]
    residual = hand.aperture(-1.) - hand.closed_width
    gap = (travel + residual) * 1000
    open_limit = hand.open_width - .005
    pick_limit = hand.open_width - .002

    def describe(rows):
        if not len(rows):
            return None
        start = rows[0]
        drift = np.linalg.norm(offset[rows] - offset[start], axis=1)
        turn = (orientation[start].inv() * orientation[rows]).magnitude()
        opened = rows[travel[rows] >= open_limit]
        return dict(samples=len(rows), start_s=float(a[start, 0]), end_s=float(a[rows[-1], 0]),
                    max_relative_drift_mm=float(1000*drift.max()), max_relative_turn_rad=float(turn.max()),
                    min_lift_mm=float(1000*height[rows].min()), max_lift_mm=float(1000*height[rows].max()),
                    min_gap_mm=float(gap[rows].min()), max_gap_mm=float(gap[rows].max()),
                    v5_open_reached=bool(len(opened)), first_v5_open_s=float(a[opened[0], 0]) if len(opened) else None,
                    v5_pick_upper_reached=bool(np.any(travel[rows] >= pick_limit)))

    risen = np.flatnonzero((phase == "pick") & (height > .003))
    return dict(initial_center_m=center[0].tolist(), final_center_m=center[-1].tolist(),
                v5_open_gap_mm=float(1000*(open_limit + residual)),
                v5_pick_upper_gap_mm=float(1000*(pick_limit + residual)),
                phases={name: describe(np.flatnonzero(phase == name)) for name in dict.fromkeys(phases)},
                lift=describe(np.arange(risen[0], np.count_nonzero(phase == "pick"))) if len(risen) else None,
                transport=describe(np.flatnonzero(np.isin(phase, ["carry", "lower"]))))
