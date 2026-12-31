"""Decision between independent orders, using only sensed jaw motion and public count."""
import numpy as np

from ..tools.gripper import JAW_STOP_MARGIN_M

POLICIES = ("stop", "continue")


def _sustained(flags, count):
    if len(flags) < count:
        return False
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return bool(np.any(edges[1::2]-edges[::2] >= count))


def decide(policy, transit, end, *, hz, full_travel, remaining):
    """Advance to a different order only when the hand is ready.

    Loss is an inference from a sustained full opening or complete closure
    during loaded motion. It says nothing about the judge's placement verdict.
    """
    if (policy not in POLICIES or type(remaining) is not int or remaining < 1 or
            hz <= 0 or not np.isfinite(full_travel) or full_travel <= 2*JAW_STOP_MARGIN_M):
        raise ValueError("Expected a public budget and calibrated gripper travel")
    transit, end = (np.asarray(v, float) for v in (transit, end))
    if any(v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all() for v in (transit, end)):
        raise ValueError("Expected measured finger pairs")
    count = max(1, int(np.ceil(hz*.1)))
    if len(transit) < count or len(end) < count:
        return dict(skill="stop", reason="missing_feedback", loss=None)
    measured = transit.sum(axis=1)
    loss = _sustained((measured <= JAW_STOP_MARGIN_M) |
                      (measured >= full_travel-JAW_STOP_MARGIN_M), count)
    if np.any(end[-count:].sum(axis=1) < full_travel-JAW_STOP_MARGIN_M):
        return dict(skill="stop", reason="hand_not_ready", loss=loss)
    if loss and policy == "stop":
        return dict(skill="stop", reason="suspected_loss", loss=True)
    return dict(skill="next", reason="skip_lost_item" if loss else "hand_ready", loss=loss)
