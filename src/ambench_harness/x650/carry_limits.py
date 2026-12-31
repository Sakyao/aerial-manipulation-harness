"""Common reference clock for the integrated X650 recovery experiment.

Retiming the horizontal leg keeps its endpoints and the decision deadline.
The controller, pick, post-handoff correction and scoring clocks are unchanged.
"""
import numpy as np

from . import recover_protocol as protocol
from .recover_protocol import path as _base_path
from .transfer_recovery import OFFSET as LATERAL_M

VERSION = "x650-integrated-carry-scurve-v1"
END = round(31.75 * protocol.HZ)
RAMP = .25
MAX_SPEED = .150


def _progress(u):
    """Integrate a smoothstep acceleration ramp, a cruise and a mirrored ramp."""
    u = np.clip(u, 0., 1.)
    left = np.minimum(u, 1. - u)
    x = np.minimum(left / RAMP, 1.)
    distance = RAMP * (x**3 - .5*x**4) + np.maximum(left - RAMP, 0.)
    v = distance / (1. - RAMP)
    return np.where(u <= .5, v, 1. - v)


def path(plan, condition, delta=(0., 0.)):
    """Map each straight horizontal carry to the same bounded speed profile."""
    if condition not in ("nominal", "short", "lateral"):
        raise ValueError("Unknown integrated transport condition")
    # The adapter replaces protocol.path in the K1 runner. Keep the original
    # binding to build the pre-carry prefix and the optional post-carry shift.
    refs = _base_path(plan, "nominal", delta)
    _, _, pos, velocity, _, _ = refs
    start = protocol.START
    end = protocol.HANDOFF + protocol.EXTRA
    shift = np.zeros(3)
    if condition == "short":
        shift[1] = -protocol.SHORT_M
    if condition == "lateral":
        shift[0] = LATERAL_M
    a = pos[start].copy()
    b = pos[END] + shift
    u = np.arange(END-start+1) / (END-start)
    pos[start:END+1] = a + _progress(u)[:, None] * (b-a)
    pos[END+1:] += shift
    velocity[start:end] = np.gradient(pos, 1/protocol.HZ, axis=0)[start:end]
    if not np.all(np.linalg.norm(velocity[start:end], axis=1) <= MAX_SPEED):
        raise ValueError("Carry or correction exceeds 150 mm/s")
    return refs
