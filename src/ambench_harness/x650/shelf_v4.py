"""K2/K3 v4. Clear the meat can vertically before horizontal withdrawal.

All changes are confined to the released, open-hand reference. No payload
pose or simulator state enters this route, including during offline replay.
"""
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from . import shelf_v3 as v3, side_plan as plan

VERSION = "shelf-meat-v4"
JOBS = v3.JOBS
LIFT_M = .085
SPEED_M_S = .10
RAMP_S = .30


def _clear_lid(route):
    """Replace part of the existing stationary open-hand hold, keeping its duration."""
    opened = np.flatnonzero(route.phases == "open")
    ready = opened[route.grip[opened] == plan.OPEN]
    if not len(ready) or not np.all(route.grip[ready[0]:] == plan.OPEN):
        raise ValueError("Expected one full release before clearing the lid")
    start, stop = int(ready[0]), int(opened[-1])+1
    if (not np.all(route.phases[start:stop] == "open")
            or not np.all(route.phases[stop:] == "retreat")
            or not np.all(route.tcp[start:stop] == route.tcp[start])):
        raise ValueError("Unexpected shelf release sequence")
    shift = np.array([0., 0., LIFT_M])
    clear = plan.Route(route.tcp[start], grip=plan.OPEN)
    clear.move("open", "clear_lid", route.tcp[start]+shift, SPEED_M_S, hold=0., ramp=RAMP_S)
    lift = clear.finish()
    if len(lift) >= stop-start:
        raise ValueError("Insufficient open-hand hold for lid clearance")
    tcp = route.tcp.copy()
    end = start+len(lift)
    tcp[start:end] = lift.tcp
    tcp[end:] += shift
    labels = np.concatenate((route.segments[:start], lift.segments,
                             np.repeat("hold_clear", stop-end), route.segments[stop:]))
    return replace(route, tcp=tcp, segments=labels)


@contextmanager
def installed(method, *, historical=True):
    """Install v3 perception, assets and scoring with v4 open-hand motion only."""
    with patch.object(v3, "VERSION", VERSION), v3.installed(method, historical=historical):
        original = plan.transfer

        def transfer(case, *args, **kwargs):
            route = original(case, *args, **kwargs)
            return _clear_lid(route) if case["job"] in JOBS else route

        with patch.object(plan, "transfer", transfer):
            yield


def evidence(folder, job, seed):
    with patch.object(v3, "VERSION", VERSION):
        details = v3.evidence(folder, job, seed)
    return dict(details, clear_lid_m=LIFT_M, clear_lid_speed_m_s=SPEED_M_S,
                clear_lid_ramp_s=RAMP_S, clear_after="fully_open_reference")
