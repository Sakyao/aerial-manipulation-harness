"""A separate multi-order track with an exogenous early release and explicit next requests.

The approach and delivery trajectories are assisted. Only the order-boundary
decision is under test. No action is requested from a ground-truth verdict.
"""
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import sys
from unittest.mock import patch

import numpy as np

from ..recovery import sequence
from . import benchmark, check_side, side_plan, side_trial
from .flight import HZ

MODULE = "ambench_harness.x650.benchmark_sequence"
JOBS = ("A3",)
CELLS = {f"{policy}-{condition}": (policy, condition) for policy in sequence.POLICIES
         for condition in ("nominal", "release")}
VERSIONS = {method: "x650-independent-orders-"+method for method in CELLS}


def dispatch(policy, cycle, phase, fingers, index, remaining):
    # Project a prerecorded or live history to just this order's measured hand states.
    ids = np.flatnonzero(np.asarray(cycle) == index)
    tags = np.asarray(phase)[ids]
    measured = np.asarray(fingers)[ids]
    response = sequence.decide(policy, measured[np.isin(tags, ["carry", "lower"])],
                               measured[tags == "retreat"], hz=HZ,
                               full_travel=2*side_plan.OPEN, remaining=remaining)
    return dict(response, tick=int(ids[-1])+1, remaining=remaining)


def intervene(schedule, index, condition):
    """Change a command once. No teleport, grasp retry, extra flight or jump in jaw reference."""
    if condition not in ("release", "nominal"):
        raise ValueError("Unexpected condition")
    if index or condition == "nominal":
        return schedule
    motion = np.flatnonzero(schedule.phases == "carry")
    n = HZ//2
    if len(motion) < 2*n:
        raise ValueError("Not enough carry time for the perturbation")
    tick = int(motion[len(motion)//4])
    grip = schedule.grip.copy()
    u = np.linspace(0., 1., n)
    grip[tick:tick+n] += (side_plan.OPEN-grip[tick:tick+n])*u**3*(10-15*u+6*u*u)
    grip[tick+n:] = side_plan.OPEN
    return replace(schedule, grip=grip)


@contextmanager
def installed(method):
    policy, condition = CELLS[method]
    choose = partial(dispatch, policy)
    transfer = side_plan.transfer
    def disturbed(case, view, point, index=0, **kwargs):
        return intervene(transfer(case, view, point, index, **kwargs), index, condition)
    with (patch.object(benchmark, "MODULE", MODULE),
          patch.dict(benchmark.VERSIONS, VERSIONS),
          patch.dict(benchmark.SELECTORS, {m:"stable" for m in CELLS}),
          patch.object(side_plan, "transfer", disturbed),
          patch.object(check_side, "check", partial(check_side.check, dispatch=choose)),
          patch.object(side_trial, "run", partial(side_trial.run, dispatch=choose))):
        yield


@contextmanager
def audit_context(method):
    with installed(method), benchmark.audit_context(method) as batch:
        policy, condition = CELLS[method]
        batch.PROTOCOL.update(continuation=policy, disturbance=condition, diagnostic=True)
        with patch.object(batch, "JOBS", JOBS):
            yield batch


def main(argv):
    worker = argv[:1] == ["_worker"]
    method = argv[1] if worker else argv[0]
    if method not in CELLS:
        raise ValueError("Expected a registered continuation policy and perturbation")
    if worker:
        if argv[argv.index("--job")+1] not in JOBS:
            raise ValueError("Expected independent orders")
        with installed(method):
            return benchmark.main(argv)
    with audit_context(method) as batch:
        return batch.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
