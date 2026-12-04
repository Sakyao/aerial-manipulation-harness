"""Withdraw after release when the environment's task contract calls for it."""

import numpy as np

from .contracts import Step


def register(registry):
    registry.register("retreat", "native", "Move up from the released object.", retreat,
                      available=lambda args, context: not context.holding)


def retreat(args, context):
    goal = context.observation.pose.copy()
    goal[2] += 0.20
    goal[-1] = context.jaw
    return [Step(goal, speed=0.20)]
