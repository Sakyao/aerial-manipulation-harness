"""Shared side-entry policy. Experts supply observation stations and withdrawal axes."""
from . import cloud_execution, cloud_grasp

SELECTORS = tuple(cloud_grasp.POLICIES)


def perception(selector):
    if selector not in SELECTORS:
        raise ValueError("Unknown side grasp selector")
    return cloud_execution.PERCEPTION


def cycle(model, case, report, index, selector, move, observe, *, replay_command=None):
    """One measured observation. A refusal is terminal for this pickup."""
    if selector not in SELECTORS:
        raise ValueError("Unknown side grasp selector")
    return cloud_execution.cycle(model, case, report, index, selector, move, observe, replay_command)
