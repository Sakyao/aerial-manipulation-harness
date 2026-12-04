"""Delegate placement to the AM-Bench native place operation."""
from ._native import holding_target, register_native


def register(registry):
    register_native(registry, "place", "Place the held object at the observed destination.",
                    available=holding_target)
