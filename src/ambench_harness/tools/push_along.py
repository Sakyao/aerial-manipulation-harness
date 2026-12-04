"""Push along the axis of a measured linear guide."""

from ._native import has_guide, register_native


def register(registry):
    register_native(
        registry, "push_along", "Push along a measured guide from the current contact pose.",
        operation="slide", available=has_guide,
    )
