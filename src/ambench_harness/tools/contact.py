"""Move along a measured surface normal to make contact."""

from ._native import has_target, register_native


def register(registry):
    register_native(
        registry, "contact", "Contact the target along its measured normal with a short stroke.",
        available=has_target,
    )
