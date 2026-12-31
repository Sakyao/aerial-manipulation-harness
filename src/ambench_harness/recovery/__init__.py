"""Blind recovery from a verified physical state, separate from live re-grasp."""

PROTOCOL = "v5_recovery_v1"
SCENARIOS = {
    # Private scenario -> nominal handoff, ground-truth class.
    "after_pick": ("transport", "normal"),
    "missed_pick": ("transport", "empty"),
    "failed_approach": ("transport", "approach"),
    "after_transport": ("place", "normal"),
    "off_target": ("place", "misaligned"),
}
MAX_DECISIONS = 24
