"""Register the native motion tools needed by the skills."""
from . import contact, extract, place, push_along, retreat
from .contracts import Step, ToolContext, ToolUnavailable
from .registry import ToolRegistry


def make_builtin_registry():
    registry = ToolRegistry()
    for module in (contact, extract, place, push_along, retreat):
        module.register(registry)
    return registry
