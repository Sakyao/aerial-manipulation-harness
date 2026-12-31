"""Discover and bind declarative skills."""
from importlib.resources import files

from .loader import bind_workflow, load_catalogue

_SKILLS = load_catalogue(files(__package__))
SKILL_DESCRIPTIONS = {name: skill.description for name, skill in _SKILLS.items()}
SKILL_DESCRIPTIONS["unsupported"] = "The instruction requires a capability outside the catalogue."


def bind_skill(skill, args, *, retreat_after_release=None):
    item = _SKILLS[skill]
    if retreat_after_release is not None and "retreat_after_release" in item.workflow.get("inputs", {}):
        if not isinstance(args, dict) or "retreat_after_release" in args:
            raise ValueError("The run configuration controls withdrawal after release")
        args = dict(args, retreat_after_release=retreat_after_release)
    return bind_workflow(item, args)
