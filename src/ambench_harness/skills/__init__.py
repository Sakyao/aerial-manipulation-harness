"""Discover and bind declarative skills."""
from importlib.resources import files

from .loader import bind_workflow, load_catalogue

_SKILLS = load_catalogue(files(__package__))
SKILL_DESCRIPTIONS = {name: skill.description for name, skill in _SKILLS.items()}
SKILL_DESCRIPTIONS["unsupported"] = "The instruction requires a capability outside the catalogue."


def bind_skill(skill, args):
    return bind_workflow(_SKILLS[skill], args)
