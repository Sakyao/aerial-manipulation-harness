"""Decision interfaces shared by X650 skills. Judges are kept in evaluation/."""
from types import MappingProxyType

from ...agent.harness import PHASES
from . import search, perception, navigation, operation, recovery


MODULES = (search, perception, navigation, operation, recovery)
STAGES = MappingProxyType({module.STAGE.name: module.STAGE for module in MODULES})
if tuple(STAGES) != PHASES or len(MODULES) != len(STAGES):
    raise RuntimeError("Each Harness phase must be bound once")
TOOLS = tuple(tool for stage in STAGES.values() for tool in stage.tools)
