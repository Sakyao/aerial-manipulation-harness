"""Load Skill descriptions and bind declarative tool workflows."""

from dataclasses import dataclass
from importlib.resources.abc import Traversable
import re
from string import Formatter

import yaml

from .contracts import Stage


@dataclass(frozen=True)
class Skill:
    description: str
    instructions: str
    workflow: dict


def load_catalogue(root: Traversable) -> dict[str, Skill]:
    entries = []
    for directory in root.iterdir():
        source = directory / "SKILL.md"
        if not directory.is_dir() or not source.is_file():
            continue
        opening, _, rest = source.read_text(encoding="utf-8").partition("\n")
        metadata_text, separator, instructions = rest.partition("\n---\n")
        if opening != "---" or not separator or not instructions.strip():
            raise ValueError(f"{source}: expected YAML frontmatter followed by Markdown instructions")
        metadata = _read_mapping(metadata_text, source.name)
        name = metadata.get("name")
        if (name != directory.name or len(directory.name) > 64
                or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", directory.name)):
            raise ValueError(f"{source}: skill name must match its directory")
        description = metadata.get("description")
        if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
            raise ValueError(f"{source}: description must contain 1 to 1024 characters")
        attributes = _mapping(metadata.get("metadata", {}), "skill metadata")
        order = int(attributes.get("harness-order", "100"))
        workflow_file = directory / "workflow.yaml"
        workflow = _read_mapping(workflow_file.read_text(encoding="utf-8"), workflow_file.name)
        runtime_id = name.replace("-", "_")
        if runtime_id == "unsupported":
            raise ValueError(f"{source}: unsupported is a reserved skill ID")
        entries.append((order, runtime_id, Skill(description.strip(), instructions.strip(), workflow)))
    if not entries:
        raise ValueError("No Skill definitions were found")
    return {name: skill for _, name, skill in sorted(entries, key=lambda entry: entry[:2])}


def bind_workflow(skill: Skill, args: dict) -> tuple[Stage, ...]:
    if not isinstance(args, dict):
        raise ValueError("Skill arguments must be an object")
    values = {}
    for name, definition in _mapping(skill.workflow.get("inputs", {}), "workflow inputs").items():
        rule = _mapping(definition, f"input {name}")
        if not _matches(rule.get("when", {}), values):
            continue
        value = args.get(name, rule.get("default"))
        values[name] = _bind_input(name, value, rule)
    if args.keys() - values.keys():
        raise ValueError("Unknown or inactive skill input")

    definitions = skill.workflow.get("stages")
    if not isinstance(definitions, list):
        raise ValueError("Workflow stages must be a list")
    stages = []
    for definition in definitions:
        step = _mapping(definition, "stage")
        if not _matches(step.get("when", {}), values):
            continue
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            raise ValueError("Each workflow stage must name a tool")
        params = {key: _resolve(value, values) for key, value in _mapping(step.get("args", {}), "stage args").items()}
        recovery = step.get("on_miss")
        if recovery is not None and (tool != "locate" or recovery != "search"):
            raise ValueError("Only locate stages can declare on_miss: search")
        stages.append(Stage(tool, params, recovery))
    if not stages:
        raise ValueError("No workflow stages matched the arguments")
    return tuple(stages)


def _read_mapping(source: str, location: str) -> dict:
    try:
        return _mapping(yaml.safe_load(source), location)
    except yaml.YAMLError as error:
        raise ValueError(f"{location}: invalid YAML") from error


def _mapping(value, location: str) -> dict:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{location} must be a mapping with string keys")
    return value


def _matches(when, values: dict) -> bool:
    for name, expected in _mapping(when, "workflow condition").items():
        if name not in values:
            raise ValueError(f"Condition refers to unavailable input {name}")
        if type(values[name]) is not type(expected) or values[name] != expected:
            return False
    return True


def _bind_input(name: str, value, rule: dict):
    kind = rule.get("type")
    if kind == "visual_label":
        if isinstance(value, str) and 1 <= len(value.strip()) <= 150:
            return value.strip()
        raise ValueError(f"{name} must be a short visual description")
    if kind == "boolean":
        if type(value) is bool:
            return value
        raise ValueError(f"{name} must be a boolean")
    if kind == "choice":
        choices = rule.get("choices")
        if not isinstance(choices, list) or not all(isinstance(choice, str) for choice in choices):
            raise ValueError(f"{name} must declare its available choices")
        if isinstance(value, str) and value in choices:
            return value
        raise ValueError(rule.get("error", f"{name} must be one of {', '.join(choices)}"))
    raise ValueError(f"{name}: unsupported input type {kind!r}")


def _resolve(value, values: dict):
    if value is None or type(value) in (bool, float, int):
        return value
    if not isinstance(value, str):
        raise ValueError("Tool arguments must be scalar values")
    reference = re.fullmatch(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", value)
    if reference and reference[1] in values:
        return values[reference[1]]
    parts = []
    for text, field, spec, conversion in Formatter().parse(value):
        parts.append(text)
        if field is None:
            continue
        if field not in values or conversion or (spec and not re.fullmatch(r"\.[0-9]+", spec)):
            raise ValueError(f"Unsupported workflow argument reference {field!r}")
        parts.append(format(str(values[field]), spec))
    return "".join(parts)
