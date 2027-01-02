"""Policy-owned, bounded choices. No simulator, filesystem, model or judge imports."""
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Callable

PHASES = ("search", "perception", "navigation", "operation", "recovery")


@dataclass(frozen=True)
class Backend:
    name: str
    description: str
    run: Callable
    requires: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Tool:
    phase: str
    name: str
    backends: tuple[Backend, ...]


@dataclass(frozen=True)
class Stage:
    """A reusable decision interface. Success criteria belong to the independent judge."""
    name: str
    title: str
    public_input: str
    output: str
    tools: tuple[Tool, ...]

    def __post_init__(self):
        if self.name not in PHASES or not all((self.title, self.public_input, self.output)):
            raise ValueError("Invalid phase interface")
        if not self.tools or any(tool.phase != self.name for tool in self.tools):
            raise ValueError("Misplaced phase tool")


def backend(name, description, *requirements):
    """Bind a public method name to the skill's validated execution callback."""
    def run(*, execute):
        return execute(name)
    return Backend(name, description, run, frozenset(requirements))


@dataclass(frozen=True)
class Skill:
    name: str
    # A skill can revisit a tool, including when several sources are requested.
    tools: tuple[str, ...]


class Registry:
    """A single source of truth for the advertised and executable capabilities."""

    def __init__(self, tools, skills):
        def index(items):
            entries = {}
            for entry in items:
                if not entry.name.isidentifier() or entry.name in entries or entry.name == "stop":
                    raise ValueError("Duplicate or invalid capability")
                entries[entry.name] = entry
            if not entries:
                raise ValueError("Empty catalog")
            return MappingProxyType(entries)

        self.tools = index(tools)
        self.skills = index(skills)
        for tool in self.tools.values():
            if tool.phase not in PHASES or len(tool.backends) > 20:
                raise ValueError("Unknown phase or excessive tool menu")
            for backend in index(tool.backends).values():
                if not callable(backend.run) or not backend.description.strip():
                    raise ValueError("Missing implementation")
        for skill in self.skills.values():
            if not skill.tools or len(set(skill.tools)) != len(skill.tools) or set(skill.tools)-self.tools.keys():
                raise ValueError("Invalid skill bindings")

    def available(self, skill, tool, channels):
        if skill not in self.skills or tool not in self.skills[skill].tools:
            raise ValueError("Tool outside selected skill")
        return tuple(b for b in self.tools[tool].backends if b.requires <= channels)

    def catalog(self):
        return {phase: {t.name: {b.name: b.description for b in t.backends}
                        for t in self.tools.values() if t.phase == phase} for phase in PHASES}


class Declined(ValueError):
    """Policy-level terminal event. Never trigger a replacement call on this exception."""


class Harness:
    """One instance per public order, including all subsequent views of its objects.

    The model is only allowed to return a menu letter. Positional data, actuator
    limits, dispatch functions and all safety checks stay outside its authority.
    """

    def __init__(self, registry, skill, instruction, ask, *, budget):
        if (skill not in registry.skills or type(instruction) is not str or
                not 0 < len(instruction.strip()) <= 500 or not callable(ask)
                or type(budget) is not int or not 0 < budget <= 64):
            raise ValueError("Invalid public skill or budget")
        self.registry, self.skill, self.instruction = registry, skill, instruction
        self.ask, self.remaining, self.trace = ask, budget, []
        self.stopped = False

    def dispatch(self, tool, rgb, *, channels, evidence="", **inputs):
        if self.stopped:
            raise Declined("policy_already_stopped")
        available = self.registry.available(self.skill, tool, frozenset(channels))
        if not available or not self.remaining:
            self.stopped = True
            raise Declined("missing_tool_inputs" if not available else "tool_budget")
        if type(evidence) is not str or len(evidence) > 240:
            raise ValueError("Invalid observation summary")
        options = {chr(65+i): b for i, b in enumerate(available)}
        menu = " ".join(f"{k} = {b.description}." for k,b in options.items())
        history = ", ".join(f"{e['tool']}={e['backend']}" for e in self.trace[-3:])
        prompt = (f"Robot wrist. Work order: {self.instruction}\nSkill: {self.skill}. "
                  f"Previous tools: {history or 'none'}. {evidence}\n"
                  f"Choose a method for {tool} only. This image shows the current step, not the whole task. "
                  f"{menu} X = abort for a definite contradiction or no valid option. "
                  f"Reply with exactly one letter: {', '.join(options)}, X.")
        if len(prompt) > 2000:
            raise ValueError("Tool question too long")
        self.remaining -= 1
        label = "tool_" + str(len(self.trace)+1)
        raw = self.ask(label, prompt, rgb)
        if type(raw) is not str:
            raise ValueError("Missing model reply")
        answer = raw.strip()
        selected = options.get(answer)
        receipt = dict(label=label, phase=self.registry.tools[tool].phase, skill=self.skill,
                       tool=tool, available=[b.name for b in available],
                       backend=selected.name if selected else None, remaining=self.remaining,
                       rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                       prompt_sha256=sha256(prompt.encode()).hexdigest(), answer=raw)
        self.trace.append(receipt)
        if selected is None:
            self.stopped = True
            receipt["reason"] = "tool_declined" if answer == "X" else "invalid_tool_choice"
            raise Declined(receipt["reason"])
        # There is intentionally no exception-based fallback or second choice.
        return selected.run(**inputs)
