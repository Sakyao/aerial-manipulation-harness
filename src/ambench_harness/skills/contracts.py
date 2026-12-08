from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    tool: str
    args: dict
    recovery: str | None = None
