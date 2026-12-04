"""Shared simulation runtime for both benchmark workers."""

from importlib.metadata import PackageNotFoundError, version


def installed_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("isaacsim", "isaaclab"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def check_runtime() -> None:
    required = {"isaacsim": "6.1", "isaaclab": "3.0"}
    for name, installed in installed_versions().items():
        series = required[name]
        if installed != series and not (installed and installed.startswith(f"{series}.")):
            raise SystemExit(f"Expected {name} {series}.x in ISAACLAB_PYTHON, found {installed or 'missing'}.")
