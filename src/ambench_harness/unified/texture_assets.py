"""Resolve packaged materials into a stable, byte-identical USD asset root."""
from hashlib import sha256
import os
from pathlib import Path
import re


BUNDLED = Path(__file__).resolve().parent / "textures"


def texture_path(name):
    """An external root may preserve absolute USD references across deployments."""
    if Path(name).name != name or not name.endswith("_1k.jpg"):
        raise ValueError("Expected a bundled texture basename")
    bundled = BUNDLED / name
    configured = os.environ.get("AMBENCH_TEXTURES")
    if not configured:
        return bundled
    root = Path(configured)
    if not root.is_absolute():
        raise ValueError("AMBENCH_TEXTURES must be an absolute path")
    other = root.resolve(strict=True) / name
    if other.is_symlink() or not other.is_file() or (
            sha256(other.read_bytes()).digest() != sha256(bundled.read_bytes()).digest()):
        raise ValueError(f"Bundled texture mismatch for {name}")
    return other


def check_texture_references(layer):
    """Fail before model or Kit startup if a stored layer would be written differently."""
    for ref in set(re.findall(rb"@([^@\r\n]+_1k\.jpg)@", layer.read_bytes())):
        path = Path(ref.decode("utf-8"))
        if (BUNDLED / path.name).is_file() and texture_path(path.name) != path:
            raise ValueError("Frozen scene uses a different texture path. "
                             "Set AMBENCH_TEXTURES to the original, byte-identical texture directory.")
