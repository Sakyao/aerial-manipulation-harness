"""Reuse exact frozen model outputs without calling a server or reusing a grasp."""
from hashlib import sha256
from pathlib import Path
import shutil


FILES = {"points": ("responses.json", "pointing.json"),
         "masks": ("predictions.json", "segments.json")}


def checksums(root, kinds):
    """Hash only the declared prediction/score pairs, never a user-supplied file list."""
    files = {}
    for kind in kinds:
        folder = root / kind
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Missing or linked frozen perception folder")
        for name in FILES[kind]:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing or linked frozen perception file")
            files[f"{kind}/{name}"] = sha256(path.read_bytes()).hexdigest()
    return files


def register(source, steps):
    kinds = [s["kind"] for s in steps if s["kind"] in FILES]
    if source.is_symlink() or "points" not in kinds:
        raise ValueError("Expected a source batch with pointing results")
    return dict(source=str(source.resolve()), files=checksums(source, kinds))


def enabled(step, opts):
    return step["kind"] in FILES and "frozen_perception" in opts


def copy_step(root, kind, receipt):
    """The regular verifier will then re-derive questions, masks, errors and scores."""
    source = Path(receipt["source"])
    expected = {f"{kind}/{name}": receipt["files"][f"{kind}/{name}"] for name in FILES[kind]}
    if checksums(source, [kind]) != expected:
        raise ValueError("Frozen perception changed after registration")
    (root / kind).mkdir(exist_ok=False)
    for name in FILES[kind]:
        shutil.copyfile(source / kind / name, root / kind / name)
    if checksums(root, [kind]) != expected:
        raise ValueError("Frozen perception changed while copying")
