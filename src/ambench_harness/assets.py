"""Resolve unchanged USD payloads against an optional local asset cache."""

from hashlib import file_digest
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


def cached_path(asset: str, root: Path) -> Path | None:
    """Match a complete origin path, or the fixed SimReady props cache prefix."""
    uri = urlsplit(asset)
    if uri.scheme not in ("http", "https") or not uri.hostname or uri.query or uri.fragment:
        return None
    relative = PurePosixPath(unquote(uri.path).lstrip("/"))
    if not relative.parts or ".." in relative.parts:
        return None
    candidates = [root / "isaac" / uri.hostname / Path(relative)]
    prefix = ("Assets", "simready_content", "common_assets", "props")
    if uri.hostname == "omniverse-content-staging.s3.us-west-2.amazonaws.com" and relative.parts[:4] == prefix:
        candidates.append(root / "simready_props" / Path(*relative.parts[4:]))
    return next((path for path in candidates if path.is_file()), None)


def use_cached_assets(config, root: Path, output: Path) -> list[dict]:
    """Copy USD wrappers only when a remote payload can use its local cache."""
    from pxr import Sdf, UsdUtils

    if not root.is_dir():
        raise FileNotFoundError(f"AM-Bench asset cache was not found at {root}")
    remaps = {}
    wrappers = {}
    for field in vars(config).values():
        for asset in field if isinstance(field, (list, tuple)) else (field,):
            spawn = getattr(asset, "spawn", None)
            source_path = getattr(spawn, "usd_path", None)
            if not isinstance(source_path, str):
                continue
            if source_path not in wrappers:
                direct = cached_path(source_path, root)
                replacements = {}

                def resolve(path):
                    local = cached_path(path, root)
                    if local is not None:
                        replacements[path] = local
                        return str(local)
                    return Sdf.ComputeAssetPathRelativeToLayer(source, path)

                if direct is not None:
                    replacements[source_path] = direct
                    wrappers[source_path] = str(direct)
                elif Path(source_path).is_file():
                    source = Sdf.Layer.FindOrOpen(source_path)
                    if source is not None:
                        layer = Sdf.Layer.CreateAnonymous("asset.usda")
                        layer.TransferContent(source)
                        UsdUtils.ModifyAssetPaths(layer, resolve)
                        if replacements:
                            output.mkdir(parents=True, exist_ok=True)
                            wrapper = output / f"{len(wrappers)}-{Path(source_path).stem}.usda"
                            if not layer.Export(str(wrapper)):
                                raise OSError(f"Could not export USD wrapper {wrapper}")
                            wrappers[source_path] = str(wrapper)
                wrappers.setdefault(source_path, source_path)
                remaps.update(replacements)

            if wrappers[source_path] != source_path:
                asset.spawn = spawn.replace(usd_path=wrappers[source_path])

    records = []
    for uri, path in sorted(remaps.items()):
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        records.append({"original_uri": uri, "local_path": str(path), "sha256": digest})
    return records
