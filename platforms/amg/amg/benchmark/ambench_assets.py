"""Local asset overrides for the AMG AM-Bench runner."""

from pathlib import Path


ISAAC_SIM_61_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1"
SIMREADY_PROPS = {
    "lemon_object_cfg": "lemon_01/lemon_01.usd",
    "lime_object_cfg": "lime01/lime01.usd",
    "table_object_cfg": "cline/cline.usd",
}
CONTAINER_NAME = "Container_B06_40x30x17cm_PR_V_NVD_01.usd"


def _rewrite_payload(source_path: str, old_suffix: str, local_path: Path, output: Path) -> str:
    """Copy a wrapper layer and resolve its original payload to the local asset."""
    from pxr import Sdf, UsdUtils

    source = Sdf.Layer.FindOrOpen(source_path)
    if source is None:
        raise FileNotFoundError(f"Could not open the AM-Bench USD wrapper at {source_path}")
    layer = Sdf.Layer.CreateAnonymous(output.name)
    layer.TransferContent(source)
    replaced = False

    def replace(asset_path: str) -> str:
        nonlocal replaced
        if asset_path.endswith(f"/{old_suffix}"):
            replaced = True
            return str(local_path)
        return Sdf.ComputeAssetPathRelativeToLayer(source, asset_path)

    UsdUtils.ModifyAssetPaths(layer, replace)
    if not replaced:
        raise ValueError(f"Expected payload {old_suffix} in {source_path}")
    if not layer.Export(str(output)):
        raise OSError(f"Could not write the AM-Bench USD wrapper at {output}")
    return str(output)


def apply_lemon_assets(cfg, output: Path, *, props_dir: Path | None, container_usd: Path | None) -> None:
    """Keep the task's wrapper USDs and swap only their external dependencies."""
    if props_dir is not None:
        for name, relative_path in SIMREADY_PROPS.items():
            asset = getattr(cfg, name)
            wrapper = output / f"{name}.usda"
            path = _rewrite_payload(asset.spawn.usd_path, relative_path, props_dir / relative_path, wrapper)
            asset.spawn = asset.spawn.replace(usd_path=path)
        for lime in cfg.lime_object_cfgs:
            lime.spawn = lime.spawn.replace(usd_path=cfg.lime_object_cfg.spawn.usd_path)
    if container_usd is not None:
        asset = cfg.container_object_cfg
        path = _rewrite_payload(asset.spawn.usd_path, CONTAINER_NAME, container_usd, output / "container.usda")
        asset.spawn = asset.spawn.replace(usd_path=path)
