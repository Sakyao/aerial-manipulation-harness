"""Convert the vendor URDF without fixing the base or discarding sensor frames."""
from pathlib import Path


def convert(model, directory):
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from pxr import Usd, UsdPhysics

    config = UrdfConverterCfg(asset_path=str(model.path), usd_dir=str(directory),
                              fix_base=False, merge_fixed_joints=False, self_collision=False,
                              joint_drive=None, collision_from_visuals=False, robot_type="Aerial",
                              run_multi_physics_conversion=False, run_asset_transformer=False)
    path = Path(UrdfConverter(config).usd_path)
    stage = Usd.Stage.Open(str(path))
    links = {p.GetName() for p in stage.Traverse()}
    missing = set(model.fk()) - links
    if missing:
        raise ValueError(f"Missing imported links: {sorted(missing)}")
    mass = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.
               for p in stage.Traverse() if p.HasAPI(UsdPhysics.MassAPI))
    if abs(mass - model.mass) > 1e-4:
        raise ValueError(f"USD mass {mass} disagrees with URDF {model.mass}")
    print(f"X650 import {path} mass={mass:.4f} kg, all {len(model.fk())} URDF frames present")
    return str(path)
