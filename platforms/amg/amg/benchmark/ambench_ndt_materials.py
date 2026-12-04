"""Inspect the composed warehouse surfaces around the NDT flight corridor."""

import json
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def _asset_value(value: Sdf.AssetPath) -> dict:
    return {"authored": value.path, "resolved": value.resolvedPath or None}


def _shader_inputs(material: UsdShade.Material) -> list[dict]:
    nodes = list(Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies()))
    visited = set()
    report = []
    while nodes:
        prim = nodes.pop()
        path = str(prim.GetPath())
        if path in visited:
            continue
        visited.add(path)
        node = UsdShade.ConnectableAPI(prim)
        if not node:
            continue
        connections = {}
        for port in [*node.GetInputs(), *node.GetOutputs()]:
            sources, _ = port.GetConnectedSources()
            nodes.extend(source.source.GetPrim() for source in sources)
            if sources:
                connections[port.GetFullName()] = [
                    {"prim": str(source.source.GetPrim().GetPath()), "port": str(source.sourceName)}
                    for source in sources
                ]
        assets, colors = {}, {}
        for attr in prim.GetAttributes():
            if attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                value = attr.Get()
                if value is not None and value.path:
                    assets[attr.GetName()] = _asset_value(value)
            elif attr.GetName().startswith("inputs:") and str(attr.GetTypeName()) in ("color3f", "color4f"):
                value = attr.Get()
                if value is not None:
                    colors[attr.GetName()] = list(value)
        if assets or colors or connections or prim.IsA(UsdShade.Shader):
            report.append({"prim": path, "asset_inputs": assets, "color_inputs": colors, "connections": connections})
    return sorted(report, key=lambda node: node["prim"])


def _bindings(prim: Usd.Prim, materials: dict) -> dict:
    results = {}
    binding = UsdShade.MaterialBindingAPI(prim)
    for purpose in (UsdShade.Tokens.full, UsdShade.Tokens.preview):
        material, relationship = binding.ComputeBoundMaterial(purpose)
        if not material:
            results[str(purpose)] = None
            continue
        path = str(material.GetPath())
        results[str(purpose)] = {"material": path, "relationship": str(relationship.GetPath())}
        if path not in materials:
            materials[path] = _shader_inputs(material)
    return results


def _uv_info(prim: Usd.Prim) -> dict:
    result = {}
    mesh = UsdGeom.Mesh(prim)
    expected = {"constant": 1}
    if mesh:
        expected.update(
            vertex=len(mesh.GetPointsAttr().Get() or []),
            uniform=len(mesh.GetFaceVertexCountsAttr().Get() or []),
            faceVarying=len(mesh.GetFaceVertexIndicesAttr().Get() or []),
        )
        expected["varying"] = expected["vertex"]
    for primvar in UsdGeom.PrimvarsAPI(prim).FindPrimvarsWithInheritance():
        name = str(primvar.GetPrimvarName())
        if "texcoord" not in str(primvar.GetTypeName()).lower() and not name.lower().startswith(("st", "uv")):
            continue
        value = primvar.Get()
        if value is None:
            continue
        values = np.asarray(value)
        if values.ndim != 2 or values.shape[1] != 2:
            continue
        indices = primvar.GetIndices() if primvar.IsIndexed() else None
        finite = bool(values.size and np.isfinite(values).all())
        interpolation = str(primvar.GetInterpolation())
        result[name] = {
            "interpolation": interpolation,
            "value_count": len(values),
            "index_count": None if indices is None else len(indices),
            "expected_element_count": expected.get(interpolation),
            "indices_in_range": None if indices is None else all(0 <= i < len(values) for i in indices),
            "finite": finite,
            "uv_min": values.min(axis=0).tolist() if finite else None,
            "uv_max": values.max(axis=0).tolist() if finite else None,
        }
    return result


def warehouse_material_report(stage: Usd.Stage, scene_path: str, marker_w: np.ndarray) -> dict:
    """Report bindings, source layers, textures and UVs of visible local geometry."""
    root = stage.GetPrimAtPath(scene_path)
    if not root:
        raise RuntimeError(f"NDT warehouse prim does not exist: {scene_path}")
    x, y, z = marker_w
    min_corner = np.array([x - 3.2, y - 5.5, -0.15])
    max_corner = np.array([x + 0.44, y + 5.5, z + 1.6])
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    selected, materials = [], {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        geometry = UsdGeom.Gprim(prim)
        if not geometry or geometry.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if geometry.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        bounds = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        lower, upper = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
        if bounds.IsEmpty() or np.any(lower > max_corner) or np.any(upper < min_corner):
            continue
        binding = UsdShade.MaterialBindingAPI(prim)
        selected.append({
            "prim": str(prim.GetPath()),
            "source_layers": list(dict.fromkeys(spec.layer.identifier for spec in prim.GetPrimStack())),
            "bounds_m": [lower.tolist(), upper.tolist()],
            "collision": prim.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
            "bindings": _bindings(prim, materials),
            "material_subsets": [
                {
                    "prim": str(subset.GetPath()),
                    "face_count": len(subset.GetIndicesAttr().Get() or []),
                    "bindings": _bindings(subset.GetPrim(), materials),
                }
                for subset in binding.GetMaterialBindSubsets()
            ],
            "uvs": _uv_info(prim),
        })
    return {
        "warehouse_prim": scene_path,
        "inspection_bounds_m": [min_corner.tolist(), max_corner.tolist()],
        "default_ground_present": bool(stage.GetPrimAtPath("/World/ground")),
        "mesh_count": len(selected),
        "surfaces": selected,
        "materials": materials,
    }


def write_ndt_material_report(env, output: Path) -> None:
    """Write an opt-in asset diagnostic outside the policy and score streams."""
    from isaaclab.sim import get_current_stage

    from amg.benchmark.ambench_contract import as_numpy

    stage = get_current_stage()
    origin = as_numpy(env.scene.env_origins[0])
    marker = origin + np.asarray(env.cfg.marker_translation)
    report = warehouse_material_report(stage, f"{env.scene.env_prim_paths[0]}/Scene", marker)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ambench] wrote {output} ({report['mesh_count']} surfaces)", flush=True)
