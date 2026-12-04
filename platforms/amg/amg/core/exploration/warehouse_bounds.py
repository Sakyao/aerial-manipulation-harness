"""Warehouse bounds derived from the generated SceneBlox USD.

The scene root contains cameras, lights, end caps and a very large building-center
reference. Taking the stage or root bounding box directly is therefore meaningless.
The exploration box is instead the union of the modular floor/shelf tiles, which is the
actual traversable footprint of the warehouse.

USD is opened in a short-lived child interpreter on purpose. Importing pxr before
IsaacSim starts the Kit app loads the standalone USD libraries and makes the Kit USD
extensions fail to initialize.
"""

import glob
import json
import os
import subprocess
import sys


class WarehouseBounds:
    MODULE_PREFIXES = ("empty_", "single_shelf_", "double_shelf_")
    EXCLUDED_PREFIXES = ("building_center_", "building_end_", "end_close")
    MARGIN = 0.6
    Z_MIN = 0.6
    Z_MAX = 3.6
    FALLBACK_MIN = [-17.5, -17.0, 1.6]
    FALLBACK_MAX = [-3.0, 0.5, 3.4]
    CHILD_TIMEOUT = 90.0

    @classmethod
    def fromScenes(cls, scenesDir, margin=None):
        paths = sorted(glob.glob(
            os.path.join(scenesDir, "**", "scene_*.usd"), recursive=True))
        if not paths:
            print("[explore] no scene USD under {}; using legacy box".format(scenesDir),
                  flush=True)
            return list(cls.FALLBACK_MIN), list(cls.FALLBACK_MAX)
        index = int(os.environ.get("AMG_SCENE_INDEX", "0"))
        return cls.fromUsd(paths[index % len(paths)], margin=margin)

    @classmethod
    def fromUsd(cls, scenePath, margin=None):
        raw = cls.readUsdBounds(scenePath)
        if raw is None:
            return list(cls.FALLBACK_MIN), list(cls.FALLBACK_MAX)
        lower, upper = raw
        inset = float(cls.MARGIN if margin is None else margin)
        boxMin = [lower[0] + inset, lower[1] + inset, float(cls.Z_MIN)]
        boxMax = [upper[0] - inset, upper[1] - inset, float(cls.Z_MAX)]
        if any(boxMin[axis] >= boxMax[axis] for axis in range(2)):
            print("[explore] derived USD bounds collapsed; using legacy box", flush=True)
            return list(cls.FALLBACK_MIN), list(cls.FALLBACK_MAX)
        print("[explore] USD bounds {}..{} from {}".format(
            [round(value, 2) for value in boxMin],
            [round(value, 2) for value in boxMax], scenePath), flush=True)
        return boxMin, boxMax

    @classmethod
    def readUsdBounds(cls, scenePath):
        script = (
            "import json, sys\n"
            "from pxr import Usd, UsdGeom\n"
            "path = sys.argv[1]\n"
            "prefixes = ('empty_', 'single_shelf_', 'double_shelf_')\n"
            "excluded = ('building_center_', 'building_end_', 'end_close')\n"
            "stage = Usd.Stage.Open(path)\n"
            "root = stage.GetDefaultPrim()\n"
            "cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])\n"
            "lower = None\n"
            "upper = None\n"
            "for prim in root.GetChildren():\n"
            "    name = prim.GetName()\n"
            "    if name.startswith(excluded) or not name.startswith(prefixes):\n"
            "        continue\n"
            "    try:\n"
            "        bound = cache.ComputeWorldBound(prim).ComputeAlignedBox()\n"
            "        bmin = [float(v) for v in bound.GetMin()]\n"
            "        bmax = [float(v) for v in bound.GetMax()]\n"
            "    except Exception:\n"
            "        continue\n"
            "    if not all(abs(v) < 1.0e5 for v in bmin + bmax):\n"
            "        continue\n"
            "    if lower is None:\n"
            "        lower = bmin[:2]\n"
            "        upper = bmax[:2]\n"
            "    else:\n"
            "        for axis in range(2):\n"
            "            lower[axis] = min(lower[axis], bmin[axis])\n"
            "            upper[axis] = max(upper[axis], bmax[axis])\n"
            "print(json.dumps({'lower': lower, 'upper': upper}))\n"
        )
        try:
            completed = subprocess.run(
                [sys.executable, "-c", script, scenePath],
                capture_output=True, text=True, timeout=cls.CHILD_TIMEOUT)
        except Exception as exc:
            print("[explore] USD bounds subprocess failed: {}".format(exc), flush=True)
            return None
        if completed.returncode != 0:
            message = completed.stderr.strip().splitlines()
            print("[explore] USD bounds subprocess failed: {}".format(
                message[-1] if message else completed.returncode), flush=True)
            return None
        payload = None
        for line in reversed(completed.stdout.strip().splitlines()):
            try:
                candidate = json.loads(line)
            except Exception:
                continue
            if isinstance(candidate, dict) and "lower" in candidate:
                payload = candidate
                break
        if payload is None or payload.get("lower") is None:
            print("[explore] no usable warehouse modules in {}; using legacy box".format(
                scenePath), flush=True)
            return None
        return payload["lower"], payload["upper"]