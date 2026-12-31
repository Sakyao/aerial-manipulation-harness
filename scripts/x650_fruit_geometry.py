"""A3 v1 archive audit. Change only XY containment in a shadow copy of the judge.

python scripts/x650_fruit_geometry.py --geometry GEOMETRY_A3_SHARD \
    [--mask MASK_A3_SHARD] [--asset /local/path/lemon_01.usd] [--first-only] --output NEW

Requires the benchmark replay dependencies and USD Python bindings. Does not run
Isaac Lab, alter a score, infer missing fruit, or measure cooked PhysX contact.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import export_x650_benchmark as export, x650_side_diagnostics as diagnostics
from ambench_harness.unified import missions
from ambench_harness.unified.stages import digest
from ambench_harness.unified.transfer import PlacementJudge
from ambench_harness.x650 import mask_study, side_score
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand

require, load = export._require, export._load
# The v1 archive uses a single SimReady collision source for every fruit. Undo
# the seed-specific world transform before checking the order and scale in nm.
SOURCE = "0f48ced68c6e0fb94b077d438c6d500e8808e6a9f9926099d1b9f3618c49ccc7"
DEST, HALF, RIM = missions.BIN
SIDES = ("-x", "+x", "-y", "+y")


def _equal(actual, expected, name, tol=1e-8):
    x = np.asarray(actual, float)
    require(x.shape == np.shape(expected) and np.allclose(x, expected, atol=tol, rtol=0),
            f"Unexpected {name}")


def _source(local):
    require(local.shape == (718, 3) and np.isfinite(local).all() and np.max(abs(local)) < .1,
            "Invalid v1 lemon vertex array")
    fingerprint = sha256(np.rint(local * 1e9).astype("<i8").tobytes()).hexdigest()
    require(fingerprint == SOURCE, "Different v1 lemon collision source, scale or point order")
    return fingerprint


def _asset(path):
    """Optionally compare real source points. Never follow paths in the archive."""
    from pxr import Gf, Usd, UsdGeom
    from ambench_harness.unified.scene import _fruit_physics, support_vertices

    require(path.is_file() and path.name == "lemon_01.usd", "Expected local lemon_01.usd")
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/World/lemon")
    require(prim.GetReferences().AddReference(str(path.resolve()), "/RootNode"), "Bad lemon reference")
    props = _fruit_physics(prim)
    require(props["collision"] == "convexDecomposition", "Different source approximation")
    _equal([props["static"], props["dynamic"]], [5., .9], "source material", 1e-6)
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(1.))
    vertices = support_vertices(prim, np.zeros(3))
    return dict(root_usd_sha256=digest(path), source_nm_sha256=_source(vertices), physics=props)


def _bin(layer):
    """Read authored collision cubes, without trying to resolve server references."""
    world, room = layer.GetPrimAtPath("/World"), layer.GetPrimAtPath("/World/Set")
    require(layer.pseudoRoot.GetInfo("metersPerUnit") == 1 and layer.pseudoRoot.GetInfo("upAxis") == "Z"
            and world and room and not any("xformOpOrder" in p.attributes for p in (world, room)),
            "Unexpected v1 USD units, up axis or parent transform")
    floors = [n for n in room.nameChildren.keys() if n.startswith("ReceiverFloor_")]
    require(len(floors) == 1, "Expected one collection bin")
    index = int(floors[0].split("_")[-1])
    bounds = []
    for i, prefix in enumerate(("ReceiverFloor", "Rim", "Rim", "Divider", "Divider")):
        cube = room.nameChildren[f"{prefix}_{index+i}"]
        attrs = cube.attributes
        require(cube.typeName == "Cube" and cube.active is not False and
                "PhysicsCollisionAPI" in cube.GetInfo("apiSchemas").GetAppliedItems() and
                ("physics:collisionEnabled" not in attrs or attrs["physics:collisionEnabled"].default)
                and list(attrs["xformOpOrder"].default) == ["xformOp:translate", "xformOp:scale"],
                "Expected enabled axis-aligned collision cube")
        pos = np.array(attrs["xformOp:translate"].default)
        half = np.array(attrs["xformOp:scale"].default)*attrs["size"].default/2
        require(np.all(half > 0), "Degenerate receiver")
        bounds.append((pos-half, pos+half))
    (floor_lo, floor_hi), yn, yp, xn, xp = bounds
    x, y, z = DEST
    inside = [xn[1][0], xp[0][0], yn[1][1], yp[0][1]]
    _equal(inside, [x-HALF, x+HALF, y-HALF, y+HALF], "bin inner walls")
    _equal(floor_hi[2], z, "floor elevation")
    require(np.all(floor_lo[:2] <= np.array(DEST[:2])-HALF+1e-8)
            and np.all(floor_hi[:2] >= np.array(DEST[:2])+HALF-1e-8), "Short bin floor")
    for (lo, hi), span in zip(bounds[1:], (0, 0, 1, 1)):
        _equal([lo[2], hi[2]], [z, z+RIM], "wall height")
        require(lo[span] <= DEST[span]-HALF+1e-8 and hi[span] >= DEST[span]+HALF-1e-8,
                "Short collection wall")
    return dict(inner_xy_m=np.array(inside).tolist(), floor_m=float(floor_hi[2]), rim_top_m=z+RIM)


def _fruit(prim, scene, name):
    refs = prim.referenceList.GetAppliedItems()
    require(len(refs) == 1 and refs[0].assetPath.endswith("/lemon_01/lemon_01.usd")
            and str(refs[0].primPath) == "/RootNode"
            and all(p.variantSelections["PhysicsVariant"] == "RigidBody"
                    for p in (prim, prim.nameChildren["lemon_01_inst"]))
            and list(prim.attributes["xformOpOrder"].default) == ["xformOp:transform"],
            "Wrong v1 fruit reference, transform or variant")
    _equal(prim.attributes["physics:mass"].default, .05, "mass")
    props = scene["fruit_physics"][name]
    require(props["collision"] == "convexDecomposition", "Unknown mesh approximation")
    _equal([props["static"], props["dynamic"]], [5., .9], "contact material", 1e-6)
    anchor = np.asarray(scene["anchors"][name])
    nominal = missions.rotation(scene["rotations"][name])
    transform = np.asarray(prim.attributes["xformOp:transform"].default)
    _equal(transform[:3, :3], nominal.as_matrix().T, "USD rotation or scale")
    _equal(transform[3, :3] + nominal.apply(anchor), scene["objects"][name], "landmark")
    vertices = np.asarray(scene["support_vertices"][name], dtype="<f8")
    local = nominal.inv().apply(vertices) + anchor
    key = _source(local)
    _equal((local.max(0)+local.min(0))/2, anchor, "fruit anchor")
    _equal(np.abs(nominal.as_matrix()) @ np.ptp(local, axis=0), scene["sizes"][name], "AABB")
    return dict(reference=refs[0].assetPath, approximation=props["collision"],
                source_nm_sha256=key, vertices_f64le_sha256=sha256(vertices.tobytes()).hexdigest(),
                size_local_mm=(1000*np.ptp(local, axis=0)).tolist(),
                size_nominal_mm=(1000*np.asarray(scene["sizes"][name])).tolist(),
                vertex_count=len(vertices), radius_mm=float(np.linalg.norm(vertices, axis=1).max()*1000))


def _evidence(folder, case, scene):
    from pxr import Sdf

    layer_name = case["scene"]+".usda"
    files = [layer_name, case["scene"]+".json", "scene.json", "case.json", "result.json", "states.npz"]
    hashes = {f:digest(folder/f) for f in files}
    require(hashes[layer_name] == scene["layer_sha256"]
            and hashes[case["scene"]+".json"] == hashes["scene.json"], "Scene provenance mismatch")
    require(case["job"] == "A3" and case["mode"] == "native" and case["receiver"] == "bin"
            and len(case["targets"]) == 3 and len(scene["objects"]) == 9
            and set(case["targets"]+case["protected_fruit"]) == set(scene["objects"]),
            "Expected a native three-fruit A3 trajectory")
    _equal(case["destination"], DEST, "destination")
    _equal(scene["destination"], DEST, "scene destination")
    layer = Sdf.Layer.OpenAsAnonymous(str(folder/layer_name))
    receiver = _bin(layer)
    fruits = {n:_fruit(layer.GetPrimAtPath(n), scene, n) for n in scene["objects"]}
    return dict(sha256=hashes, receiver=receiver, fruits=fruits)


def _geometry(point, relative, size, vertices):
    """Four signed distances to the vertical inner planes, in metres."""
    delta = point - DEST
    rotated = vertices @ relative.as_matrix().T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    extent = np.abs(relative.as_matrix()) @ (np.asarray(size)/2)
    aabb = np.stack((HALF+delta[:2]-extent[:2], HALF-delta[:2]-extent[:2]), axis=1)
    mesh = np.stack((HALF+delta[:2]+low[:2], HALF-delta[:2]-high[:2]), axis=1)
    return dict(aabb_m=float(aabb.min()), vertices_m=float(mesh.min()),
                wall=SIDES[mesh.argmin()], bottom_m=float(delta[2]+low[2]),
                top_m=float(delta[2]+high[2]), offset_m=delta.tolist(),
                aabb_walls_m=aabb.ravel().tolist(), vertices_walls_m=mesh.ravel().tolist())


class _VertexJudge(PlacementJudge):
    """Shadow scorer only. Keep the original support, clear and motion gates."""

    def conditions(self, point, tool):
        _, supported, clear = super().conditions(point, tool)
        self.frame = _geometry(point, self.attitude, self.size, self.vertices)
        _equal(self.clearance, self.frame["aabb_m"], "archived AABB judge")
        require(supported == (abs(self.frame["bottom_m"]) <= .016), "Support rule differs")
        self.clearance = self.frame["vertices_m"]
        return self.clearance >= 0, supported, clear


def _intervals(mask, first):
    """Inclusive global tick ranges, rebased from the beginning of open."""
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(i+first), int(j+first-1)] for i, j in changes.reshape(-1, 2)]


def _track(judge, events, tick, start):
    if judge.place_start is not None:
        events["last_anchor"] = start + round(judge.place_start*HZ)
    if judge.placed:
        events.setdefault("place_confirmed", tick)
    if judge.stable_since is not None:
        events["last_retreat_anchor"] = start + round(judge.stable_since*HZ)
    if judge.stages["place"]:
        events.setdefault("retreat_confirmed", tick)


def _replay(scene, data, trial, hand):
    """Both judges start at the same verified lower→open boundary."""
    name = trial["target"]
    pos = data[side_score.path_key(name)]
    center = side_score._center(scene, name, pos)
    attitude = Rotation.from_quat(pos[:, 3:])*missions.rotation(scene["rotations"][name]).inv()
    start, stop = trial["start_tick"], trial["stop_tick"]
    phases = data["phase"][start:stop]
    a, b = [start+int(np.flatnonzero(phases == p)[0]) for p in ("open", "retreat")]
    require(np.all(data["phase"][a:b] == "open") and np.all(data["phase"][b:stop] == "retreat")
            and all(trial["stages"][k] for k in ("grasp", "transport", "release"))
            and not trial["dropped_in_transit"], "Expected a complete post-transport interval")
    args = (dict(job="A3", destination=DEST), scene["sizes"][name], scene["support_vertices"][name])
    old, new = PlacementJudge(*args), _VertexJudge(*args)
    for j in (old, new):
        j.stages.update(grasp=True, transport=True)
    events = dict(open=a, open_end=b-1, retreat=b, final=stop-1)
    timings = dict(aabb={}, vertices={})
    frames = []
    for k in range(a, stop):
        tool = data["tcp"][k, [0, 1, 2, 6, 3, 4, 5]]
        width = float(data["fingers"][k].sum())
        for j, key in ((old, "aabb"), (new, "vertices")):
            j.attitude = attitude[k]
            j.observe(data["phase"][k], (k-start)/HZ, center[k], tool, width, hand)
            _track(j, timings[key], k, start)
        frame = dict(new.frame, tick=k, time_s=k/HZ, finger_travel_m=width)
        frames.append(frame)
        if old.stages["release"]:
            events.setdefault("release", k)
            if abs(frame["bottom_m"]) <= .016:
                events.setdefault("support_band", k)
            if frame["bottom_m"] <= .001:
                events.setdefault("bottom_le_1mm", k)
        for key in ("aabb", "vertices"):
            if frame[key+"_m"] < 0:
                events.setdefault(key+"_first_outside", k)
    require(old.stages["release"] and bool(old.placed) == trial["stages"]["place"]
            and old.disturbed == trial["disturbed_on_retreat"]
            and (bool(old.stages["place"] and not old.disturbed) if old.placed else None)
            == trial["stages"]["retreat"], "Official stage mismatch")
    _equal(old.clearance, trial["clearance_m"], "official final clearance")
    for key in ("aabb_m", "vertices_m", "bottom_m"):
        events[key+"_min"] = min(frames, key=lambda f:f[key])["tick"]
    intervals = {key+"_outside":_intervals([f[key+"_m"] < 0 for f in frames], a)
                 for key in ("aabb", "vertices")}
    intervals["support_band"] = _intervals([abs(f["bottom_m"]) <= .016 for f in frames], a)
    for key, ticks in timings.items():
        events.update({key+"_"+k:v for k, v in ticks.items()})
    samples = {label:frames[tick-a] for label, tick in events.items()}
    return dict(events=events, samples=samples, windows_inclusive=intervals,
                open_tail=diagnostics._tail(center, attitude, b-1),
                retreat_tail=diagnostics._tail(center, attitude, stop-1),
                vertex_place=bool(new.placed), vertex_disturbed=bool(new.disturbed),
                vertex_retreat=bool(new.stages["place"] and not new.disturbed) if new.placed else None)


def _retained(scene, data, tick, names):
    """Recheck every previously delivered fruit at the same end-of-cycle tick."""
    checks = {}
    for name in names:
        pose = data[side_score.path_key(name)][tick:tick+1]
        center = side_score._center(scene, name, pose)[0]
        relative = Rotation.from_quat(pose[0, 3:])*missions.rotation(scene["rotations"][name]).inv()
        g = _geometry(center, relative, scene["sizes"][name], np.asarray(scene["support_vertices"][name]))
        checks[name] = dict(g, retained=g["vertices_m"] >= 0 and abs(g["bottom_m"]) <= .016)
    return checks


def _cycles(scene, data, result, hand, first_only):
    rows, delivered = [], []
    same_prefix = True
    cycles = result["cycles"][:1] if first_only else result["cycles"]
    for i, trial in enumerate(cycles, 1):
        row = dict(fruit=i, target=trial["target"], original_outcome=trial["outcome"],
                   original_success=trial["success"], original_stages=trial["stages"],
                   original_hold_s=trial["continuous_hold_s"],
                   original_extraction_m=trial["max_extraction_m"], replay=None,
                   protected_moved=trial["protected_fruit_moved"], same_prefix=same_prefix,
                   vertex_delivery=None)
        checks = _retained(scene, data, trial["stop_tick"]-1, delivered)
        row["prior_deliveries"] = checks
        if trial["stages"]["release"] is True:
            replay = row["replay"] = _replay(scene, data, trial, hand)
            if same_prefix:
                row["vertex_delivery"] = bool(replay["vertex_place"] and replay["vertex_retreat"]
                                              and not row["protected_moved"]
                                              and all(g["retained"] for g in checks.values()))
                same_prefix = row["vertex_delivery"] == trial["success"]
        if trial["success"]:
            delivered.append(trial["target"])
        rows.append(row)
    return rows


def _summary(episodes, first_only):
    rows = [r for ep in episodes for r in ep["cycles"]]
    paired = [r for r in rows if r["vertex_delivery"] is not None]
    return dict(episodes=len(episodes), original_successes=sum(e["success"] for e in episodes),
                original_outcomes=dict(Counter(e["outcome"] for e in episodes)),
                entered=len(rows), not_entered=len(episodes)*(1 if first_only else 3)-len(rows),
                grasped=sum(r["original_stages"]["grasp"] is True for r in rows),
                released=sum(r["replay"] is not None for r in rows), compared=len(paired),
                original_deliveries=sum(r["original_success"] for r in paired),
                vertex_deliveries=sum(r["vertex_delivery"] for r in paired),
                changes=[dict(seed=e["seed"], fruit=r["fruit"], old=r["original_success"],
                              shadow=r["vertex_delivery"])
                         for e in episodes for r in e["cycles"] if r["vertex_delivery"] is not None
                         and r["original_success"] != r["vertex_delivery"]])


def _shard(root, method, first_only):
    root = root.resolve()
    path = root/"audit.json"
    raw = load(path)
    require(len(raw["inputs"]) == 1 and raw["verified"] is True, "Expected a complete A3 shard")
    mapping = [(Path(raw["inputs"][0]), root)]
    hand = calibrated_hand(X650Model("tilt"))
    episodes = []
    with mask_study.audit_context() if method == "mask" else nullcontext():
        keys, entries, sources = export._read_audit(path, mapping)
        require(keys == [("A3", seed) for seed in export.SEEDS], "Expected A3 seeds 301–310")
        for key, entry in zip(keys, entries):
            folder, fresh = export._recheck(entry, sources[key], mapping)
            case, scene, result = (load(folder/n) for n in ("case.json", "scene.json", "result.json"))
            require(result["outcome"] == fresh["outcome"] and case["seed"] == key[1],
                    "Original score or seed mismatch")
            evidence = _evidence(folder, case, scene)
            with np.load(folder/"states.npz", allow_pickle=False) as stream:
                rows = _cycles(scene, dict(stream), result, hand, first_only)
            episodes.append(dict(seed=key[1], outcome=result["outcome"], success=result["success"],
                                 evidence=evidence, cycles=rows))
    return dict(protocol=raw["protocol"], audit_sha256=digest(path), manifest_sha256=digest(root/"manifest.json"),
                summary=_summary(episodes, first_only), episodes=episodes)


def _rows(groups):
    for method, group in groups.items():
        for ep in group["episodes"]:
            for r in ep["cycles"]:
                s = r["original_stages"]
                row = dict(method=method, seed=ep["seed"], fruit=r["fruit"], target=r["target"],
                           original_task=ep["outcome"], original_cycle=r["original_outcome"],
                           grasp=s["grasp"], release=s["release"], place=s["place"], retreat=s["retreat"],
                           original_delivery=r["original_success"], shadow_delivery=r["vertex_delivery"])
                if r["replay"]:
                    replay = r["replay"]
                    for key in ("release", "support_band", "bottom_le_1mm", "aabb_first_outside",
                                "vertices_first_outside", "aabb_place_confirmed", "vertices_place_confirmed",
                                "aabb_retreat_confirmed", "vertices_retreat_confirmed", "final"):
                        row[key+"_tick"] = replay["events"].get(key)
                    samples = replay["samples"]
                    for key in ("aabb_m", "vertices_m", "bottom_m"):
                        label = key.removesuffix("_m")
                        row[label+"_min_mm"] = 1000*samples[key+"_min"][key]
                        row[label+"_final_mm"] = 1000*samples["final"][key]
                yield row


def _write(output, findings):
    payload = json.dumps(findings, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    rows = list(_rows(findings["groups"]))
    scope = "每回合第一果" if findings["first_only"] else "全部已进入目标"
    lines = ["# A3 收集箱判据离线复核", "",
             f"范围为{scope}。原始整任务成绩保持不变。只有已松爪且上游一致的轨迹参与放置对照。",
             "每条轨迹沿用原夹爪、支撑、放稳、撤离、绿果保护和先前交付检查，仅替换水平边界。"
             "未执行目标没有成绩，不能据此计算新版本整任务成功率。", "",
             "| 抓姿 | 原整任务成功 | 进入 | 未进入 | 抓稳 | 释放 | 可对照 | 原交付 | 顶点判据离线交付 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    changes = []
    for name, group in findings["groups"].items():
        s = group["summary"]
        lines.append(f"| {name} | {s['original_successes']} / {s['episodes']} | {s['entered']} | "
                     f"{s['not_entered']} | {s['grasped']} | {s['released']} | {s['compared']} | "
                     f"{s['original_deliveries']} | {s['vertex_deliveries']} |")
        for c in s["changes"]:
            changes.append(f"- {name} A3-{c['seed']} 第 {c['fruit']} 果，"
                           f"{'通过' if c['old'] else '未通过'} → {'通过' if c['shadow'] else '未通过'}。")
    lines.extend(["", "## 判定变化", "", *(changes or ["无。"]), "", "## 证据边界", "",
                  "服务器 Isaac Lab 归档在本机按 120 Hz 重读。正余量表示在内壁以内，负余量表示越界。"
                  "落地帧使用源顶点最低点首次到达底面上方 1 mm 以内的几何标记，不能视作接触传感器。"
                  "稳定判定仍采用原始 16 mm 支撑范围及连续 0.5 s 窗口。",
                  "USD 图层、果实变换和归档顶点指纹已核对。"
                  + ("已加载指定源资产核对碰撞源点。" if findings["asset"] else "未加载外部源资产。")
                  + "未读取 PhysX 烘焙后的凸包、接触点或接触力。",
                  "明细见 cycles.tsv 和 audit.json。帧号从零开始，区间两端均含。"])
    output.mkdir(parents=True, exist_ok=False)
    (output/"audit.json").write_text(payload, encoding="utf-8")
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    with (output/"cycles.tsv").open("x", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    roots = {k:getattr(args, k) for k in ("geometry", "mask") if getattr(args, k)}
    require(not args.output.exists() and not any(args.output.resolve().is_relative_to(p.resolve())
                                                for p in roots.values()), "Use a new path outside the shards")
    asset = _asset(args.asset) if args.asset else None
    groups = {name:_shard(path, name, args.first_only) for name, path in roots.items()}
    findings = dict(protocol="x650-a3-fruit-geometry-diagnostic-v1", first_only=args.first_only,
                    physical_rerun=False, physx_cooked_hulls_verified=False, source_nm_sha256=SOURCE,
                    tick_hz=HZ, wall_order=SIDES, asset=asset, groups=groups)
    _write(args.output, findings)
    print(json.dumps({k:g["summary"] for k, g in groups.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
