"""Read-only X650 side-entry diagnosis. Replays the archived judge, never Isaac Lab."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ambench_harness.unified import missions
from ambench_harness.unified.stages import digest
from ambench_harness.unified.transfer import PlacementJudge
from ambench_harness.x650 import check_side, lamp, lamp_score, side_score, side_stages
from ambench_harness.x650.flight import HZ
from ambench_harness.x650.model import X650Model
from ambench_harness.x650.search import calibrated_hand


def _span(x):
    return dict(min=float(np.min(x)), max=float(np.max(x)), final=float(x[-1]))


def _can_properties(vertices, mass, inertia, com):
    """For any central axis and mass inside this hull, I <= m * max ||r-COM||^2."""
    if (vertices.ndim != 2 or vertices.shape[1]!=3 or not np.isfinite(vertices).all()
            or mass<=0 or not np.isfinite(mass) or not np.isfinite(inertia).all()):
        raise ValueError("Invalid collision hull or inertial parameters")
    dims = np.ptp(vertices,axis=0)
    maximum = float(np.linalg.norm(vertices-com,axis=1).max())
    upper = mass*maximum**2
    if upper<=0 or np.ptp(dims[:2])>.0001:
        raise ValueError("Expected a non-degenerate round can in local axes")
    radius = dims[:2].mean()/2
    transverse = mass*(3*radius**2+dims[2]**2)/12
    return dict(dimensions_mm=(1000*dims).tolist(), authored_mass_kg=mass, authored_com_mm=(1000*com).tolist(),
                authored_diagonal_kg_m2=inertia.tolist(), rotation_radius_bound_mm=1000*maximum,
                central_inertia_upper_bound_kg_m2=upper, authored_over_bound=(inertia/upper).tolist(),
                uniform_cylinder_estimate_kg_m2=[float(transverse),float(transverse),float(mass*radius**2/2)],
                runtime_inertia_verified=False)


def inspect_can(folder, case, scene, asset):
    """Resolve one local reference in an anonymous layer. Never write a USD."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    layer = folder/(case["scene"]+".usda")
    key = case["target"]
    if digest(layer)!=scene["layer_sha256"] or key!="/World/cabinet_can":
        raise ValueError("Unexpected archived scene or layer hash")
    text,n = re.subn(r"@[^@]*cabinet_can/can\.usd@",lambda _:f"@{asset.resolve(strict=True)}@",layer.read_text())
    if n!=1:
        raise ValueError("Expected one AM-Bench cabinet can reference")
    source = Sdf.Layer.CreateAnonymous(".usda")
    if not source.ImportFromString(text):
        raise ValueError("Cannot inspect the archived layer")
    stage = Usd.Stage.OpenMasked(source,Usd.StagePopulationMask([key]))
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdPhysics.GetStageKilogramsPerUnit(stage)!=1:
        raise ValueError("Expected metres and kilograms")
    body = stage.GetPrimAtPath(key)
    api = UsdPhysics.MassAPI(body)
    transforms = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0))
    if not np.allclose(transforms[:3,:3]@transforms[:3,:3].T,np.eye(3)):
        raise ValueError("Unexpected rigid-body scaling")
    mesh, = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)
             and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    if UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()!="convexHull":
        raise ValueError("Expected convex-hull collision")
    raw = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
    local = np.asarray(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(0)) @ np.linalg.inv(transforms)
    points = raw @ local[:3,:3]+local[3,:3]
    vertices = points[ConvexHull(points).vertices]
    if not np.allclose((vertices.max(axis=0)+vertices.min(axis=0))/2,scene["anchors"][key],atol=1.e-7):
        raise ValueError("Archived landmark does not match local geometry")
    diag = api.GetDiagonalInertiaAttr()
    result = _can_properties(vertices,float(api.GetMassAttr().Get()),np.asarray(diag.Get(),float),
                             np.asarray(api.GetCenterOfMassAttr().Get(),float))
    result.update(local_asset_sha256=digest(asset), layer_sha256=digest(layer), hull_vertices=len(vertices),
                  collision_scale=np.linalg.norm(local[:3,:3],axis=1).tolist(),
                  diagonal_opinions=[str(p.path) for p in diag.GetPropertyStack()],
                  principal_axes_authored=api.GetPrincipalAxesAttr().HasAuthoredValueOpinion())
    return result,vertices


def _tail(c, r, end):
    """Independent last half-second, including both endpoints. Does not change the judge."""
    start = end-HZ//2
    if start<0:
        return None
    indices=slice(start,end+1)
    displacements = np.linalg.norm(c[indices]-c[start],axis=1)
    turns = (r[start].inv()*r[indices]).magnitude()
    return dict(first_tick=start, last_tick=end, peak_translation_mm=float(displacements.max()*1000),
                peak_rotation_rad=float(turns.max()), peak_rotation_deg=float(np.degrees(turns.max())),
                within_motion_limits=bool(displacements.max()<=.003 and turns.max()<=.04))


def _boundary(centers,rotation,tcp,tick):
    """A centred 0.1 s orientation difference, not a contact or instantaneous velocity sensor."""
    half=HZ//20
    speed=None
    if half<=tick<len(centers)-half:
        speed=float((rotation[tick-half].inv()*rotation[tick+half]).magnitude()*HZ/(2*half))
    local=Rotation.from_quat(tcp[tick,3:]).inv().apply(centers[tick]-tcp[tick,:3])
    return dict(tick=tick,tilt_deg=float(np.degrees(np.arccos(rotation[tick].as_matrix()[2,2].clip(-1,1)))),
                mean_rotation_rate_rad_s=speed,object_in_tcp_mm=(1000*local).tolist())


def _transfer(case, scene, data, item, hull=None):
    """Run just the original transfer judge on measured positions from carry onward."""
    trial = item["evidence"].get("transfer")
    if not trial:
        return {}
    output = dict(max_extraction_mm=1000*trial["max_extraction_m"],hold_s=trial["continuous_hold_s"],
                  stages=trial["stages"], eligible=trial["eligible_starts"],outcome=trial["outcome"],
                  dropped=trial["dropped_in_transit"],disturbed=trial["disturbed_on_retreat"])
    if "protected_fruit_moved" in trial:
        output.update(protected_moved=trial["protected_fruit_moved"], prior_outside=trial["displaced_targets"],
                      protected_peak_mm={k:1000*v for k,v in trial["peak_displacement_m"].items()})
    if "transport" not in item["stages"]:
        return output
    name = item["target"]
    target = data[side_score.path_key(name)]
    centers = side_score._center(scene,name,target)
    rotation = Rotation.from_quat(target[:,3:])
    relative = rotation*missions.rotation(scene["rotations"][name]).inv()
    vertices = scene.get("support_vertices",{}).get(name)
    judge = PlacementJudge(dict(case,target=name),scene["sizes"][name],vertices)
    judge.stages["grasp"] = trial["stages"]["grasp"]
    judge.lost = bool(judge.stages["grasp"] and not trial["eligible_starts"]["transport"])
    hand = calibrated_hand(X650Model("tilt"))
    begin = item["stages"]["transport"]["start_tick"]
    stop = item["stop_exclusive"]
    tcp = data["tcp"]
    width = data["fingers"].sum(axis=1)
    tip = tcp[:,:3]+Rotation.from_quat(tcp[:,3:]).apply(hand.tip_offset)
    times, resets, confirmations = {}, [], []
    for k in range(begin,stop):
        phase = data["phase"][k]
        if phase=="lower" and data["phase"][k-1]=="carry":
            judge.finish_transport(centers[k-1])
        prev, placed = judge.place_start, judge.placed
        judge.attitude = relative[k]
        tool = tcp[k,[0,1,2,6,3,4,5]]
        judge.observe(phase,k/HZ,centers[k],tool,width[k],hand)
        if judge.stages["release"]:
            times.setdefault("released",k)
        if phase=="open" and prev is not None and prev!=judge.place_start:
            start = round(prev*HZ)
            resets.append(dict(tick=k,anchor_tick=start,was_confirmed=placed,
                translation_mm=float(1000*np.linalg.norm(centers[k]-centers[start])),
                rotation_rad=float((relative[start].inv()*relative[k]).magnitude()),
                support_or_open_lost=judge.place_start is None))
        if not placed and judge.placed:
            confirmations.append(k)
        if phase=="retreat" and judge.stable_since is not None:
            times.setdefault("first_clear_candidate",k)
        if phase=="retreat" and judge.stages["place"]:
            times.setdefault("retreat_motion_check",k)
    if (judge.placed != trial["eligible_starts"]["retreat"] or judge.lost != trial["dropped_in_transit"]
            or judge.disturbed != trial["disturbed_on_retreat"]):
        raise ValueError("Inconsistent transfer replay")
    times.update(place_confirmations=confirmations,
                 last_place_anchor=round(judge.place_start*HZ) if judge.place_start is not None else None)
    output.update(events_ticks=times,place_resets=resets,placed_at_retreat=judge.placed,
                  retreat_check_only=judge.stages["place"], receiver_half_width_mm=1000*judge.order.half_side,
                  support_tolerance_mm=16 if judge.order.receiver=="bin" else 8,
                  projected_size_mm=(1000*judge.size).tolist())
    output["carry_start"]=_boundary(centers,relative,tcp,begin)
    if "released" in times:
        output["release"]=_boundary(centers,relative,tcp,times["released"])
    dest = np.asarray(case["destination"])
    for phase in ("open","retreat"):
        idx = np.flatnonzero(data["phase"][begin:stop]==phase)+begin
        output[phase+"_start"]=_boundary(centers,relative,tcp,int(idx[0]))
        r = relative[idx].as_matrix()
        points = centers[idx]
        extent = abs(r)@(judge.size/2)
        mask = width[idx]>=hand.open_width-.005
        edge = judge.order.half_side-(abs(points[:,:2]-dest[:2])+extent[:,:2]).max(axis=1)
        bottom = points[:,2]-extent[:,2]
        if vertices is not None:
            bottom = points[:,2]+(np.asarray(vertices)@r[:,2,:].T).min(axis=0)
        support = (bottom-dest[2])*1000
        output[phase] = dict(first_tick=int(idx[0]), last_tick=int(idx[-1]), samples=len(idx),
                  opened_ticks=int(mask.sum()), min_edge_margin_mm=float(edge.min()*1000),
                  support_error_mm=_span(support),
                  unsupported_ticks=int((abs(support)>output["support_tolerance_mm"]).sum()),
                  tilt_deg=_span(np.degrees(np.arccos(r[:,2,2].clip(-1,1)))),
                  tip_clear_margin_mm=_span((dest[0]-.18-tip[idx,0])*1000),
                  last_half_second=_tail(centers,relative,int(idx[-1])))
        if hull is not None and mask.any():
            kept = idx[mask]
            bottom = target[kept,2]+(hull@rotation[kept].as_matrix()[:,2,:].T).min(axis=0)
            output[phase]["mesh_support_when_open_mm"] = _span((bottom-dest[2])*1000)
    return output


def _lamp(case, data, item):
    if not item["observations"]:
        return {}
    evidence = item["evidence"]
    key = side_score.path_key(item["target"])
    old = key=="old_lamp"
    pose = data[key][item["start_tick"]:item["stop_exclusive"]]
    p, r = pose[:,:3],Rotation.from_quat(pose[:,3:])
    depth,gap,angle,_,inserted,body = lamp_score._geometry(p,r)
    goal = lamp.RECYCLE if old else lamp.SEAT
    extracted = lamp.SEAT[0]-p[:,0] if old else p[:,2]-lamp.SUPPLY[2]
    pick_end = item["stages"]["grasp"]["stop_exclusive"]-item["start_tick"]
    return dict(operation=evidence["operation"],official=evidence["official"],events=evidence["events"],
        axis="-X" if old else "+Z",peak_extraction_in_pick_mm=float(1000*extracted[:pick_end].max()),
        held_through_carry=evidence["held_through_carry"],measurements=evidence["measurements"],
        body_mm=(1000*np.array(lamp.BODY)).tolist(),plug_mm=(1000*np.array(lamp.PLUG)).tolist(),
        channel_mm=(1000*np.array(lamp.OPENING)).tolist(), final_inserted=bool(inserted[-1]),
        final_depth_mm=float(depth[-1]*1000),final_channel_clearance_mm=float(gap[-1]*1000),
        final_axis_error_deg=float(np.degrees(angle[-1])),
        final_support_error_mm=float(1000*(p[-1,2]-body[-1,2]-(goal[2]-lamp.BODY[2]/2))))


def diagnose(folder, *, can_asset=None):
    folder = Path(folder)
    row,data,_ = side_stages._read(folder,False)
    case,scene = [check_side._raw(folder/name) for name in ("case.json","scene.json")]
    result = dict(job=case["job"],seed=case["seed"],outcome=row["outcome"],success=row["success"],
                  source_sha256=row["sha256"],settings=row["setup"],hz=HZ,video=row["video"],
                  offline_only=True,contact_forces_measured=False,targets=[])
    hull = None
    if case["job"].startswith("K") and can_asset is not None:
        result["can_asset"],hull = inspect_can(folder,case,scene,Path(can_asset))
    for item in row["targets"]:
        entry = dict(target=item["target"],index=item["index"],status=item["grasp_status"],
                     exposures=len(item["observations"]),refusal=item["observations"][-1]["refusal"]
                     if item["observations"] else None)
        if case["job"].startswith("I"):
            entry.update(_lamp(case,data,item))
        else:
            entry.update(_transfer(case,scene,data,item,hull))
            if "door" in item["evidence"]:
                entry["door"]=item["evidence"]["door"]
        result["targets"].append(entry)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    parser.add_argument("--can-asset",type=Path,help="Optional local can.usd for OpenUSD geometry checks")
    parser.add_argument("--output",type=Path,help="New JSON file, default stdout")
    args=parser.parse_args(argv)
    rows=[diagnose(path,can_asset=args.can_asset) for path in args.folders]
    text=json.dumps(dict(episodes=rows),indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    else:
        print(text,end="")


if __name__=="__main__":
    main()
