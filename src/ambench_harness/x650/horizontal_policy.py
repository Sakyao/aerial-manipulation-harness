"""Single-item horizontal approach using two inspected views and a public work order.

The robot faces +X in its local odometry map. No target coordinates, names,
fixtures, simulator objects, episode identities, or controller state enter here.
"""
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.ndimage import label

from . import agent_tools, click_segment, cloud_execution, cloud_grasp, grasp_safety
from . import point_object, side_motion as motion
from . import tabletop_policy as camera, tabletop_wire as wire
from .model import X650Model

MODES = ("depth", "sam", "surface")
NAV_S = 40.
PICK_S = 18.
TRANSFER_S = 36.
SPEED = .15
HZ = motion.HZ
require = camera.require
MOTION = {"lift":[0.,0.,1.], "pull":[-1.,0.,0.]}
REGION = {"center", "floor", "rim", "extent", "samples"}
LOCATION = {"item", "receiver", "color", "motion", "pixels"}


def prompt(order,kind):
    if not isinstance(order,str) or not 1<=len(order)<=500:
        raise ValueError("Invalid public instruction")
    intro = ("Robot wrist camera. Work order: "+order+
             " Use image coordinates from 0 to 1000, origin top left. Ignore the red robot fingers. ")
    if kind=="survey":
        return intro+(
            "Point inside the movable item and the inside of its destination, in that order. "
            "Choose lift for an item supported from below or pull for an item attached in front. "
            "Reply only [item_x,item_y,destination_x,destination_y,\"lift\"] or "
            "[item_x,item_y,destination_x,destination_y,\"pull\"]. Use integers. If either is not visible, reply [].")
    if kind=="contact":
        return intro+(
            "This closer view is for grasping only. Point inside the requested movable item, not its destination. "
            "Reply only [x,y] as integers or NOT_VISIBLE if it is not visible.")
    raise ValueError("Not a grounding phase")


def survey_reply(raw,shape):
    values = camera.coordinate_list(raw, "invalid_survey_reply")
    require(values,"survey_abstained")
    require(len(values)==5 and type(values[-1]) is str and values[-1] in MOTION,
            "invalid_withdrawal_or_coordinates")
    return camera.parse_points(json.dumps(values[:4]),shape),values[-1]


def _sample(frame,xy):
    x,y=xy
    xyz,valid=camera.project(frame)
    require(valid[y,x] and frame["depth"][y,x]>.20,"missing_range_at_click")
    sample=xyz[y,x]
    # Reject an isolated return. The model's point is never relocated to another object.
    region=np.s_[max(y-3,0):y+4,max(x-3,0):x+4]
    shared=valid[region] & (np.linalg.norm(xyz[region]-sample,axis=2)<.045)
    require(shared.sum()>=6,"unsupported_return")
    return np.median(xyz[region][shared],axis=0),np.median(frame["rgb"][region][shared],axis=0)


def _tint(values):
    rgb=np.asarray(values,float)
    centered=rgb-rgb.mean(axis=-1,keepdims=True)
    return centered/np.maximum(np.linalg.norm(centered,axis=-1,keepdims=True),1.)


def survey(frame,raw):
    frame=camera.public_frame(frame)
    points,mode=survey_reply(raw,frame["depth"].shape)
    item,_=_sample(frame,points[0])
    receiver,color=_sample(frame,points[1])
    require(np.linalg.norm(receiver-item)>.18,"overlapping_endpoints")
    require(np.ptp(color)>=20,"no_receiver_color")
    return dict(item=item.tolist(),receiver=receiver.tolist(),color=color.tolist(),motion=mode,pixels=points.tolist())


def landing(frame,loc):
    """Estimate a single roughly horizontal, colored receptacle near its previous click.

    Recover the interior plane and top rim at a closer view. Clipped edges,
    multiple plausible receptacles, or an insufficient floor patch cause abstention.
    """
    frame=camera.public_frame(frame)
    xyz,valid=camera.project(frame)
    anchor=np.asarray(loc["receiver"],float)
    color=np.asarray(loc["color"],float)
    tint=_tint(frame["rgb"])
    difference=np.linalg.norm(xyz-anchor,axis=2)
    chroma=np.ptp(frame["rgb"].astype(float),axis=-1)
    consistent=valid & (chroma>=16.) & ((tint@_tint(color))>=np.cos(np.deg2rad(28.)))
    groups,_=label(consistent)
    ids,counts=np.unique(groups[consistent & (difference<.065)],return_counts=True)
    viable=ids[counts>=16]
    require(len(viable)==1,"ambiguous_receiver")
    mask=groups==viable[0]
    require(not (mask[[0,-1]].any() or mask[:,[0,-1]].any()),"receiver_touches_frame")
    points=xyz[mask]
    require(len(points)>=400,"insufficient_receiver_evidence")
    lo,hi=np.quantile(points,[.01,.99],axis=0)
    extent=hi[:2]-lo[:2]
    require((extent>=.12).all() and (extent<=.75).all() and hi[2]-lo[2]<=.55,"unbounded_receiver")
    center=(lo[:2]+hi[:2])*.5
    middle=points[(np.abs(points[:,:2]-center)<.34*extent).all(axis=1)]
    require(len(middle)>120,"no_receiver_floor")
    heights=middle[:,2]
    # Dominant near-horizontal patch in the interior. Tops of the walls
    # may be higher than the landing surface.
    bins,starts=np.histogram(heights,bins=np.arange(heights.min()-.002,heights.max()+.01,.004))
    base=starts[int(np.argmax(bins))]+.002
    supporters=middle[np.abs(heights-base)<.008]
    require(len(supporters)>=max(90,.30*len(middle)) and (np.ptp(supporters[:,:2],axis=0)>.04).all(),
            "inconsistent_receiver_floor")
    floor=float(np.median(supporters[:,2]))
    rim=float(max(floor,hi[2]))
    require(0.<=rim-floor<.25 and np.linalg.norm(center-anchor[:2])<=np.linalg.norm(extent)*.65,
            "receiver_localization_disagrees")
    return dict(center=center.tolist(),floor=floor,rim=rim,extent=extent.tolist(),samples=len(points))


def _point(a):
    point=np.asarray(a,float)
    if point.shape!=(3,) or not np.isfinite(point).all():
        raise ValueError("Expected a measured point")
    return point


def navigation(model,frame,tcp,goal,*,transit="nominal"):
    """One continuous, open-gripper move, with no intentional contact."""
    arc = None
    if transit in agent_tools.SPEED_FACTORS:
        route=motion.Route(_point(tcp))
        route.move("approach","inspect",_point(goal),SPEED*agent_tools.SPEED_FACTORS[transit],hold=.85,ramp=1.)
        if not route.parts:
            route.wait("approach","inspect",.85)
        path=route.finish()
    else:
        from . import arc_planning
        path, arc = arc_planning.tcp_path(frame,tcp,goal,transit,SPEED,NAV_S,.85)
    require(len(path)<=NAV_S*HZ,"navigation_budget")
    z=frame["depth"]
    visible=np.isfinite(z)&(z>.30)&(z<5.)
    require(visible.sum()>=100,"not_enough_navigation_depth")
    # All measured returns (also the marked returns) veto contact for
    # the full navigation motion. No closing or extraction exception.
    scene=cloud_grasp.measure(model,cloud_grasp.Observation.capture(dict(frame,mask=visible)))
    rotations=np.repeat(np.eye(3)[None],len(path),axis=0)
    proof=grasp_safety.validate_motion(scene,path.tcp,rotations,len(path.tcp))
    return path, dict(proof, arc=arc) if arc else proof


def supported_region(frame,mask,pixel):
    """Keep one range-continuous surface anchored at the requested pixel.

    Use the same four image neighbors for both prediction tools. Never add a
    pixel, never move a prompt, and leave discarded returns in obstacle depth.
    Refuse if the original proposal would need substantial trimming.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    z=frame["depth"]
    valid=mask & np.isfinite(z) & (z>.16) & (z<4.)
    require(pixel is not None and valid[pixel[1],pixel[0]],"missing_selected_surface")
    y,x=np.where(valid)
    ids=np.full(z.shape,-1,dtype=int)
    ids[y,x]=np.arange(len(x))
    left=[]
    right=[]
    focal=min(frame["K"][0,0],frame["K"][1,1])
    for dy,dx in ((0,1),(1,0)):
        ok=(y+dy<z.shape[0]) & (x+dx<z.shape[1])
        sy,sx=y[ok],x[ok]
        ty,tx=sy+dy,sx+dx
        a,b=z[sy,sx],z[ty,tx]
        step=np.clip(6.*a/focal,.008,.020)
        shared=valid[ty,tx] & (np.abs(a-b)<=step)
        left.extend(ids[sy[shared],sx[shared]])
        right.extend(ids[ty[shared],tx[shared]])
    graph=coo_matrix((np.ones(len(left),dtype=bool),(left,right)),shape=(len(x),len(x)))
    _,groups=connected_components(graph,directed=False)
    keep=groups==groups[ids[pixel[1],pixel[0]]]
    require(keep.sum()>=.9*mask.sum(),"disconnected_visual_proposal")
    selected=np.zeros_like(valid)
    selected[y[keep],x[keep]]=True
    return selected


def patch(frame,point,mode,segmentation=None):
    """A measured region for any fixed or hinged wrist posture."""
    frame=camera.public_frame(frame)
    if mode not in MODES:
        raise ValueError("Unexpected segmentation tool")
    if mode in ("depth","surface"):
        from . import surface_region
        if segmentation is not None:
            raise ValueError("Unexpected region")
        extractor=surface_region if mode=="surface" else point_object
        marked,receipt=extractor.predict(frame,point,2*motion.OPEN)
    else:
        status,xy=point_object.parse(point,*frame["depth"].shape[::-1])
        mask=click_segment.region(frame["rgb"],xy,segmentation)
        marked=dict(frame,mask=mask)
        receipt=dict(status=status,pixel=xy,region_sha256=sha256(mask.tobytes()).hexdigest(),pixels=int(mask.sum()))
    mask=(marked["mask"] if mode=="surface" else supported_region(frame,marked["mask"],receipt["pixel"]))
    marked=dict(frame,mask=mask)
    receipt.update(supported_pixels=int(mask.sum()),supported_sha256=sha256(mask.tobytes()).hexdigest())
    return marked,receipt


def deliver(model,frame,tcp,loc,receiver,point,mode,segmentation,*,method="stable"):
    """Use the same grip, lift/pull and transfer construction in all environments."""
    frame=camera.public_frame(frame)
    if set(receiver)!=REGION:
        raise ValueError("Unexpected manipulation request")
    marked,receipt=patch(frame,point,mode,segmentation)
    mask=marked["mask"]
    xyz,valid=camera.project(frame)
    points=xyz[mask&valid]
    require(len(points)>=cloud_grasp.MIN_POINTS,"insufficient_range_on_patch")
    # Match across views in measured odometry, independent of the skill's result.
    extent=np.ptp(points,axis=0)
    center=np.median(points,axis=0)
    require(np.linalg.norm(center-_point(loc["item"]))<.12 and max(extent)<.25,"changed_or_oversized_surface")
    require(min(receiver["extent"])>max(extent[:2])+.055,"insufficient_receiver_room")
    direction=np.array(MOTION[loc["motion"]])
    grasp,why=cloud_execution.side(model,marked,method,_point(tcp),direction)
    require(grasp is not None,why or "no_safe_grasp")
    route=cloud_execution.side_pickup(_point(tcp),grasp,direction)
    # Common retreat plane, clear both the source and the receptacle before crossing.
    x,y=receiver["center"]
    z=max(receiver["rim"]+.065,receiver["floor"]+.5*extent[2]+.025)
    back=min(float(grasp["center"][0]),x)-.36
    approach=z+.12
    level=max(approach,route.point[2])
    route.move("carry","clear", [back,route.point[1],level],SPEED)
    route.move("carry","across",[back,y,level],SPEED)
    route.move("carry","descend",[back,y,approach],SPEED)
    route.move("carry","arrive",[x,y,approach],SPEED,hold=.40)
    route.move("lower","lower",[x,y,z],.09,hold=.6)
    route.wait("open","release",1.3,motion.OPEN)
    route.move("open","clear_rim",[x,y,z+.11],.10,ramp=.45,hold=1.8)
    route.move("retreat","withdraw",[x-.26,y,z+.11],.13,hold=1.1)
    route.turn("retreat","straighten",0.)
    path=route.finish()
    n=np.count_nonzero(path.phases=="pick")
    require(n<=PICK_S*HZ and len(path)-n<TRANSFER_S*HZ,"transfer_budget")
    return path,dict(grasp=grasp,region=receipt,pre_release=[x,y,z],extent=extent.tolist()),mask


def _check_location(loc):
    if (set(loc)!=LOCATION or loc["motion"] not in MOTION or np.shape(loc["pixels"])!=(2,2)
            or not np.all(np.isfinite(_point(loc["color"])))):
        raise ValueError("Unexpected localization")
    _point(loc["receiver"])
    _point(loc["item"])


def evaluate(model,request,packet):
    """One public packet at a time. Never add a missing model response."""
    request,transit,method=agent_tools.unpack(request,transit={"landing"},contact={"contact"})
    fields={"survey":{"kind","raw"}, "landing":{"kind","location"},
            "contact":{"kind","location","receiver","raw","mode","segmentation"}}
    kind=request.get("kind")
    if kind not in fields or set(request)!=fields[kind] or set(packet)!=camera.FIELDS|{"tcp"}:
        raise ValueError("Unexpected decision inputs")
    frame=camera.public_frame({k:v for k,v in packet.items() if k!="tcp"})
    tcp=_point(packet["tcp"])
    try:
        if kind=="survey":
            loc=survey(frame,request["raw"])
            goal=_point(loc["receiver"])+[-.65,0.,.27]
            path,proof=navigation(model,frame,tcp,goal)
            action=dict(skill="inspect_receiver",location=loc,goal=goal,proof=proof)
        else:
            loc=request["location"]
            _check_location(loc)
            if kind=="landing":
                receiver=landing(frame,loc)
                goal=_point(loc["item"])+[-.41,0.,.09]
                path,proof=navigation(model,frame,tcp,goal,transit=transit)
                action=dict(skill="inspect_source",receiver=receiver,goal=goal,proof=proof)
            else:
                path,details,mask=deliver(model,frame,tcp,loc,request["receiver"],request["raw"],
                                          request["mode"],request["segmentation"],method=method)
                return dict(skill="pick_deliver",**details),dict(vars(path),mask=mask)
        return action,vars(path)
    except (camera.Abstain,grasp_safety.Refusal) as exc:
        return dict(skill="stop",reason=str(exc)),{}


def request(meta,arrays):
    cmd=[sys.executable,"-B","-m","ambench_harness.x650.horizontal_policy"]
    return wire._unpack(wire._invoke(wire._pack(meta,arrays),cmd))


if __name__=="__main__":
    q,f=wire._unpack(sys.stdin.buffer.read(wire.MAX_BYTES+1))
    sys.stdout.buffer.write(wire._pack(*evaluate(X650Model("tilt"),q,f)))
