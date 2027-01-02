"""Sensor-only lateral push on a protruding vertical contact strip.

Local +X points forwards, +Y left and +Z up. The wrist stays level.
A public command supplies a click and a direction. No slide travel, object
position, CAD extent, initial opening or joint limit is provided.
"""
import numpy as np
from scipy.ndimage import label

from . import cloud_grasp, grasp_safety as safety, horizontal_policy as visual
from . import side_motion as motion

require=visual.require
LIMIT=28.
TRAVEL_FRACTION=.75


def measure(frame,pixel):
    """Infer a vertical protrusion and its supporting planar panel."""
    xyz,valid=visual.camera.project(frame)
    anchor,_=visual._sample(frame,pixel)
    x,y=pixel
    nearby=valid & (abs(xyz[:,:,1]-anchor[1])<.20) & (abs(xyz[:,:,2]-anchor[2])<.20)
    behind=xyz[nearby & (xyz[:,:,0]>anchor[0]+.018) & (xyz[:,:,0]<anchor[0]+.21),0]
    require(len(behind)>100,"no_support_panel")
    levels,counts=np.unique(np.rint(behind/.004),return_counts=True)
    peak=.004*levels[int(counts.argmax())]
    aligned=behind[np.abs(behind-peak)<.004]
    require(len(aligned)>=.40*len(behind),"ambiguous_support_panel")
    plane=float(np.median(aligned))
    labels,_=label(valid & (abs(xyz[:,:,0]-plane)<.004))
    candidates,population=np.unique(labels[nearby & (labels>0)],return_counts=True)
    require(len(candidates) and max(population)>=100,"unsupported_panel")
    panel=xyz[labels==candidates[np.argmax(population)]]
    width=float(np.ptp(panel[:,1]))
    require(.18<=width<=.90 and np.ptp(panel[:,2])>.14,"unsupported_panel_size")
    # Identify one connected foreground component at the requested contact.
    groups,_=label(valid & (xyz[:,:,0]<plane-2*safety.CLEARANCE) & (xyz[:,:,0]>plane-.21))
    require(groups[y,x]>0,"no_protrusion")
    mask=groups==groups[y,x]
    require(not mask[0].any() and not mask[-1].any() and not mask[:,[0,-1]].any(),
            "clipped_protrusion")
    pts=xyz[mask]
    require(len(pts)>=80,"no_protrusion")
    low,high=np.quantile(pts,[.005,.995],axis=0)
    dx,dy,dz=high-low
    require(.009<=dy<=.095 and max(.06,1.8*dy)<=dz<=.55
            and plane-low[0]>.04 and dx<.20,"not_a_vertical_protrusion")
    require((abs(pts[:,2]-(low[2]+high[2])*.5)<.012).sum()>=5,"no_midspan_contact")
    return mask,dict(front=low[0],panel=plane,bounds=[low,high],width_m=width,
                     samples=len(pts),travel_m=TRAVEL_FRACTION*width)


def _clear(scene,path,push_index,side,axis,travel,contact,panel):
    """Check a level tool and moving contact strip against visible surfaces.

    The contact model assumes the selected patch translates with the leading
    finger after first contact. Every other measured point stays an obstacle.
    """
    rot=np.broadcast_to(np.eye(3),(push_index,3,3))
    before=safety.validate_motion(scene,path.tcp[:push_index],rot,push_index)
    boxes=safety.tool_boxes(scene.hand)
    leading=int(np.argmax(side*boxes[:2,:,1].mean(axis=1)))
    guard=np.delete(boxes,leading,axis=0)
    patch=scene.target
    delta=axis*travel
    # Points bound one straight push and a normal withdrawal. For the
    # remaining segments use consecutive translations of the open tool.
    names=path.segments
    count=0
    for start in range(push_index-1,len(path)-1,32):
        sample=path.tcp[start:start+33]
        lo,hi=sample.min(axis=0),sample.max(axis=0)
        swept=boxes+np.array([lo,hi])
        near=scene.obstacles
        near=near[np.all((near>=swept[:,0].min(axis=0)-safety.CLEARANCE)
                         & (near<=swept[:,1].max(axis=0)+safety.CLEARANCE),axis=1)]
        require(not safety._hits(near,swept),"obstacle_in_push")
        moving=np.clip((sample-contact)@axis,0.,travel)
        at_end=names[start:start+33]!="slide"
        # The first sample before the push is in the starting state.
        if start==push_index-1:
            at_end[0]=False
        moving[at_end]=travel
        rel=sample-moving[:,None]*axis
        allowed=guard if np.any(names[start:start+33]=="slide") or np.any(
            names[start:start+33]=="disengage") else boxes
        require(not safety._hits(patch,allowed+np.array([rel.min(axis=0),rel.max(axis=0)])),
                "unintended_tool_contact")
        count+=1
    extent=np.array([patch.min(axis=0),patch.max(axis=0)])
    # A protrusion has a mounting seam. It is physically attached to its
    # support, so clearance between the two at rest is not positive. Exempt
    # only points already on that seam for the strip/support test. Never
    # exempt a point in newly swept space or in any tool collision test.
    obstacle=scene.obstacles
    rounding=np.finfo(np.float32).eps*max(1.,float(np.abs(extent).max()))
    seam=((abs(obstacle[:,0]-panel)<=2*safety.CLEARANCE)
          & (obstacle[:,0]>=extent[1,0])
          & (obstacle[:,1:]>=extent[0,1:]-rounding).all(axis=1)
          & (obstacle[:,1:]<=extent[1,1:]+rounding).all(axis=1))
    require(not safety._hits(obstacle[~seam],safety.sweep(extent[None],np.zeros(3),delta)),
            "obstacle_in_protrusion_sweep")
    return dict(approach=before,groups=count,leading_pad=leading,mounting_seam_points=int(seam.sum()),
                checked=["open_tool","contact_strip","measured_obstacles"],
                unverified=["joint_limits","panel_support","friction","hidden_surfaces","airframe"])


def propose(model,frame,tcp,pixel,direction):
    """One skill. Never extend the push on account of a hidden joint reading."""
    if direction not in ("left","right"):
        raise ValueError("Expected a lateral direction")
    frame=visual.camera.public_frame(frame)
    start=visual._point(tcp)
    mask,geometry=measure(frame,pixel)
    scene=cloud_grasp.measure(model,cloud_grasp.Observation.capture(dict(frame,mask=mask)))
    boxes=safety.tool_boxes(scene.hand)
    side=1. if direction=="left" else -1.
    axis=np.array([0.,side,0.])
    low,high=geometry["bounds"]
    # Keep the pad front short of the surrounding plane and engage the
    # contact strip partway along the protrusion.
    reach=geometry["panel"]-low[0]
    depth=low[0]+min(.40*reach,reach-boxes[:2,1,0].max()-.008)
    edge=low[1] if side>0 else high[1]
    outer=float(np.max(boxes[:2,:,1]*side))
    contact=np.array([depth,edge-side*outer,(low[2]+high[2])*.5])
    travel=geometry["travel_m"]
    route=motion.Route(start)
    route.move("access","beside",contact-.06*axis,.16,hold=.52)
    goal=contact+travel*axis
    route.move("access","slide",goal,.065,hold=.50)
    route.move("access","disengage",goal-[.24,0.,0.],.15,hold=.15)
    route.move("access","review",start,.16,hold=.75)
    path=route.finish()
    require(len(path)<=LIMIT*motion.HZ,"push_budget")
    i=int(np.flatnonzero(path.segments=="slide")[0])
    proof=_clear(scene,path,i,side,axis,travel,contact,geometry['panel'])
    return dict(skill="slide",direction=direction,pixel=pixel,contact=contact,geometry=geometry,proof=proof),path
