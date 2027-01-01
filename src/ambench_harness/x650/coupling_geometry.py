"""Local estimates of two observable receiver geometries.

In a gravity-aligned local map the approach to a recessed face is +X, and
support rails run along +X. Reject other orientations, limited coverage or
multiple plausible sites. No workcell dimensions or world sites are inputs.
"""
from itertools import combinations

import numpy as np
from scipy.ndimage import binary_fill_holes, find_objects, label

from . import horizontal_policy as h, insertion

require=h.require
AXIS=np.array([1.,0.,0.])


def inspection_anchor(frame,pixel,axis,opening):
    """Estimate the point to inspect from a coarse image location, never a grasp.

    Keep a direct measurement on an irregular surface. On a broad flat patch
    a small protrusion can be just beside the click. Accept a refinement only
    for a unique, fully visible cap in a bounded cone around the original ray.
    Both the optical window and the transverse displacement are limited.
    """
    point,_=h._sample(frame,pixel)
    axis=h._point(axis)
    if not np.isclose(axis@axis,1.) or not 0.<opening<np.inf:
        raise ValueError("Invalid inspection axis or jaw opening")
    xyz,valid=h.camera.project(frame)
    x,y=pixel
    depth=frame["depth"]
    # The mapping is purely for rough inspection. At contact a new image
    # has to support the grasp independently.
    rel=xyz-point
    rise=rel@axis
    distance=np.linalg.norm(rel-rise[...,None]*axis,axis=2)
    rows,cols=np.indices(valid.shape)
    radius=min(.05*min(valid.shape),3*opening*min(frame["K"][0,0],frame["K"][1,1])/depth[y,x])
    pixels=np.hypot(rows-y,cols-x)
    near=valid & (pixels<=4.)
    if np.count_nonzero(near & (np.abs(rise)<.1*opening))<.75*np.count_nonzero(pixels<=4.):
        return point
    zone=valid & (pixels<=radius) & (distance<=3*opening) & (depth>.20)
    raised=zone & (rise>opening) & (rise<5*opening)
    if not raised.any():
        return point
    groups,count=label(raised)
    peaks=[]
    for i in range(1,count+1):
        component=groups==i
        top=component & (rise>=rise[component].max()-.5*opening)
        if top.sum()<8:
            continue
        cloud=xyz[top]
        if (top[[0,-1]].any() or top[:,[0,-1]].any()
                or pixels[top].max()>=radius-1. or distance[top].max()>=3*opening
                or np.ptp(cloud,axis=0).max()>2.5*opening):
            return point
        peaks.append(np.median(cloud,axis=0))
    require(len(peaks)<=1,"ambiguous_inspection_feature")
    return peaks[0] if peaks else point


MARGIN=h.grasp_safety.CLEARANCE


def _groups(mask,minimum):
    components,_=label(mask)
    for i,slices in enumerate(find_objects(components),1):
        if not slices or components[slices].size<minimum:
            continue
        group=components[slices]==i
        if group.sum()>=minimum:
            yield slices,group


def rails(frame,loc):
    """Measure a unique pair of parallel raised guides inside a visible tray."""
    frame=h.camera.public_frame(frame)
    tray=h.landing(frame,loc)
    center=np.asarray(tray["center"])
    extent=np.asarray(tray["extent"])
    xyz,valid=h.camera.project(frame)
    inside=(np.abs(xyz[:,:,:2]-center)<extent*.37).all(axis=2)
    above=xyz[:,:,2]-tray["floor"]
    candidates=valid & inside & (above>.004) & (above<.065)
    rods=[]
    for s,g in _groups(candidates,40):
        p=xyz[s][g]
        lo,hi=np.quantile(p,[.01,.99],axis=0)
        dx,dy,dz=hi-lo
        if (.012<dx<.15 and .002<dy<.030 and dx>1.8*dy and dz<.035
                and (np.abs(p[:,:2]-center)<extent*.36).all()):
            rods.append((.5*(lo+hi),hi-lo,hi[2],len(p)))
    pairs=[]
    for a,b in combinations(rods,2):
        p,u,top_a,na=a
        q,v,top_b,nb=b
        sep=abs(p[1]-q[1])
        if not (.006<sep<2*h.motion.OPEN and abs(top_a-top_b)<.003
                and abs(p[0]-q[0])<.2*min(u[0],v[0]) and np.max(u[:2]/v[:2])<1.55
                and np.min(u[:2]/v[:2])>1/1.55):
            continue
        mid=.5*(p+q)
        mid[2]=max(top_a,top_b)
        pairs.append(dict(kind="guides",center=mid.tolist(),separation_m=float(sep),
                          samples=na+nb,bounds=tray))
    require(len(pairs)==1,"support_guides_not_unique")
    return pairs[0]


def face(frame,point):
    """Locate a finite recess inside a frontal rim including its visible back.

    Back-project pixels onto the measured front plane when estimating the
    opening. Using points on the back wall for the mouth gives parallax error.
    """
    frame=h.camera.public_frame(frame)
    anchor=h._point(point)
    xyz,valid=h.camera.project(frame)
    xyz0=frame["camera_to_world"][:3,3]
    zone=valid & (np.linalg.norm(xyz-anchor,axis=2)<.19)
    require(zone.sum()>=200,"no_front_surface")
    levels,counts=np.unique(np.rint(xyz[zone,0]/.001).astype(int),return_counts=True)
    hits=[]
    for level in levels[counts>=140]:
        x=float(np.median(xyz[zone & (abs(xyz[:,:,0]-.001*level)<=.00055),0]))
        if x-xyz0[0]<.15:
            continue
        flat=zone & (abs(xyz[:,:,0]-x)<.00065)
        for s,group in _groups(flat,140):
            holes=binary_fill_holes(group)&~group
            for bounds,hole in _groups(holes,32):
                p=xyz[s][bounds][hole]
                if not valid[s][bounds][hole].all() or (p[:,0]<=x+MARGIN).mean()>.08:
                    continue
                delta=p[:,0]-x
                depth=float(np.quantile(delta,.90))
                if not .004<=depth<=.085 or np.mean(abs(delta-depth)<.0015)<.20:
                    continue
                direction=p-xyz0
                if np.min(direction[:,0])<.1:
                    continue
                yz=xyz0[1:]+direction[:,1:]*((x-xyz0[0])/direction[:,0,None])
                lo,hi=np.quantile(yz,[.005,.995],axis=0)
                span=hi-lo
                if min(span)<.008 or max(span)>.18 or p.shape[0]<64:
                    continue
                tip=np.r_[x,.5*(lo+hi)]
                if np.linalg.norm(tip-anchor)>.15:
                    continue
                hits.append(dict(kind="recess",center=tip.tolist(),depth_m=depth,
                                 width_height_m=span.tolist(),samples=len(p)))
    # Adjacent plane bins can describe the same opening at a rounding boundary.
    sites=[]
    for hit in hits:
        if not any(np.linalg.norm(np.subtract(hit["center"],h0["center"]))<.001
                   and abs(hit["depth_m"]-h0["depth_m"])<.001 for h0 in sites):
            sites.append(hit)
    require(len(sites)==1,"recess_not_unique")
    return sites[0]


def part(scene,grasp):
    """Track the fitted section axis, the visible end and the trailing extreme."""
    section=insertion.estimate(scene,grasp)
    shift=insertion.correction(section,AXIS)
    require(shift is not None,"no_coaxial_section")
    axis_center=h._point(grasp["center"])-shift
    xs=scene.target[:,0]
    back,front=np.quantile(xs,[.002,.998])
    require(back<axis_center[0]<front and front-back<.25,"insufficient_length")
    return dict(center=axis_center.tolist(),offset=shift.tolist(),
                back_m=float(back-axis_center[0]),front_m=float(front-axis_center[0]),
                section=section)


def site(part,receiver):
    """Compute the commanded gripper position, separately from task scoring."""
    destination=h._point(receiver["center"]).copy()
    adjust=h._point(part["offset"])
    radius=part["section"]["radius_m"]
    k=receiver["kind"]
    if k=="guides":
        require(receiver["separation_m"]<2*radius,"guide_gap_too_large")
        destination[2]+=radius+MARGIN
    elif k=="recess":
        require(part["front_m"]>receiver["depth_m"]>2*MARGIN,"insufficient_exposed_tip")
        destination[0]+=receiver["depth_m"]-MARGIN-part["front_m"]
    elif k=="vacated":
        # Register a like-for-like exchange by the trailing edge visible on
        # both parts. Do not attempt to reconstruct the hidden original plug.
        require(abs(radius-receiver["radius_m"])<.003
                and abs(part["back_m"]-receiver["back_m"])<.015,"incompatible_section")
        destination[0]+=receiver["back_m"]-part["back_m"]
    else:
        raise ValueError("Unknown receiving geometry")
    return destination+adjust


def vacated(part):
    return dict(kind="vacated",center=part["center"],back_m=part["back_m"],
                radius_m=part["section"]["radius_m"])
