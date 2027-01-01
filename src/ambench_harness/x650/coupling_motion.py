"""Calibrated arm transition, inspected placement and straight mating.

All sites originate in sensor measurements. The base maintains heading zero
when moving the arm. This module has no access to actor or judge interfaces.
"""
from types import SimpleNamespace

import numpy as np

from . import cloud_execution, cloud_grasp, coupling_geometry as fit
from . import delivery, grasp_safety, horizontal_policy as h, side_plan as path

HZ=path.HZ
OPEN=path.OPEN
require=h.require
INSPECT_S=40.
PICK_S=18.
DELIVER_S=48.
PIVOT_S=6.
DOWN=delivery.ARM.copy()


def fixed(model,reference,arm):
    q=np.broadcast_to(arm,(len(reference),3)).copy()
    return dict(vars(reference),arm=q)


def offsets(model,q):
    if np.all(q==q[0]):
        return model.fk(arm=q[0])["gripper_tcp_link"][:3,3]
    return np.array([model.fk(arm=a)["gripper_tcp_link"][:3,3] for a in q])


def _open_scene(model,frame):
    d=frame["depth"]
    measured=np.isfinite(d)&(d>.30)&(d<5.)
    require(np.count_nonzero(measured)>=100,"not_enough_navigation_depth")
    return cloud_grasp.measure(model,cloud_grasp.Observation.capture(dict(frame,mask=measured)))


def check_survey(model,survey,route,arm):
    """Check an empty-hand transit against the earlier wide view as well.

    After swivelling the wrist, its current image may show only the floor.
    Keep the old returns in odometry coordinates, never the old TCP pose.
    They can veto a transit but cannot establish clearance in unseen space.
    """
    if not (len(route)>=2 and arm.shape==(len(route),3) and np.all(arm==arm[0])
            and np.all(route.heading==0.) and np.all(route.grip==OPEN)):
        raise ValueError("Expected a fixed-orientation open transit")
    measured=_open_scene(model,survey)
    pose=model.fk(arm=arm[0])["gripper_tcp_link"].copy()
    pose[:3,3]=route.tcp[0]
    points=np.vstack((measured.obstacles,measured.target))
    scene=grasp_safety.Scene(SimpleNamespace(tcp=pose),measured.hand,np.empty((0,3)),points)
    rotations=np.broadcast_to(pose[:3,:3],(len(route),3,3))
    return grasp_safety.validate_motion(scene,route.tcp,rotations,len(route))


def incline(model,frame,tcp):
    """Move from the frontal survey posture to the downward working posture."""
    offset,horizontal=path.posture(model)
    n=int(HZ*PIVOT_S)
    u=np.minimum(np.arange(n)/(n-HZ),1.)[:,None]
    arm=horizontal+(DOWN-horizontal)*(u**3*(10+u*(-15+6*u)))
    poses=np.array([model.fk(arm=q)["gripper_tcp_link"] for q in arm])
    p=poses[:,:3,3]-offset+tcp
    proof=grasp_safety.validate_motion(_open_scene(model,frame),p,poses[:,:3,:3],n)
    return dict(skill="face_down",proof=proof),dict(arm=arm,tcp=p,heading=np.zeros(n),
            grip=np.full(n,OPEN),phases=np.repeat("orient",n),segments=np.repeat("pivot",n))


def inspect(model,frame,tcp,goal,forward):
    """One open-hand transit to inspect one hypothesized site."""
    route=path.Route(tcp)
    # On a vertical change clear a surface before translating across it.
    if abs(tcp[2]-goal[2])>.45 and not forward:
        if goal[2]>tcp[2]:
            route.move("approach","rise",tcp+[0.,0.,.20],.14)
        elif goal[0]<tcp[0]:
            route.move("approach","separate",tcp-[.20,0.,0.],.14)
    route.move("approach","inspect",h._point(goal),.16,hold=1.)
    ref=route.finish()
    require(len(ref)<=HZ*INSPECT_S,"navigation_budget")
    arm=path.posture(model)[1] if forward else DOWN
    rotation=model.fk(arm=arm)["gripper_tcp_link"][:3,:3]
    proof=grasp_safety.validate_motion(_open_scene(model,frame),ref.tcp,
                                       np.broadcast_to(rotation,(len(ref),3,3)),len(ref))
    return dict(skill="inspect",goal=goal.tolist(),proof=proof),fixed(model,ref,arm)


def acquire(model,frame,tcp,location,raw,mode,segmentation):
    if mode not in h.MODES:
        raise ValueError("Unexpected region tool")
    status,pixel=h.point_object.parse(raw,*frame["depth"].shape[::-1])
    if mode=="sam":
        mask=h.click_segment.region(frame["rgb"],pixel,segmentation)
    else:
        if segmentation is not None:
            raise ValueError("Unexpected segmentation")
        from . import surface_region
        extractor=surface_region if mode=="surface" else h.point_object
        marked,_=extractor.predict(frame,raw,2*OPEN)
        mask=marked["mask"]
    if mode!="surface":
        mask=h.supported_region(frame,mask,pixel)
    xyz,valid=h.camera.project(frame)
    p=xyz[mask&valid]
    require(len(p)>=cloud_grasp.MIN_POINTS,"insufficient_surface")
    require(np.linalg.norm(np.median(p,axis=0)-h._point(location["item"]))<.18
            and max(np.ptp(p,axis=0))<.25,"source_mismatch")
    marked=dict(frame,mask=mask)
    axis=np.asarray(h.MOTION[location["motion"]])
    grasp,err=cloud_execution.side(model,marked,"stable",tcp,axis,arm=DOWN)
    require(grasp is not None,err or "no_safe_grasp")
    scene=cloud_grasp.measure(model,cloud_grasp.Observation.capture(marked))
    part=fit.part(scene,grasp)
    ref=cloud_execution.side_pickup(tcp,grasp,axis)
    return ref,mask,dict(grasp=grasp,part=part,selection=status,pixel=pixel)


def transfer(route,part,receiver):
    """Carry one item to its measured receiver. No subsequent verification is hidden."""
    goal=fit.site(part,receiver)
    # Clear the source before turning toward the destination.
    delta=goal-route.point
    if delta[2]<-.3:
        route.move("carry","back_out",route.point-[.24,0.,0.],.15)
    else:
        route.move("carry","rise",route.point+[0.,0.,.20],.15)
    vector=fit.AXIS if receiver["kind"]!="guides" else np.array([0.,0.,-1.])
    route.move("carry","stand_off",goal-.22*vector,.15,hold=.7)
    route.move("carry","align",goal-.055*vector,.09,hold=.5)
    route.move("lower","approach_receiver",goal,.03,hold=.75)
    route.wait("open","release",2.4,OPEN)
    route.move("retreat","lift_clear",goal+[0.,0.,.16],.10)
    route.move("retreat","separate",goal+[-.18,0.,.20],.12,hold=1.1)
    route.turn("retreat","straighten",0.)
    ref=route.finish()
    n=np.count_nonzero(ref.phases=="pick")
    require(n<=PICK_S*HZ and len(ref)-n<DELIVER_S*HZ,"transfer_budget")
    return ref,goal


def deliver(model,frame,tcp,loc,receiver,raw,mode,segmentation):
    route,mask,evidence=acquire(model,frame,tcp,loc,raw,mode,segmentation)
    ref,goal=transfer(route,evidence["part"],receiver)
    return dict(skill="transfer",goal=goal.tolist(),**evidence),dict(fixed(model,ref,DOWN),mask=mask)


def decode(model,kind,arrays,first,down):
    """Validate the only action vocabulary available at the numerical boundary."""
    names={"tcp","grip","heading","segments","phases"}
    transfer=kind=="transfer"
    if set(arrays)!=names|{"arm"}|({"mask"} if transfer else set()):
        raise ValueError("Unexpected controller inputs")
    q=arrays["arm"]
    ref=path.Schedule(**{k:arrays[k] for k in names})
    n=len(ref)
    valid=(2<=n<=HZ*(PICK_S+DELIVER_S) and ref.tcp.shape==(n,3) and q.shape==(n,3)
           and all(arrays[k].shape==(n,) for k in names-{"tcp"})
           and all(np.isfinite(arrays[k]).all() for k in ("tcp","grip","heading","arm"))
           and np.allclose(ref.tcp[0],first,atol=1.e-6,rtol=0.)
           and np.all((ref.grip>=0)&(ref.grip<=OPEN+1.e-9))
           and np.max(np.abs(ref.heading))<=np.deg2rad(40.)+1.e-8
           and np.max(np.abs(np.diff(ref.heading)))*HZ<=.60+1.e-8
           and np.max(np.linalg.norm(ref.velocity,axis=1))<=.30)
    if not valid:
        raise ValueError("Invalid controller path")
    if not transfer and not (np.all(ref.grip==OPEN) and np.all(ref.heading==0.)):
        raise ValueError("Unexpected contact before acquisition")
    horizontal=path.posture(model)[1]
    if kind=="face_down":
        u=np.minimum(np.arange(n)/(HZ*(PIVOT_S-1)),1.)[:,None]
        if (down or n!=HZ*PIVOT_S or not np.all(ref.phases=="orient") or not np.all(ref.segments=="pivot")
                or not np.allclose(q,horizontal+(DOWN-horizontal)*(u**3*(10+u*(-15+6*u))),atol=1.e-8,rtol=0.)
                or np.max(np.abs(ref.base(offsets(model,q))[1]))>1.e-6):
            raise ValueError("Unexpected wrist transition")
    elif not np.array_equal(q,np.broadcast_to(DOWN if down else horizontal,q.shape)):
        raise ValueError("Unexpected arm reference")
    elif kind=="inspect":
        if not np.all(ref.phases=="approach") or n>INSPECT_S*HZ:
            raise ValueError("Invalid inspection")
    elif transfer:
        mask=arrays["mask"]
        phases=ref.phases[np.r_[True,ref.phases[1:]!=ref.phases[:-1]]].tolist()
        count=np.count_nonzero(ref.phases=="pick")
        if (not down or phases!=["pick","carry","lower","open","retreat"] or count>PICK_S*HZ
                or n-count>=DELIVER_S*HZ or mask.dtype!=np.bool_ or mask.shape!=(384,384) or not mask.any()):
            raise ValueError("Invalid transfer")
    else:
        raise ValueError("Unknown action")
    return ref
