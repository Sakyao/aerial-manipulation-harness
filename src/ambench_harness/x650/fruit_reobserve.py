"""An independent A2/A3 sensor-ablation trial, never part of the nine-task score.

A rejected single-view silhouette may trigger ONE pre-contact observation.
Only a new, independently valid frame can propose a grasp. Earlier returns
can still veto it. Unknown space, prior collision limits and budgets are unchanged.
"""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import numpy as np

from . import benchmark_v2 as v2, side_yaw as yaw, side_plan
from .side_yaw import C, STEP, _require

VERSION = "x650-fruit-reobserve-v1"
REASON = "side_yaw_inconsistent_outline"
REQUEST = "side_yaw_needs_view: inconsistent_outline"
JOBS = ("A2", "A3")


def _end_on(model, hand, frame):
    """Raw depth is used to choose a *camera* pose only. No grasp is returned."""
    def depth_only(sample, center, matrix):
        return center, matrix, {"corrected":False, "insufficient_for_grasp":True}

    with patch.object(yaw, "_contour", depth_only):
        obs = yaw._observe(model, hand, frame)
    yaw._stability(obs)
    return obs


def _view(old, hand):
    # Move closer and above the object, aiming down its long axis to keep both
    # contact patches visible. A turn of at least two bins leaves a one-bin
    # tracking margin. Do not relax the preferred sector or the aperture.
    directions = [d for d in range(-yaw.PREFERRED_DEG, yaw.PREFERRED_DEG+1) if abs(d)>=2]
    for degree in sorted(directions, key=lambda d: abs(d-np.rad2deg(old.angle))):
        angle = float(np.deg2rad(degree))
        R = yaw._rotation(angle)
        if not yaw._aperture(hand, old, R)[0]:
            continue
        destination = old.center-yaw.VIEW_DISTANCE*R[:,0]+[0.,0.,yaw.VIEW_RISE]
        try:
            yaw._turn_clear(old, hand, destination, [old.world])
            candidate = dict(tcp=destination,yaw=angle)
            side_plan.side_view(old.sample.tcp[:3,3], candidate)
        except ValueError as exc:
            if str(exc) not in ("side_yaw_turn_collision", "side_yaw_motion_too_fast",
                                "side_yaw_insufficient_displacement"):
                raise
            continue
        return dict(candidate,diagnostics=dict(**old.details, protocol=VERSION, view_deg=degree,
                    view_distance_m=yaw.VIEW_DISTANCE, reason=REASON,
                    unverified=["hidden_surfaces","arm_and_airframe","target_after_motion"]))
    raise ValueError("side_yaw_no_usable_view")


def _errors(points, center, matrix):
    offset = points-center
    scale = np.sqrt(np.sum((offset@np.linalg.inv(matrix))*offset,axis=1))
    _require(np.all(scale>0), "joint_degenerate")
    radial = np.linalg.norm(offset,axis=1)*np.abs(1.-1./scale)
    med, tail = np.quantile(radial,[.50,.95])
    _require(med <= C and tail <= STEP,"joint_surface")
    return [float(med), float(tail)]


def _joint(fresh, old, hand):
    # A close but coincident view does not yield independent depth evidence.
    origin_delta = np.linalg.norm(fresh.sample.view.origin-old.sample.view.origin)
    _require(origin_delta >= STEP and abs(fresh.yaw-old.yaw) >= np.deg2rad(1.), "joint_no_baseline")
    try:
        center, matrix = yaw._shape(np.vstack([old.sample.points,fresh.sample.points]))
        _require(np.linalg.cond(matrix)<6.25, "joint_shape")
        errors = [_errors(obs.sample.points, center, matrix) for obs in (old,fresh)]
        # Both silhouettes must independently accept a model estimated from
        # the union of the measured surfaces. No prior failure is converted
        # into a usable grasp on the original frame.
        fits = [yaw._contour(obs.sample,center,matrix) for obs in (old, fresh)]
        centers = np.stack((center, fresh.center, fits[0][0], fits[1][0]))
        delta = np.linalg.norm(centers[:,None]-centers[None],axis=2).max()
        _require(delta<=STEP,"inconsistent_centers")
        _errors(old.sample.points,fits[0][0],fits[0][1])
        _errors(fresh.sample.points,fits[1][0],fits[1][1])
    except np.linalg.LinAlgError as exc:
        raise ValueError("side_yaw_joint_degenerate") from exc
    old.center, old.S, old.details["contour"] = fits[0]
    old.angle, old.aspect = yaw._axis(old.S)
    fresh.details.update(outline_reobservation=dict(protocol=VERSION, first_reason=REASON,
                         baseline_m=float(origin_delta), max_center_delta_m=float(delta),
                         joint_errors_m=errors, contours=[f[2] for f in fits]),
                         previous_center_delta_m=float(np.linalg.norm(old.center-fresh.center)),
                         old_to_new=yaw._overlap(old,fresh),new_to_old=yaw._overlap(fresh,old))
    # The fresh center and support are not replaced by the fused estimate.
    return yaw._search(fresh, old, hand)


@contextmanager
def installed():
    """Per-process adapter used by physical execution and its independent replay."""
    evaluate, plan = yaw.evaluate, yaw.plan_view

    def proposal(model, frame, *, previous=None):
        if previous is None:
            try:
                return evaluate(model,frame)
            except ValueError as exc:
                if str(exc) != REASON:
                    raise
                raise ValueError(REQUEST) from exc
        hand = yaw.side.calibrated_hand(model)
        try:
            yaw._observe(model,hand,previous)
        except ValueError as exc:
            if str(exc) != REASON:
                raise
            # The standard, strict current-frame estimator may still refuse.
            fresh = yaw._observe(model,hand,frame)
            return _joint(fresh,_end_on(model,hand,previous),hand)
        return evaluate(model,frame,previous=previous)

    def reobserve(model, frame):
        try:
            return plan(model,frame)
        except ValueError as exc:
            if str(exc) != REASON:
                raise
        hand = yaw.side.calibrated_hand(model)
        return _view(_end_on(model,hand,frame),hand)

    # Unique edition for both the raw result and the parent manifest.
    with (patch.object(yaw,"evaluate",proposal),patch.object(yaw,"plan_view",reobserve),
          patch.dict(v2.VERSIONS,geometry=VERSION)):
        yield


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    with installed():
        if args[:1] == ["_worker"]:
            if args[1] != "geometry" or args[args.index("--job")+1] not in JOBS:
                raise ValueError("A2/A3 geometry only")
            return v2._worker("geometry",args[2:])
        with v2.audit_context("geometry") as batch:
            command = batch._command
            def launch(plan, out, job, seed):
                cmd = command(plan,out,job,seed)
                cmd[cmd.index("-m")+1] = "ambench_harness.x650.fruit_reobserve"
                return cmd
            with (patch.object(batch,"JOBS",JOBS),patch.object(batch,"_command",launch)):
                return batch.main(args)


if __name__ == "__main__":
    sys.exit(main())
