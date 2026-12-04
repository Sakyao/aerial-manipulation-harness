"""Observation-driven target identification and close-range RGB-D tracking."""

from dataclasses import replace
import json

import numpy as np
from PIL import Image, ImageDraw

from amg.active_grasp.approach import register_depth, target_model
from amg.active_grasp.execution import EpisodeFailure
from amg.active_grasp.vision import candidate_from_box, measure_target_depth


class Search:
    def __init__(self, execution, planner, locator, observe, target, max_views, request_timeout,
                 debug=False, dump=None, approach="baseline"):
        self.execution, self.planner, self.locator = execution, planner, locator
        self.observe, self.target, self.max_views, self.timeout = observe, target, max_views, request_timeout
        self.visited = {execution.pose().key()}
        self.failed_views = []
        self.debug, self.dump = debug, dump
        self.approach = approach
        self.planning_attempts = []
        self.views = 0
        self.queries = 0
        self.candidates = 0
        self.first_candidate = None
        self.confirmed = None
        self.confirmation_previous = None
        self.confirmation_shift = None
        self.refined = None
        self.grasp_estimate_source = None
        self.pregrasp_reached = False
        self.pregrasp_passed = False
        self.recovery_views = 0

    def ask(self, operation, image):
        self.queries += 1
        if self.dump is not None:
            self.dump.mkdir(parents=True, exist_ok=True)
            filename = f"{self.queries:04d}_{self.views:02d}_{operation.__name__}.png"
            Image.fromarray(image).save(self.dump / filename)
        return self.execution.query(operation, image, self.target, max_wait=self.timeout)

    def detect(self, frames, spheres, names, near=None):
        candidates = []
        for name in names:
            frame = frames[name]
            boxes = self.ask(self.locator.detect, frame.rgb)
            if self.debug:
                print(f"[active-vision] {self.views=} {name} boxes={boxes} "
                      f"response={getattr(self.locator, 'last_response', None)}", flush=True)
            for box in boxes:
                try:
                    box = np.asarray(box, dtype=float)
                    if box.shape != (4,) or not np.isfinite(box).all():
                        continue
                except (ValueError, TypeError):
                    continue
                diagnostic = {}
                candidate = candidate_from_box(frame, box, self.target, spheres, diagnostic)
                if candidate is None:
                    if self.debug:
                        print(f"[active-vision] {name} filtered {box.tolist()}: {diagnostic}", flush=True)
                    continue
                if near is not None and np.linalg.norm(candidate.center - near) > 0.085:
                    if self.debug:
                        print(f"[active-vision] centre {candidate.center.round(3)} outside association "
                              f"near {near.round(3)}", flush=True)
                    continue
                candidates.append(candidate)
        return sorted(candidates, key=lambda candidate: candidate.pixels, reverse=True)

    def updated_frames(self):
        frames, spheres = self.observe()
        self.planner.frames = frames
        self.planner.mapping.update(frames.values(), spheres)
        return frames, spheres

    def move(self, view, phase):
        if self.views >= self.max_views:
            raise EpisodeFailure("view_budget_exhausted")
        self.views += 1
        self.visited.add(view.key())
        self.execution.motion_phase = phase
        print(f"[active] view={self.views} {phase} xyz={np.round(view.point, 3).tolist()} "
              f"yaw={view.yaw:+.2f}", flush=True)
        return self.execution.move(view, speed=0.23)

    def verify_observation(self, observation, frames):
        matches = self.ask(self.locator.verify, observation.crop)
        frame = frames.get(observation.camera)
        if not matches and frame is not None:
            box = observation.foreground_box or observation.box
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            # Keep context for the marked candidate during semantic confirmation.
            pad = max(14, int((x1 - x0) * 1.2), int((y1 - y0) * 0.9))
            h, w = frame.rgb.shape[:2]
            left, top = max(0, x0 - pad), max(0, y0 - pad)
            context = frame.rgb[top:min(h, y1 + pad + 1), left:min(w, x1 + pad + 1)]
            if context.size:
                # Indicate the selected object even when its context includes a distractor.
                image = Image.fromarray(context.copy())
                draw = ImageDraw.Draw(image)
                draw.rectangle((max(0, x0 - left - 2), max(0, y0 - top - 2),
                                min(image.width - 1, x1 - left + 2),
                                min(image.height - 1, y1 - top + 2)), outline=(255, 0, 255))
                matches = self.ask(self.locator.verify, np.asarray(image))
        if self.debug:
            print(f"[active-vision] verify xyz={observation.center.round(3)} match={matches} "
                  f"response={getattr(self.locator, 'last_response', None)}", flush=True)
        return matches

    def verify(self, candidate):
        current = self.execution.pose()
        view = self.planner.observation_view(current, self.visited, candidate.center, candidate.origin)
        if view is None or not self.move(view, "confirm_view"):
            return None
        frames, spheres = self.updated_frames()
        for follow in self.detect(frames, spheres, ("wrist",), near=candidate.center):
            if np.linalg.norm(follow.origin - candidate.origin) < 0.065:
                continue
            if self.verify_observation(follow, frames):
                self.confirmation_shift = float(np.linalg.norm(follow.center - candidate.center))
                self.confirmation_previous = candidate
                self.confirmed = follow
                return follow
        return None

    def acquire(self):
        while True:
            frames, spheres = self.updated_frames()
            # Decide identity on a fresh view, even when the very first frame already has a box.
            proposals = self.detect(frames, spheres, ("front", "wrist"))
            for proposal in proposals:
                if any(np.linalg.norm(proposal.center - point) < 0.08
                       and np.linalg.norm(proposal.origin - origin) < 0.10
                       for point, origin in self.failed_views):
                    continue
                self.candidates += 1
                if self.first_candidate is None:
                    self.first_candidate = proposal
                follow = self.verify(proposal)
                if follow is not None:
                    return self.acquire_pregrasp(follow)
                self.failed_views.append((proposal.center.copy(), proposal.origin.copy()))

            view = self.planner.observation_view(self.execution.pose(), self.visited)
            while view is not None and not self.move(view, "search_view"):
                view = self.planner.observation_view(self.execution.pose(), self.visited)
            if view is None:
                raise EpisodeFailure("no_reachable_view" if self.confirmed is None else "no_reachable_pregrasp")

    def resolve_pregrasp(self, plan, confirmed, frames, spheres, diagnostic):
        # Anchor association on the verified world surface. A partial crop of a
        # stationary object does not need another semantic vote.
        evidence = {name: measure_target_depth(frames.get(name), confirmed, self.target, spheres)
                    for name in ("wrist", "front")}
        diagnostic["confirmation_shift_mm"] = (None if self.confirmation_shift is None else
                                                round(self.confirmation_shift * 1000, 1))
        diagnostic["cameras"] = {
            name: {"in_frame": round(view.in_frame, 3), "projected": view.projected,
                   "matched": view.matched, "robot_blocked": view.robot_blocked,
                   "other_blocked": view.other_blocked, "inconsistent": view.inconsistent}
            for name, view in evidence.items()
        }
        if any(view.target_absent for view in evidence.values()):
            diagnostic["decision"] = "target_absent"
            return None

        current = self.execution.pose()
        tracked = False
        for name, view in evidence.items():
            if view.shift is None:
                continue
            tracked = True
            estimate = replace(confirmed, center=confirmed.center + view.shift,
                               foreground=np.vstack((confirmed.foreground, view.surface)))
            refined = self.planner.refine_plan(current, plan, estimate)
            if refined is not None:
                self.refined = estimate
                self.grasp_estimate_source = "refined"
                diagnostic.update(decision="refined", camera=name,
                                  correction_mm=(view.shift * 1000).round(1).tolist())
                return refined, estimate

        # Only bridge loss of sight when measured depth shows the robot itself in
        # front of the locked target, with no reliable fresh estimate to prefer.
        if (not tracked and evidence["wrist"].self_occluded
                and self.confirmation_shift is not None and self.confirmation_shift <= 0.040):
            if self.planner.validate_grasp(current, plan, confirmed):
                self.grasp_estimate_source = "confirmed_self_occluded"
                diagnostic["decision"] = "confirmed_self_occluded"
                print("[active] wrist depth confirms self-occlusion; using the verified estimate", flush=True)
                return plan, confirmed
            diagnostic["decision"] = "confirmed_path_blocked"
        else:
            diagnostic["decision"] = "refined_path_blocked" if tracked else "insufficient_depth"
        return None

    def resolve_registered_pregrasp(self, plan, confirmed, model, frames, spheres, diagnostic):
        if model is None:
            diagnostic["decision"] = "no_target_model"
            return None
        fits = {name: register_depth(frame, model, spheres) for name, frame in frames.items()}
        diagnostic.update(model_views=model.views, model_parallax_deg=model.parallax_deg,
                          cameras={name: fit.diagnostics() for name, fit in fits.items()})
        if any(fit.target_absent for fit in fits.values()):
            diagnostic["decision"] = "target_absent"
            return None

        current = self.execution.pose()
        tracked = [(name, fit) for name, fit in fits.items() if fit.translation is not None]
        # Use image coverage as the primary score to avoid favouring raw pixel
        # count when the two cameras have different resolution.
        tracked.sort(key=lambda pair: (pair[1].matches / pair[1].projected, -pair[1].rms), reverse=True)
        for name, fit in tracked:
            estimate = replace(confirmed, center=confirmed.center + fit.translation,
                               foreground=np.vstack((model.points, fit.surface)))
            refined = self.planner.refine_plan(current, plan, estimate)
            if refined is not None:
                self.refined = estimate
                self.grasp_estimate_source = "refined"
                diagnostic.update(decision="registered", camera=name,
                                  correction_mm=(fit.translation * 1000).round(1).tolist())
                return refined, estimate

        if tracked:
            diagnostic["decision"] = "refined_path_blocked"
            return None

        if (self.approach == "multiview" and model.views > 1
                and any(fit.self_occluded for fit in fits.values())):
            estimate = replace(confirmed, foreground=model.points)
            if self.planner.validate_grasp(current, plan, estimate):
                self.grasp_estimate_source = "confirmed_multiview"
                diagnostic["decision"] = "confirmed_multiview"
                return plan, estimate
            diagnostic["decision"] = "confirmed_path_blocked"
            return None
        diagnostic["decision"] = "insufficient_depth"
        return None

    def dump_depth(self, filename, frames, spheres, model=None):
        if self.dump is None:
            return
        arrays = {"robot_spheres": np.asarray(spheres).reshape(-1, 4)}
        if model is not None:
            arrays["model_points"] = model.points
            arrays["model_scale_m"] = model.scale
            arrays["model_spacing_m"] = model.spacing
        for name, frame in frames.items():
            arrays.update({f"{name}_rgb": frame.rgb, f"{name}_depth": frame.depth,
                           f"{name}_origin": frame.origin, f"{name}_intrinsics": frame.intrinsics,
                           f"{name}_quat_xyzw": frame.rotation.as_quat()})
        np.savez_compressed(self.dump / filename, **arrays)

    def recover_pregrasp(self, plan, confirmed, model, diagnostic):
        """Observe from a new pose under the shared episode view budget."""
        history = []
        diagnostic["recovery"] = history
        for index in range(2):
            if self.views >= self.max_views:
                history.append({"decision": "view_budget_exhausted"})
                break
            selected = self.planner.recovery_view(self.execution.pose(), self.visited,
                                                  confirmed.center, model.points, plan.pre)
            if selected is None:
                history.append({"decision": "no_safe_recovery_view"})
                break
            view, prediction = selected
            record = {"predicted": prediction, "view": self.views + 1}
            history.append(record)
            self.recovery_views += 1
            if not self.move(view, "recovery_view"):
                record["decision"] = "recovery_view_unreached"
                continue
            frames, spheres = self.updated_frames()
            self.dump_depth(f"recovery_depth_{index}.npz", frames, spheres, model)
            outcome = self.resolve_registered_pregrasp(plan, confirmed, model, frames, spheres, record)
            if outcome is not None:
                diagnostic["decision"] = "recovered"
                return outcome
            if record["decision"] == "target_absent":
                break
        return None

    def acquire_pregrasp(self, confirmed):
        reason = "pregrasp_no_plan"
        for attempt in range(2):
            current = self.execution.pose()
            if self.dump is not None:
                mapping = self.planner.mapping
                self.dump.mkdir(parents=True, exist_ok=True)
                surfaces = np.vstack(mapping.recent_surfaces) if mapping.recent_surfaces else np.empty((0, 3))
                frame = self.planner.frames["wrist"]
                np.savez_compressed(
                    self.dump / f"pregrasp_{attempt}.npz", occupied_xyz=mapping.obstacles,
                    surface_xyz=surfaces, map_lo=mapping.lo, map_hi=mapping.hi,
                    resolution=mapping.resolution, ee_xyz=current.point, yaw=current.yaw,
                    arm_joints=current.joints(), target_xyz=confirmed.center,
                    camera_xyz=confirmed.origin, width=confirmed.width, height=confirmed.height,
                    wrist_intrinsics=frame.intrinsics, wrist_shape=frame.depth.shape,
                    target_foreground=(confirmed.foreground if confirmed.foreground is not None else
                                       np.empty((0, 3))),
                )
            plan = self.planner.grasp_plan(current, confirmed)
            checks = getattr(self.planner, "last_plan_checks", {})
            if isinstance(checks, dict):
                self.planning_attempts.append(checks)
                if plan is None:
                    print("[active-plan] " + json.dumps(checks), flush=True)
            if plan is not None:
                if self.views >= self.max_views:
                    raise EpisodeFailure("pregrasp_view_budget_exhausted")
                if self.move(plan.pre, "pregrasp_view"):
                    self.pregrasp_reached = True
                    reason = "pregrasp_refinement_failed"
                    frames, spheres = self.updated_frames()
                    depth_checks = {"approach": self.approach}
                    if self.approach == "baseline":
                        self.dump_depth(f"pregrasp_depth_{attempt}.npz", frames, spheres)
                        outcome = self.resolve_pregrasp(plan, confirmed, frames, spheres, depth_checks)
                    else:
                        previous = self.confirmation_previous if self.approach == "multiview" else None
                        model = target_model(confirmed, previous)
                        self.dump_depth(f"pregrasp_depth_{attempt}.npz", frames, spheres, model)
                        outcome = self.resolve_registered_pregrasp(plan, confirmed, model, frames, spheres,
                                                                   depth_checks)
                        if self.approach == "active_view" and depth_checks["decision"] == "insufficient_depth":
                            outcome = self.recover_pregrasp(plan, confirmed, model, depth_checks)
                    if isinstance(checks, dict):
                        checks["pregrasp_depth"] = depth_checks
                    if self.debug:
                        print("[active-depth] " + json.dumps(depth_checks), flush=True)
                    if outcome is not None:
                        self.pregrasp_passed = True
                        return outcome
                    if self.approach != "baseline":
                        break
                else:
                    reason = "pregrasp_unreached"
            else:
                reason = "pregrasp_no_plan"
            if attempt == 0 and self.views < self.max_views:
                # Keep the verified world candidate and seek a better view of that
                # same object/support. A path failure does not invalidate its identity.
                follow = self.verify(confirmed)
                if follow is not None:
                    confirmed = follow
                    continue
            break
        raise EpisodeFailure(reason)
