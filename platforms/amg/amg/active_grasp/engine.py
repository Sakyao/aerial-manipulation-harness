"""IsaacLab integration and evaluation for the shared active grasp pipeline."""

import json
from pathlib import Path
from time import monotonic

import numpy as np

from amg.active_grasp.execution import EpisodeFailure, Execution, pick_and_place
from amg.active_grasp.planner import ApproachPlanner, LocalMap, Pose
from amg.active_grasp.search import Search
from amg.active_grasp.vision import candidate_from_box, read_frames
from amg.cfgops.grasp.shelf import BOWL_INNER_RADIUS, FRONT_X, ITEMS, TIER_SURFACES
from amg.core.planning.references import HoverReference
from amg.core.planning.shelf_expert import hasPayload, orientedPoints, payloadPoints
from amg.runtime.avoid_engine import AvoidEngine
from amg.runtime.shelf_engine import ShelfEngine, sampleShelfLayout


class Evaluator:
    """Simulation truth is consumed by metrics only; this object never issues commands."""

    def __init__(self, scene, item, bowl, shelf):
        self.initial = scene.getTargetPose()[0].copy()
        self.scene = scene
        self.bowl = bowl
        self.shelf = shelf
        self.radius = np.linalg.norm(item.size) / 2
        self.vertices = payloadPoints(item.size, item.shape)
        self.previous = None
        self.extraction_start = None
        self.rest_start = None
        self.extracted = False
        self.placed = False

    def __call__(self, t, ee, aperture, gripper):
        point, quat = self.scene.getTargetPose()
        if not self.extracted:
            displacement = point - self.initial
            held = (gripper < 0.03 and hasPayload(aperture) and np.linalg.norm(ee - point) < 0.085
                    and displacement[2] > 0.018 and np.linalg.norm(displacement[:2]) > 0.12)
            if self.shelf:
                held = held and point[0] + self.radius < FRONT_X - 0.015
            if not held:
                self.extraction_start = None
            elif self.extraction_start is None:
                self.extraction_start = t
            else:
                self.extracted = t - self.extraction_start >= 0.6
        if self.bowl is None:
            return
        slow = self.previous is not None and t > self.previous[0] and (
            np.linalg.norm(point - self.previous[1]) < 0.035 * (t - self.previous[0]))
        self.previous = (t, point.copy())
        resting = False
        if self.extracted and gripper >= 0.03 and aperture > 0.045 and slow and np.linalg.norm(ee - point) > 0.095:
            local = orientedPoints(self.vertices, quat) + point - self.bowl
            resting = (np.linalg.norm(local[:, :2], axis=1).max() < BOWL_INNER_RADIUS - 0.002
                       and -0.009 < local[:, 2].min() < 0.014)
        if not resting:
            self.rest_start = None
        elif self.rest_start is None:
            self.rest_start = t
        self.placed = bool(resting and t - self.rest_start >= 0.6)

    def error_cm(self, observation):
        if observation is None:
            return None
        return float(np.linalg.norm(observation.center - self.initial) * 100)


class ActiveGraspEngine(ShelfEngine):
    def __init__(self, cfg, locator, options):
        super().__init__(cfg)
        self.locator, self.options = locator, options
        self.approach = getattr(options, "approach", "baseline")
        # Reuse the existing articulation self-mask from the avoidance mapping engine.
        self.self_mask = AvoidEngine(cfg)

    def layout(self, scene, index):
        plan, positions = sampleShelfLayout(scene, self.cfg.shelfSplit, index)
        if self.cfg.activeScene == "table":
            from amg.isaac.shelf_scene import TABLE_HOME_Y, TABLE_SURFACE_Z

            rng = np.random.default_rng(plan.seed)
            lanes = rng.permutation(TABLE_HOME_Y)
            positions = {
                name: np.array([rng.uniform(0.20, 0.36), lane + rng.uniform(-0.035, 0.035),
                                TABLE_SURFACE_Z + item.size[2] / 2])
                for (name, item), lane in zip(ITEMS.items(), lanes)
            }
        return plan, positions

    def runTrials(self, scene, runner, controller):
        cfg, options = self.cfg, self.options
        fixed = getattr(runner.uam.robot, "is_fixed_base", False)
        if isinstance(fixed, (bool, np.bool_)) and fixed:
            raise RuntimeError("Active grasp expects the floating-base hexa_scorpion articulation.")
        results = Path(cfg.layout.resultsDir)
        rows = []
        with (results / "active_grasp.jsonl").open("a", encoding="utf-8") as log:
            for index in range(options.layout, options.layout + options.episodes):
                if not runner.sim.is_running():
                    break
                target = options.target or tuple(ITEMS)[index % len(ITEMS)]
                scene.setTarget(target)
                plan, placements = self.layout(scene, index)
                scene.resetEpisode(plan, placements)
                video = None
                if options.record:
                    from amg.isaac.video import SensorSuiteRecorder

                    folder = results / f"layout_{index:04d}_{target}"
                    folder.mkdir(exist_ok=True)
                    video = SensorSuiteRecorder(
                        scene, str(folder), cameraKeys=("front", "wrist", "overview"),
                        fps=cfg.view.recordFps,
                        captureEvery=max(1, round(1 / (runner.physicsDt * cfg.view.recordFps))),
                        maxFrames=cfg.view.recordMaxFrames, depthMax=cfg.view.recordDepthMax,
                    )
                try:
                    dump = results / "diagnostics" / options.run_id / f"layout-{index:04d}" if options.dump else None
                    row = self.activeEpisode(scene, runner, controller, video, dump)
                    row.update({"scene": cfg.activeScene, "split": cfg.shelfSplit, "layout": index,
                                "seed": plan.seed, "run_seed": cfg.seed, "target": target,
                                "run": options.run_id, "approach": self.approach,
                                "max_views": options.max_views, "duration": options.duration,
                                "dry_run": options.dry_run, "grasp_only": options.grasp_only})
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    rows.append(row)
                    print("[active] " + json.dumps(row, allow_nan=False), flush=True)
                finally:
                    if video is not None:
                        video.save()
        print(f"[active] approach={self.approach} found={sum(r['found_correct'] for r in rows)}/{len(rows)} "
              f"pregrasp={sum(r['pregrasp_reached'] for r in rows)}/{len(rows)} "
              f"passed={sum(r['pregrasp_passed'] for r in rows)}/{len(rows)} "
              f"insert={sum(r['insert_started'] for r in rows)}/{len(rows)} "
              f"extracted={sum(r['extracted'] for r in rows)}/{len(rows)} "
              f"placed={sum(r['placed'] for r in rows)}/{len(rows)}", flush=True)

    def loadLandmark(self, path, scene):
        """Read a stored receptacle landmark, refusing one from a different layout."""
        data = np.load(path, allow_pickle=True)
        stored_scene = str(data["scene"]) if "scene" in data.files else None
        stored_layout = int(data["layout"]) if "layout" in data.files else None
        if stored_scene != self.cfg.activeScene or stored_layout != self.cfg.shelfLayoutIndex:
            raise ValueError(
                "map %s was built for scene=%r layout=%r, this episode is scene=%r layout=%r"
                % (path, stored_scene, stored_layout,
                   self.cfg.activeScene, self.cfg.shelfLayoutIndex))
        centre = np.asarray(data["centre"], dtype=float)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            raise ValueError("map %s has no usable centre: %r" % (path, centre))
        print("[active] landmark %r from %s: %s"
              % (str(data["landmark"]) if "landmark" in data.files else "?", path,
                 np.round(centre, 4).tolist()), flush=True)
        return centre

    def perceiveBowl(self, execution, robot, observe, label="bowl", max_steps=8):
        """Look for the receptacle the way a bounded visual search should be done.

        Turn a fixed 45 deg at a time in one direction and stop as soon as the detector
        fires, or give up after a full circle. Sweeping several headings at several
        altitudes in one pass burned the whole episode budget before the detector ever
        got a second look at the same place.
        """
        base, quat = robot.getBasePose()
        start_yaw = robot.kin.eulerZyxFromQuaternion(quat)[2]
        start_pose = execution.pose()
        seen = []
        for step in range(max_steps):
            turn = 45.0 * step
            yaw = start_yaw + np.deg2rad(turn)
            if step:
                execution.look(yaw)
            frames, spheres = observe()
            frame = frames["front"]
            try:
                boxes = execution.query(self.locator.detect, frame.rgb, label,
                                        max_wait=self.options.request_timeout)
            except EpisodeFailure:
                continue
            print("[active] bowl probe %d/%d yaw%+.0f boxes=%s"
                  % (step + 1, max_steps, turn, boxes), flush=True)
            for box in boxes or []:
                diagnostic = {}
                candidate = candidate_from_box(frame, np.asarray(box, dtype=float), label,
                                               spheres, diagnostic,
                                               width_range=(0.04, 0.45),
                                               height_range=(0.02, 0.35))
                if candidate is None:
                    print("[active] bowl candidate rejected: %s" % diagnostic, flush=True)
                    continue
                print("[active] bowl seen at yaw%+.0f center=%s pixels=%d"
                      % (turn, np.round(candidate.center, 3).tolist(), candidate.pixels),
                      flush=True)
                # Put the airframe back exactly where the search expects to start from.
                execution.move(Pose(start_pose.point.copy(), start_pose.yaw), speed=0.30,
                               timeout=6.0)
                return self.bowlFromCandidate(candidate, seen)
            seen = seen
        raise EpisodeFailure("bowl_not_found")

    @staticmethod
    def bowlFromCandidate(candidate, history=()):
        """Take the low edge of the observed patch as the receptacle floor."""
        center = np.asarray(candidate.center, dtype=float).copy()
        points = candidate.foreground
        if points is not None and len(points):
            center[2] = float(np.min(points[:, 2])) + 0.008
        return center

    def activeEpisode(self, scene, runner, controller, video, dump=None):
        options = self.options
        robot = runner.uam
        started = monotonic()
        runner.resetRobot()
        ee = robot.getEEPose(toolOffset=robot.kin.toolOffset)[0]
        controller.reference = HoverReference(ee)
        controller.reset()
        runner.warmupController(controller, self.cfg.control.warmup)
        runner.settleController(controller, self.cfg.control.settleTime)

        # The judge keeps the configured destination; the controller now has to see the bowl.
        configured_bowl = None if options.grasp_only else np.asarray(self.cfg.shelfBowlCenter)
        scorer = Evaluator(scene, ITEMS[scene.target], configured_bowl, self.cfg.activeScene == "shelf")
        active = Execution(scene, runner, controller, video, scorer, options.duration, debug=options.debug)

        def observe():
            base, quat = robot.getBasePose()
            spheres = self.self_mask.bodySpheresWorld(base, quat, robot.getArmJointPositions(), robot.kin)
            frames = read_frames(scene, robot, self.cfg.camera, options.wrist_offset)
            return {frame.name: frame for frame in frames}, spheres

        def predict_robot_spheres(pose):
            quat = robot.kin.matrixToQuaternion(robot.kin.rotationZ(pose.yaw))
            return self.self_mask.bodySpheresWorld(pose.base(), quat, pose.joints(), robot.kin)

        description = options.query or ITEMS[scene.target].label
        search = None
        reason = "no_result"
        detail = None
        try:
            # Look for the receptacle while still at the free hovering start, not next to the
            # shelf: a yaw sweep there would swing the arm into the shelf and stall the MPC.
            # It uses the same detect + depth path as the target; nothing about the bowl's
            # location is supplied to the controller.
            # Precedence for the receptacle: a stored landmark wins, then a live look-up,
            # then the declared task landmark. The stored form exists because the turn a
            # live look-up needs perturbs the airframe on the way to the grasp.
            if options.grasp_only:
                bowl, bowl_source = None, "none"
            elif getattr(options, "map", None):
                bowl, bowl_source = self.loadLandmark(options.map, scene), "map"
            elif getattr(options, "bowl_perception", False):
                bowl, bowl_source = self.perceiveBowl(active, robot, observe), "perception"
            else:
                bowl, bowl_source = np.asarray(self.cfg.shelfBowlCenter), "landmark"
            mapping = LocalMap(robot.getBasePose()[0], radius=options.search_radius,
                               z_min=options.min_z, z_max=options.max_z)
            frames, _ = observe()
            planner = ApproachPlanner(mapping, self.cfg.camera, frames,
                                      options.wrist_offset, z_min=options.min_z, z_max=options.max_z,
                                      predict_robot_spheres=predict_robot_spheres,
                                      tiers=TIER_SURFACES if options.scene == "shelf" else None)
            search = Search(active, planner, self.locator, observe, description,
                            options.max_views, options.request_timeout, options.debug, dump,
                            approach=self.approach)
            plan, observation = search.acquire()
            print(f"[active] verified {description!r} at {np.round(observation.center, 3).tolist()}",
                  flush=True)
            if options.dry_run:
                reason = "dry_run_localised"
            else:
                pick_and_place(active, planner, plan, observation, bowl)
                if bowl is None:
                    reason = "extracted" if scorer.extracted else "extraction_unverified"
                else:
                    reason = "placed_in_bowl" if scorer.placed else "placement_unverified"
        except EpisodeFailure as exc:
            reason = str(exc)
            detail = active.last_mpc or (str(exc.__cause__) if exc.__cause__ else None)
        except (RuntimeError, ValueError) as exc:
            reason = "sensor_or_runtime_error"
            detail = str(exc)

        coarse_error = scorer.error_cm(search.first_candidate) if search else None
        found_error = scorer.error_cm(search.confirmed) if search else None
        fine_error = scorer.error_cm(search.refined) if search else None
        source = search.grasp_estimate_source if search else None
        grasp_error = fine_error if source == "refined" else found_error if source else None
        # On these fixtures, two distinct goods are farther than the association radius.
        correct = fine_error if fine_error is not None else found_error
        return {
            "reason": reason, "detail": detail, "phase": active.motion_phase,
            "success": reason in ("extracted", "placed_in_bowl"),
            "found_correct": correct is not None and correct < 8.5,
            "pregrasp_reached": bool(search and search.pregrasp_reached),
            "pregrasp_passed": bool(search and search.pregrasp_passed),
            "insert_started": active.insert_started,
            "extracted": scorer.extracted, "placed": scorer.placed,
            "bowl_source": bowl_source,
            "stages": active.stages,
            "coarse_error_cm": coarse_error, "confirmed_error_cm": found_error,
            "refined_error_cm": fine_error, "grasp_error_cm": grasp_error, "grasp_estimate_source": source,
            "queries": search.queries if search else 0, "views": search.views if search else 0,
            "recovery_views": search.recovery_views if search else 0,
            "candidates": search.candidates if search else 0,
            "planning_attempts": search.planning_attempts if search else [],
            "sim_seconds": round(active.t, 3), "wall_seconds": round(monotonic() - started, 3),
            "query": description,
        }
