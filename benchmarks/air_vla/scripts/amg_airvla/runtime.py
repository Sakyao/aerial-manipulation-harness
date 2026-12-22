"""Single-environment PhysX task runner, separate from scene/policy/control modules."""
import importlib
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .contract import ARM_JOINTS, FINGERS, action8, task_paths
from .task_judge import TaskJudge, PROTOCOL


def scene_config(root, args, report, task):
    if getattr(args,'robot','amg')=='airvla':
        from .robots.airvla.profile import scene_config as native_config
        return native_config(root,args,report,task)
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from amg.config.subconfigs import CameraParams, ControlParams
    from amg.isaac.asset_cfg import UamAssetCfg
    robot_path = '/World/envs/env_0/Robot'
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.)
    sub = task.get('subtasks', [task])[0]
    target = report['objects'][sub.get('target', sub.get('check_obj'))]
    base = args.base if args.base is not None else [report['table_min'][0] - .65,
            float(target[1]), report['table_max'][2] + (.65 if args.arm_mount == 'below' else .25)]
    asset = UamAssetCfg()
    arm_init = task.get('arm_init_deg',ControlParams.armInitDeg) if args.scripted else ControlParams.armInitDeg
    if args.scripted and 'arm_init_deg' in task and args.base is None:
        from .mount import MountedKinematics
        from scipy.spatial.transform import Rotation
        initial_q=Rotation.from_euler('z',task.get('base_yaw_deg',0.),degrees=True).as_quat()[[3,0,1,2]]
        offset = MountedKinematics(args.arm_mount).forwardKinematics([0,0,0],initial_q,np.deg2rad(arm_init))[0]
        base = (np.asarray(task.get('spawn_tool_position_m',np.array(target)+[0,0,.035+.25]))-offset).tolist()
    joint_pos = {name: float(np.deg2rad(v)) for name, v in zip(ARM_JOINTS, arm_init)}
    joint_pos.update({n: asset.gripperOpenPos for n in FINGERS})
    cfg.light = AssetBaseCfg(prim_path='/World/AMGLight',
                             spawn=sim_utils.DomeLightCfg(intensity=2000.))
    cfg.robot = ArticulationCfg(
        prim_path=robot_path, articulation_root_prim_path='/Geometry/base_link',
        spawn=sim_utils.UsdFileCfg(usd_path=str(root / 'amg_generated' / ('amg_physx_below.usda' if args.arm_mount == 'below' else 'amg_physx.usda'))),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(base), joint_pos=joint_pos),
        actuators={'arm': ImplicitActuatorCfg(joint_names_expr=list(ARM_JOINTS),
                     stiffness=asset.armStiffness, damping=asset.armDamping, armature=asset.armature,
                     joint_effort_limit=asset.effortLimit),
                   'gripper': ImplicitActuatorCfg(joint_names_expr=list(FINGERS),
                     stiffness=asset.gripperStiffness, damping=asset.gripperDamping,
                     armature=asset.armature, joint_effort_limit=asset.gripperEffortLimit)})
    if args.cameras:
        values = CameraParams()
        for label, parent in [('front','base_link'), ('wrist','ee_tool')]:
            camera_rotation = tuple(getattr(values,label+'Rot'))
            if label == 'wrist' and args.arm_mount == 'below':
                # Roll around the camera's +X viewing axis; retain its viewing ray.
                from scipy.spatial.transform import Rotation
                camera_rotation = tuple((Rotation.from_quat(camera_rotation) *
                                         Rotation.from_rotvec([np.pi,0.,0.])).as_quat())
            setattr(cfg, label, CameraCfg(
                prim_path=f'{robot_path}/Geometry/{parent}/Camera', update_period=1/values.fps,
                width=getattr(values,label+'RgbWidth'), height=getattr(values,label+'RgbHeight'),
                data_types=['rgb','distance_to_image_plane'],
                spawn=sim_utils.PinholeCameraCfg(focal_length=getattr(values,label+'FocalLength'),
                                                horizontal_aperture=values.aperture),
                offset=CameraCfg.OffsetCfg(pos=tuple(getattr(values,label+'Offset')),
                                          rot=camera_rotation, convention='world'),
                update_latest_camera_pose=True))
    if args.video:
        perspective=getattr(args,'video_camera','overview')=='perspective'
        cfg.overview = CameraCfg(prim_path='/World/envs/env_0/CameraOverview',width=640 if perspective else 960,height=480 if perspective else 720,
                        data_types=['rgb'],update_period=0.,
                        spawn=None if perspective else sim_utils.PinholeCameraCfg(focal_length=20.,horizontal_aperture=20.955))
    return cfg


def offset_pose(pose, original, requested):
    """Rebase the first seeded rigid pose, never the preceding trial's final pose."""
    from scipy.spatial.transform import Rotation
    result = pose.copy()
    dx, dy, yaw = np.subtract(requested, original)
    result[0, :2] += (dx, dy)
    delta = Rotation.from_euler("z", yaw, degrees=True)
    result[0, 3:] = (delta * Rotation.from_quat(pose[0, 3:])).as_quat()
    return result


class BatchScene:
    """Live post-warmup state of free props outside Isaac Lab's InteractiveScene."""

    def __init__(self, sim, scene, stage, trial):
        from .settling import dynamic_scene_views
        self.sim, self.scene = sim, scene
        self.target = trial.target
        self.offset = tuple(trial.case["offset"])
        self.bodies = {}
        for path, body in dynamic_scene_views(stage, sim).items():
            view = body.view
            self.bodies[path] = (view, view.get_transforms().numpy().copy(),
                                 view.get_velocities().numpy().copy())
        if self.target not in self.bodies:
            raise ValueError(f"Missing dynamic grasp target {self.target}")

    def save_settled_background(self):
        # Only the target and the robot vary across this paired seed series.
        # Replaying first-step contacts on clutter can introduce new rocking.
        # Take this snapshot once, before any grasp, never from a trial end.
        for path, (view, _, _) in self.bodies.items():
            if path != self.target:
                self.bodies[path] = (view, view.get_transforms().numpy().copy(),
                                      view.get_velocities().numpy().copy())

    def restore(self, trial):
        import warp as wp
        device = self.scene["robot"].device
        indices = wp.array([0], dtype=wp.uint32, device=device)
        for path, (view, pose, velocity) in self.bodies.items():
            if path == self.target:
                pose = offset_pose(pose, self.offset, trial.case["offset"])
            view.set_transforms(wp.array(pose, dtype=wp.float32, device=device), indices)
            view.set_velocities(wp.array(velocity, dtype=wp.float32, device=device), indices)


class KitBatch(ExitStack):
    """Reuse one physics scene for compatible seeded planar grasp trials."""

    def __init__(self):
        super().__init__()
        self.started = False
        self.cached = None
        self.key = None

    def launch(self, cfg, launcher):
        from isaaclab.app import launch_simulation
        if not self.started:
            self.enter_context(launch_simulation(cfg, launcher))
            self.started = True
            return
        import gc
        import omni.usd
        from isaaclab.sim import SimulationContext
        old = SimulationContext.instance()
        old.stop()
        old.clear_instance()
        del old
        gc.collect()
        if omni.usd.get_context().new_stage() is False:
            raise RuntimeError("Could not create a fresh stage for the next trial")


def run(root, args, task, report, *, grasp_trial=None, kit=None):
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_physx.physics import PhysxCfg
    from amg.config.subconfigs import ControlParams
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    physics_dt, control_dt = ControlParams.physicsDt, ControlParams.controlDt
    decimation = round(control_dt / physics_dt)
    launcher = dict(device=args.device, headless=not args.gui, enable_cameras=args.cameras or args.video,
                    require_kit=True, physics='physx', multi_gpu=False,
                    visualizer=['kit'] if args.gui else ['none'], visualizer_explicit=True)
    sim_cfg = SimulationCfg(dt=physics_dt, device=args.device, physics=PhysxCfg(),
                            gravity=(0,0,-9.81), enable_scene_query_support=True,
                            use_fabric=True)
    started = perf_counter()
    cache_key = None
    if (kit is not None and grasp_trial is not None and args.robot == "airvla"
            and args.scene == "manipulation_room" and grasp_trial.target == "/World/meat_can"
            and not grasp_trial.uses_training_views and not grasp_trial.scene_spawn
            and not grasp_trial.approach and args.video_camera == "overview"):
        cache_key = (root, args.scene, args.task_index, grasp_trial.target, args.device,
                     args.cameras, args.video, bool(grasp_trial.guard))
    reuse = cache_key is not None and kit.key == cache_key and kit.cached is not None
    if kit is not None and not reuse:
        kit.cached = None
        kit.key = cache_key
        kit.launch(sim_cfg, launcher)
    with nullcontext() if kit is not None else launch_simulation(sim_cfg, launcher):
        from pxr import UsdGeom
        import omni.usd
        from isaaclab.scene import InteractiveScene
        from .robot_io import AmgRobotIO
        from .control import AmgControlPipeline
        from .policy import sensor_observation
        from .contact_expert import make_expert
        from amg.core.control.loop import MpcSolveError
        from scipy.spatial.transform import Rotation
        sim = kit.cached.sim if reuse else SimulationContext(sim_cfg)
        stage = omni.usd.get_context().get_stage()
        if not reuse:
            world = UsdGeom.Xform.Define(stage, '/World')
            world.GetPrim().GetReferences().AddReference(str(root/'amg_generated'/f'{args.scene}.usda'), '/World')
        if grasp_trial is not None:
            task = grasp_trial.start_task(task, report)
        cfg = scene_config(root, args, report, task)
        grasp_training_views = ()
        if grasp_trial is not None:
            if grasp_trial.uses_training_views:
                from .policy_cameras import training_camera_configs
                training_cameras = training_camera_configs(root / 'environments' / f'{args.scene}.usd',
                                                           '/World/envs/env_0/Robot')
                for name, camera in training_cameras.items():
                    setattr(cfg, name, camera)
                grasp_training_views = tuple(training_cameras)
            if not reuse:
                grasp_trial.prepare(stage, cfg, task)
        video_camera_info=None
        if args.video and args.video_camera=='perspective':
            from .recording import copy_scene_perspective
            video_camera_info=copy_scene_perspective(stage,root/'environments'/f'{args.scene}.usd',cfg.overview.prim_path)
        guard_trial = grasp_trial is not None and getattr(grasp_trial, 'guard', None) is not None
        execution = {}
        if getattr(args, "policy", "") == "ambench_harness.adapters.airvla_policy:make_policy":
            import os
            from pathlib import Path as RequestPath
            execution = json.loads(RequestPath(os.environ["AIRVLA_HARNESS_REQUEST"]).read_text())["config"].get("grasp_execution", {})
        guard_policy = execution.get("approach") == "force_guarded"
        if guard_trial or guard_policy:
            from ambench_harness.tools.contact_guard import install, forces
            install(cfg, cfg.robot, "quad_panda", decimation if guard_trial else decimation * max(1, round(.1 / control_dt)))
        if reuse:
            scene = kit.cached.scene
        else:
            scene = InteractiveScene(cfg)
            sim.reset()
        scene.reset()
        if reuse:
            kit.cached.restore(grasp_trial)
        elif cache_key is not None:
            kit.cached = BatchScene(sim, scene, stage, grasp_trial)
        if kit is not None and grasp_trial is not None:
            print(f"[batch] reused_physics={reuse} seed={grasp_trial.case['seed']}", flush=True)
        # Explicit one-time robot reset: the source USD has a +1 m authored base pose.
        # Spawning the articulation alone does not apply the desired root/joint state.
        robot = scene['robot']
        initial_xyzw=Rotation.from_euler('z',task.get('base_yaw_deg',0.),degrees=True).as_quat()
        root_pose = torch.tensor([[*cfg.robot.init_state.pos,*initial_xyzw]],device=robot.device,dtype=torch.float32)
        joints = torch.zeros((1,len(robot.joint_names)),device=robot.device)
        for name,value in cfg.robot.init_state.joint_pos.items():
            joints[0,robot.joint_names.index(name)] = value

        def restore_robot_start():
            robot.write_root_pose_to_sim_index(root_pose=root_pose)
            robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1,6),device=robot.device))
            robot.write_joint_state_to_sim_index(position=joints,velocity=torch.zeros_like(joints))
            robot.actuators.target_command.set_position_index(value=joints,env_ids=[0])
            if reuse:
                robot.actuators.target_command.set_effort_index(value=torch.zeros_like(joints),env_ids=[0])
            scene.write_data_to_sim()
            sim.forward()
            scene.update(physics_dt)

        restore_robot_start()
        native=getattr(args,'robot','amg')=='airvla'
        if native:
            from .robots.airvla.mpc.robot_io import WholeBodyRobotIO
            from .robots.airvla.pipeline import NativePipeline
            io=WholeBodyRobotIO(scene['robot'],root/'amg_generated/airvla_quad_panda.usda')
            pipeline=NativePipeline(io,output,config_path=getattr(args,'mpc_config',None))
            if not np.isclose(pipeline.dt,control_dt):
                raise ValueError('MPC control_seconds must equal the simulation control period')
        else:
            io = AmgRobotIO(scene['robot'], mount=args.arm_mount)
            pipeline = AmgControlPipeline(io, output, arm_preference=task.get('arm_init_deg') if args.scripted else None)
        initial_actual_base = io.getBasePose()[0].copy()
        settling_started = perf_counter()
        from .settling import wait_until_settled
        try:
            startup = wait_until_settled(stage,sim,scene,pipeline,io,physics_dt,control_dt,output,gui=args.gui)
        except (MpcSolveError,RuntimeError,ValueError) as error:
            failure=dict(execution_reason='startup_settling_failed',error=str(error),success=False)
            (output/'result.json').write_text(json.dumps(failure,indent=2))
            print(json.dumps(failure),flush=True)
            return 1
        settled_at = perf_counter()
        if not startup['ready']:
            failure=dict(execution_reason='scene_not_settled',success=False,startup_settling=startup)
            (output/'result.json').write_text(json.dumps(failure,indent=2))
            print(json.dumps(failure),flush=True)
            return 1
        if cache_key is not None and not reuse:
            kit.cached.save_settled_background()
        if native and grasp_trial is not None and grasp_trial.restore_after_settling:
            restore_robot_start()
            pipeline = NativePipeline(io,output,config_path=getattr(args,'mpc_config',None))
            print("[startup] restored the demonstrator robot start after scene settling", flush=True)
        print(f"[startup] scene ({startup['dynamic_body_count']} bodies) and robot stable after {startup['elapsed_seconds']:.2f} s; task/video clock starts now",flush=True)
        pipeline.start_task()
        task_start_actual_base = io.getBasePose()[0].copy()
        from .scoring_io import PoseView
        pose_cache = {}
        def XFormPrim(path):
            if path not in pose_cache:
                pose_cache[path] = PoseView(stage, sim, path)
            return pose_cache[path]
        def pose(path):
            p, q = XFormPrim(path).get_world_poses()
            return p[0].copy(), q[0].copy()
        # Retain AIR-VLA's public scoring class; only adapt where it reads robot poses.
        import vla_evaluator_final as evaluator_module
        class ToolView:
            def get_world_poses(self):
                p,q,_ = io.getEEPose(toolOffset=io.kin.toolOffset)
                return p[None],q[None]
        evaluator_module.omni = omni
        evaluator_module.R = Rotation
        evaluator_module.XFormPrim = lambda path: ToolView() if path == '/AMGTool' else XFormPrim(path)
        paths = task_paths(task)
        poses = {path: pose(path) for path in paths}
        initial = {path: {'pos': p, 'quat': q} for path, (p, q) in poses.items()}
        judge = TaskJudge(task, poses)
        saver = SimpleNamespace(initial_states=initial)
        evaluator = evaluator_module.Evaluator(saver, '/AMGTool', task.get('safety_objects', []),
                         base_pose_reader=lambda: tuple(v[None] for v in io.getBasePose()))
        evaluator.reset_task(task)
        # Preserve the settled reference exactly, rather than snapping it to a
        # measured pose that still has servo/kinematic tracking residual.
        command = pipeline.current_action()
        start, quat = command[:3].copy(), command[3:7].copy()
        expert = make_expert(dict(task,settle_seconds=0.,arm_mount=args.arm_mount), pose, start, quat) if args.scripted else None
        policy = None
        if args.policy:
            module, name = args.policy.split(':',1)
            policy = getattr(importlib.import_module(module),name)(args.scene,task['cmd'])
            if not callable(policy):
                raise TypeError('Policy factory must return a callable')
            if callable(getattr(policy, 'reset', None)):
                policy.reset()
        hybrid_policy = getattr(args, 'airvla_hybrid_policy', False)
        if hybrid_policy:
            from vla_evaluator_final import CAMERAS

            camera_names = CAMERAS
        else:
            camera_names = ('front', 'wrist', *grasp_training_views)
        cameras = {name: scene[name] for name in camera_names} if args.cameras else {}
        video = None
        if args.video:
            from .recording import OverviewVideo
            sub = task.get('subtasks',[task])[0]
            focus = np.array(report['objects'][sub.get('target',sub.get('check_obj'))])
            focus[2] += .65
            camera = scene['overview']
            if args.video_camera=='overview':
                camera.set_world_poses_from_view((focus+[-2.5,-2.5,1.5]).reshape(1,3),focus.reshape(1,3))
            filename='perspective.mp4' if args.video_camera=='perspective' else 'overview.mp4'
            video = OverviewVideo(camera, output/filename, physics_dt, async_encode=grasp_trial is not None)
        policy_stride = decimation * max(1, round(.1 / control_dt))
        render_stride = max(1, round(.1 / physics_dt))
        hybrid_action_index = 0

        camera_shapes = {}
        camera_statistics = {}
        max_tool_position_error_m = 0.
        max_tool_rotation_error_rad = 0.
        steps = 0
        reason = 'time_limit'
        legacy_scoring_first_step = None
        final_mpc_status = None
        with (output/'trace.jsonl').open('w', buffering=1) as trace:
            try:
                for k in range(args.steps if args.steps is not None else round(args.duration / physics_dt)):
                    if sim.is_stopped():
                        reason = 'simulation_stopped';break
                    t = k*physics_dt
                    hybrid_tick = hybrid_policy and k == round(hybrid_action_index / (20 * physics_dt))
                    grasp_render = (grasp_training_views and k % decimation == 0
                                    and grasp_trial.needs_observation(t))
                    if args.gui or hybrid_tick or grasp_render or (video and k % video.stride == 0) or (
                            cameras and not hybrid_policy and k % render_stride == 0):
                        sim.forward()
                        sim.render()
                    if video: video.capture(k)
                    if cameras and k == decimation:
                        sample = sensor_observation(io,cameras,task['cmd'],t)
                        camera_shapes = {n:{key:list(value.shape) for key,value in data.items()}
                                         for n,data in sample['cameras'].items()}
                        camera_statistics = {n:dict(rgb_mean=float(data['rgb'].mean()),
                                                   rgb_min=int(data['rgb'].min()),
                                                   rgb_max=int(data['rgb'].max()),
                                                   finite_depth_fraction=(float(np.isfinite(data['depth_m']).mean())
                                                                          if 'depth_m' in data else None))
                                             for n,data in sample['cameras'].items()}
                    if hybrid_tick:
                        command = action8(policy(sensor_observation(io, cameras, task['cmd'], t)))
                        hybrid_action_index += 1
                    if k % decimation == 0:
                        # No physics step between scoring, the decision and its trace.
                        feedback, fingers = io.read_control_state()
                        ee, fk_quat = feedback['tool_pos'], feedback['tool_quat_wxyz']
                        jaw = feedback['gripper_finger_m']
                        measured_ee, measured_quat = io.measured_tool_pose()
                        tool_error = float(np.linalg.norm(ee-measured_ee))
                        angle_error = float(2*np.arccos(np.clip(abs(np.dot(fk_quat,measured_quat))/(np.linalg.norm(fk_quat)*np.linalg.norm(measured_quat)),0,1)))
                        max_tool_position_error_m = max(max_tool_position_error_m,tool_error)
                        max_tool_rotation_error_rad = max(max_tool_rotation_error_rad,angle_error)
                        # The same physical observer judges every controller.
                        poses = {path: pose(path) for path in paths}
                        judged = judge.update(t, poses, measured_ee, jaw)
                        if expert:
                            command = (expert.advance(t,ee,jaw,tool_quaternion=measured_quat)
                                       if native and hasattr(expert,'reference') else expert.advance(t,ee,jaw))
                        elif grasp_trial is not None:
                            observation = (sensor_observation(io,cameras,task['cmd'],t,robot=feedback)
                                           if grasp_trial.needs_observation(t)
                                           else {'time_s': t, 'robot': {'gripper_finger_m': jaw}})
                            grasp_trial.finger_positions = fingers
                            if guard_trial:
                                grasp_trial.force_samples = forces(scene)
                            command = action8(grasp_trial.update(
                                observation, cameras, lambda p: poses[p] if p in poses else pose(p),
                                command, measured_ee, measured_quat))
                            if grasp_trial.done:
                                reason = grasp_trial.outcome
                                break
                        elif policy and not hybrid_policy and k % policy_stride == 0:
                            if guard_policy or execution.get("closure_check") == "measured_contact_region":
                                policy.finger_positions = fingers
                                if guard_policy:
                                    policy.force_samples = forces(scene)
                            command = action8(policy(sensor_observation(io,cameras,task['cmd'],t)))
                        if expert and getattr(pipeline,'uses_expert_posture',True) and hasattr(expert,'arm_preference'):
                            mpc=pipeline.controller.mpc
                            mpc.cfg.default_arm_angle_deg=list(expert.arm_preference)
                            mpc.defaultEeOffset=mpc.computeDefaultEeOffset()
                        source = grasp_trial if grasp_trial is not None else getattr(policy, "policy", None)
                        posture = getattr(source, "posture", None)
                        result = (pipeline.step(command,t) if posture is None
                                  else pipeline.step(command,t,posture=posture))
                        final_mpc_status = int(result['status'])
                        evaluator.update(task, pipeline.controller.lastGripper < .031)
                        if all(evaluator.subtasks_done) and legacy_scoring_first_step is None:
                            legacy_scoring_first_step = k
                        linear_world, _, angular_body = io.getBaseVelocity()
                        row = dict(time_s=t, tool=ee.tolist(), measured_tool=measured_ee.tolist(),
                                   action_position_error_m=float(np.linalg.norm(command[:3]-measured_ee)),
                                   action_rotation_error_rad=float(2*np.arccos(np.clip(abs(np.dot(command[3:7],measured_quat)),0,1))),
                                   tool_position_error_m=tool_error, tool_rotation_error_rad=angle_error,
                                   base=feedback['base_pos'].tolist(), base_quat_wxyz=feedback['base_quat_wxyz'].tolist(),
                                   base_linear_velocity_world=linear_world.tolist(),
                                   base_angular_velocity_body=angular_body.tolist(),
                                   tool_quat_wxyz=fk_quat.tolist(),
                                   arm_joint_velocities=feedback['arm_joint_vel'].tolist(),
                                   action=command.tolist(), solver_status=final_mpc_status,
                                   motors=pipeline.platform.lastMotors.tolist(),
                                   arm_joints=feedback['arm_joint_pos'].tolist(),
                                   arm_targets=pipeline.controller.lastArmCmd.tolist(),
                                   arm_target_velocity=result['arm_target_velocity'].tolist(),
                                   arm_slew_limited=result['arm_slew_limited'].tolist(),
                                   base_force=pipeline.controller.lastForce.tolist(),
                                   base_torque=pipeline.controller.lastTorque.tolist(),
                                   gripper_finger_m=jaw,
                                   subtasks=list(judge.subtasks_done),
                                   legacy_subtasks=list(evaluator.subtasks_done),
                                   objects={p: pos.tolist() for p, (pos, _) in poses.items()},
                                   object_quaternions={p: quat.tolist() for p, (_, quat) in poses.items()})
                        if native:
                            row['mpc_status']=final_mpc_status
                            row['arm_mpc_targets']=result['arm_mpc_targets'].tolist()
                            for field in ['arm_joint_torques','motor_thrusts_n','mpc_predicted_state','mpc_disturbance']:
                                row[field]=result[field].tolist()
                            for field in ['mpc_solve_time_s','mpc_cost','mpc_residuals','mpc_rti_passes','mpc_warm_start_recovery']:
                                row[field]=result[field]
                        else:row.update(mpc_status=final_mpc_status,arm_mpc_targets=result['arm_mpc_targets'].tolist())
                        if expert:
                            row.update(expert_subtask=expert.index, expert_stage=expert.stage,
                                       expert_phase=expert.phase, reference_bias=expert.bias.tolist())
                        trace.write(json.dumps(row)+'\n')
                        if native and k % round(5./physics_dt) == 0:
                            print(f"[whole-body-mpc] t={t:.1f}s phase={row.get('expert_phase','policy')} "
                                  f"position_error={row['action_position_error_m']:.4f}m "
                                  f"solve={row['mpc_solve_time_s']*1000:.1f}ms status={final_mpc_status}",flush=True)
                        if grasp_trial is None and judged['success']:
                            reason = 'task_success';break
                        if expert and expert.completed and expert.failure:
                            reason = expert.failure;break
                    pipeline.hold()
                    scene.write_data_to_sim()
                    sim.step(render=False)
                    scene.update(physics_dt)
                    steps = k+1
            except MpcSolveError as error:
                reason='controller_failed' if native else 'mpc_failed'
                trace.write(json.dumps({'error':str(error),'time_s':steps*physics_dt})+'\n')
            finally:
                if video:
                    try:
                        sim.render()
                        video.capture(steps,force=True)
                    finally:
                        video.close()
                close = getattr(policy,'close',None)
                if callable(close):close()
                if grasp_trial is not None:
                    grasp_trial.close()
        scores = evaluator.calculate_scores(task)
        if not task.get('safety_objects'):
            scores['total_score'] -= scores['safety_score']
            scores['safety_score'] = None
        summary = dict(episode_budget_seconds=args.duration,robot='airvla' if native else 'amg',arm_dof=len(io.armJointIndices),rotor_count=len(pipeline.platform.lastMotors),
                       actuation_mode=getattr(pipeline,'actuation_mode','joint_position'),
                       control_revision=pipeline.revision if native else 'continuous_startup_and_reference_handover_20261130',
                       startup_settling=startup,task_start_actual_base=task_start_actual_base.tolist(),
                       video_starts_after_settling=True,arm_mount='original_airvla_mount' if native else args.arm_mount,
                       robot_configuration=getattr(pipeline,'hardware_metadata',None),total_mass_kg=io.dynamics.totalMass,
                       max_tool_position_error_m=max_tool_position_error_m,
                       max_tool_rotation_error_rad=max_tool_rotation_error_rad, camera_shapes=camera_shapes, camera_statistics=camera_statistics, scene=args.scene,task=task,steps=steps,simulation_seconds=steps*physics_dt,
                       policy='privileged_scripted' if expert else ('sensor_policy' if policy else 'hold'),
                       action_semantics='world tool-tip XYZ, WXYZ orientation, jaw [-1,1]',
                       execution_reason=reason, success=judge.report()['success'],
                       success_protocol=PROTOCOL, legacy_success=all(evaluator.subtasks_done),
                       score_protocol='airvla_legacy', legacy_scores=scores,
                       benchmark_first_success_step=steps if judge.report()['success'] else None,
                       legacy_first_success_step=legacy_scoring_first_step, scores=scores,
                       expert_completed=expert.completed and expert.failure is None if expert else None,
                       scoring='AIR-VLA legacy scores; task success uses ' + PROTOCOL,
                       control=pipeline.solver_name if native else 'AMG MPC with selected mount geometry + L1 + local PX4 allocator',
                       initial_base=cfg.robot.init_state.pos, initial_actual_base=initial_actual_base.tolist(),
                       hardware_calibration='Source quad geometry and explicit simulation presets; not measured calibration' if native else 'existing AMG placeholder rotor geometry; not measured calibration')
        if kit is not None:
            summary['batch_timing'] = dict(reused_physics=reuse, setup_s=settling_started-started,
                                           settling_s=settled_at-settling_started,
                                           execution_s=perf_counter()-settled_at)
        summary['physical_verification'] = judge.report()
        if grasp_trial is not None:
            summary['grasp_trial'] = grasp_trial.report(reason)
        if expert:
            summary['expert_diagnostics'] = expert.task_verification()
        if video:
            summary['video_camera'] = args.video_camera
            summary['video_camera_info'] = video_camera_info
            summary['video'] = video.path.name
            summary['video_frames'] = video.frames
            if video.async_encode:
                summary['video_timing'] = video.writer.metrics()
        (output/'result.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2),flush=True)
        return 0 if reason not in ('mpc_failed','controller_failed','simulation_stopped') else 1
