"""Original quad/Panda embodiment configuration, separate from task semantics."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
ARM_JOINTS = tuple((f'panda_joint{i}' for i in range(1, 8)))
FINGERS = ('panda_finger_joint1', 'panda_finger_joint2')
PLACE_ARM_DEG = [0.0, -45.0, 0.0, -45.0, 0.0, 180.0, 45.0]
DRAWER_ARM_DEG = [0.0, -45.0, 0.0, -90.0, 0.0, 135.0, 135.0]

def task_for_robot(task):
    """Copy task semantics and apply only Panda-specific geometry, posture and gripper calibration."""
    t = deepcopy(task)
    t['robot'] = 'airvla'
    t['orientation_tracking_tolerance_deg'] = 5.
    t['orientation_position_tolerance_m'] = .03
    t['arm_init_deg'] = PLACE_ARM_DEG.copy()
    t['place_arm_preference_deg'] = PLACE_ARM_DEG.copy()
    t['drawer_arm_preference_deg'] = DRAWER_ARM_DEG.copy()
    t['place_tool_quaternion_wxyz'] = Rotation.from_matrix(np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)).as_quat()[[3, 0, 1, 2]].tolist()
    t['drawer_tool_quaternion_wxyz'] = Rotation.from_matrix(np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)).as_quat()[[3, 0, 1, 2]].tolist()
    for s in t.get('subtasks', [t]):
        if s.get('type') == 'place' and ('banana' in s['target'] or 'cube' in s['target']):
            offset = list(s.get('grasp_offset_m', [0, 0, 0.045]))
            offset[0] = 0.0
            offset[1] = 0.0
            s['grasp_offset_m'] = offset
        if s.get('type') == 'place':
            target = s['target']
            offset = list(s.get('grasp_offset_m', [0.0, 0.0, 0.045]))
            # TCP is 65 mm ahead of the hand. Its palm reaches the TCP plane;
            # keep that plane above the rim/top, while fingers extend 47 mm
            # further into the grasp. Heights are robot geometry calibration.
            if 'mug' in target:
                offset = [0.0, -0.04, max(float(offset[2]), 0.02)]
            elif 'meat_can' in target:
                offset[2] = 0.05
            elif 'sugar_box' in target:
                offset[2] = 0.07
            elif 'cleanser' in target:
                offset[2] = 0.085
            elif 'yellow_bowl' in target:
                offset[2] = 0.02
            elif 'banana' in target and t.get('usd') != 'manipulation_room.usd':
                offset[2] = 0.045
            elif 'bolt' in target:
                offset[0] = 0.0
            s['grasp_offset_m'] = offset
            if 'banana' in target and t.get('usd') == 'object_room.usd':
                # Open before the pads reach the basket floor; gravity settles
                # the payload at the unchanged placement goal.
                s['release_clearance_m'] = 0.02
        if s.get('type') == 'drawer':
            # Leave enough opening for flight tracking error and keep the
            # broad palm clear of the adjacent handle on the middle drawer.
            s['pregrasp_jaw'] = 1.0
            s['track_handle_before_grasp'] = True
            s['contact_arrival_tolerance_m'] = 0.005
            s['precise_grasp'] = True
            # Finger tips extend beyond the TCP; clear the handle before rising.
            s['withdraw_after_release_m'] = [0., 0.12, 0.]
            s['withdraw_speed_m_s'] = 0.06
            s['contact_release_jaw'] = 1.0
            handle = list(s['handle_offset_m'])
            handle[1] += 0.01
            handle[2] = 0.0085
            s['handle_offset_m'] = handle
        s['precise_approach'] = True
        s['approach_tolerance_m'] = 0.005
        s['motion_speed_m_s'] = 0.15
        s['contact_speed_m_s'] = 0.08
        s['release_finger_m'] = 0.032
        s['release_arrival_finger_m'] = 0.025 if 'bowl' in s.get('container', '') else 0.032
        s['release_jaw'] = 0.65 if 'bowl' in s.get('container', '') else 1.0
        s['min_loaded_finger_m'] = 0.0015
        s['max_loaded_finger_m'] = 0.0398
    return t

def scene_config(root, args, report, task):
    """Spawn the original quad/Panda geometry as one floating articulation."""
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sensors import CameraCfg
    from .kinematics import PandaKinematics
    path = '/World/envs/env_0/Robot'
    cfg = InteractiveSceneCfg(num_envs=1, env_spacing=5.0)
    model = PandaKinematics(root / 'amg_generated/airvla_quad_panda.usda')
    init = np.deg2rad(task['arm_init_deg'])
    q = Rotation.from_euler('z', task.get('base_yaw_deg', 0.0), degrees=True).as_quat()[[3, 0, 1, 2]]
    sub = task.get('subtasks', [task])[0]
    target = np.asarray(report['objects'][sub.get('target', sub.get('check_obj'))])
    tool = np.asarray(task.get('spawn_tool_position_m', target + [0, 0, 0.35]))
    configured_base = args.base if args.base is not None else task.get('spawn_base_position_m')
    base = (np.asarray(configured_base) if configured_base is not None
            else tool - model.forwardKinematics([0, 0, 0], q, init)[0])
    joint_pos = {n: float(v) for n, v in zip(ARM_JOINTS, init)}
    joint_pos.update({n: 0.04 for n in FINGERS})
    cfg.light = AssetBaseCfg(prim_path='/World/NativeLight', spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    cfg.robot = ArticulationCfg(prim_path=path, articulation_root_prim_path='/Geometry/chassis', spawn=sim_utils.UsdFileCfg(usd_path=str(root / 'amg_generated/airvla_quad_panda.usda'), articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False)), init_state=ArticulationCfg.InitialStateCfg(pos=tuple(base), joint_pos=joint_pos), actuators={'shoulder': ImplicitActuatorCfg(joint_names_expr=['panda_joint[1-4]'], stiffness=0.0, damping=1.0, armature=0.1, joint_effort_limit=87.0), 'wrist': ImplicitActuatorCfg(joint_names_expr=['panda_joint[5-7]'], stiffness=0.0, damping=1.0, armature=0.01, joint_effort_limit=12.0), 'gripper': ImplicitActuatorCfg(joint_names_expr=list(FINGERS), stiffness=2000.0, damping=80.0, armature=0.001, joint_effort_limit=40.0)})
    if getattr(args, 'airvla_hybrid_policy', False):
        from ...policy_cameras import training_camera_configs

        for name, camera in training_camera_configs(root / 'environments' / f'{args.scene}.usd', path).items():
            setattr(cfg, name, camera)
    elif args.cameras:
        # Keep the observation names shared with AMG, with mounts calibrated to
        # the native arm workspace rather than copied from the other robot.
        front_position = np.array([0.0, -0.18, -0.05])
        direction = model.local(np.deg2rad(PLACE_ARM_DEG))[:3, 3] - front_position
        view_x = direction / np.linalg.norm(direction)
        view_y = np.cross([0.0, 0.0, 1.0], view_x)
        view_y /= np.linalg.norm(view_y)
        view_z = np.cross(view_x, view_y)
        front_rotation = Rotation.from_matrix(np.column_stack([view_x, view_y, view_z]))
        mounts = {
            'front': ('chassis', tuple(front_position), tuple(front_rotation.as_quat())),
            'wrist': ('panda_hand', (0.0, 0.0, 0.05),
                      tuple(Rotation.from_matrix(model.tool_rotation).as_quat())),
        }
        for name, (parent, position, quaternion) in mounts.items():
            setattr(cfg, name, CameraCfg(
                prim_path=f'{path}/Geometry/{parent}/PolicyCamera',
                width=224, height=224, update_period=0.1,
                data_types=['rgb', 'distance_to_image_plane'],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=20.0, horizontal_aperture=20.955),
                offset=CameraCfg.OffsetCfg(pos=position, rot=quaternion, convention='world'),
                update_latest_camera_pose=True))
    if args.video:
        perspective = args.video_camera == 'perspective'
        cfg.overview = CameraCfg(prim_path='/World/envs/env_0/CameraOverview', width=640 if perspective else 960, height=480 if perspective else 720, data_types=['rgb'], update_period=0.0, spawn=None if perspective else sim_utils.PinholeCameraCfg(focal_length=20.0, horizontal_aperture=20.955))
    return cfg
