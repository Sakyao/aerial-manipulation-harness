"""Public task, observation and EE-action contracts (no simulator imports)."""
from pathlib import Path
import json
import numpy as np

SCENES = ('manipulation_room', 'long_room', 'object_room')
ARM_JOINTS = ('arm_link1_pitch_joint', 'arm_link2_pitch_joint', 'arm_link3_pitch_joint', 'arm_link4_roll_joint')
FINGERS = ('arm_lfinger_joint', 'arm_rfinger_joint')


def action8(value):
    action = np.array(value, dtype=float, copy=True)
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError('Expected finite [tool_x,tool_y,tool_z,qw,qx,qy,qz,jaw] with shape (8,)')
    norm = np.linalg.norm(action[3:7])
    if norm < 1e-8:
        raise ValueError('Tool quaternion must be nonzero')
    action[3:7] /= norm
    action[7] = np.clip(action[7], -1, 1)
    return action


def load_tasks(root, scene, path=None):
    if scene not in SCENES:
        raise ValueError(f'Unknown scene {scene}')
    if path is None:
        path = Path(root) / 'scripts' / 'amg_tasks.json'
    tasks = json.loads(Path(path).read_text())
    if not isinstance(tasks, list) or not tasks:
        raise ValueError('Task file must contain a nonempty JSON list')
    selected = []
    for task in tasks:
        # Accept the old long_room_local filename as a task alias, without changing files.
        name = Path(task.get('usd', '')).stem.replace('long_room_local', 'long_room')
        if name != scene:
            continue
        subs = task.get('subtasks', [task])
        if not subs:
            raise ValueError('Empty subtasks')
        for sub in subs:
            if sub.get('type') not in ('place', 'drawer', 'rotate'):
                raise ValueError('Supported task types: place, drawer, rotate')
            keys = ('target', 'container') if sub['type'] == 'place' else ('check_obj',)
            for key in keys:
                if not isinstance(sub.get(key), str) or not sub[key].startswith('/World/'):
                    raise ValueError(f'Missing absolute USD prim path for {key}')
        selected.append(task)
    if not selected:
        raise ValueError(f'No tasks for {scene} in {path}')
    return selected


def task_paths(task):
    paths = set(task.get('safety_objects', []))
    for sub in task.get('subtasks', [task]):
        paths.update(sub[k] for k in ('target', 'container', 'check_obj') if k in sub)
    return sorted(paths)
