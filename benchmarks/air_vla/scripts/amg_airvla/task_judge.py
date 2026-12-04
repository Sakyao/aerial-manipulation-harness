"""Policy-independent physical task judging from measured world state only."""
from collections import deque
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

PROTOCOL = 'airvla_amg_physical_v1'


def successful_result(result):
    """Admit current judged runs, or explicitly recognize historical expert runs."""
    proof = result.get('physical_verification', {})
    if result.get('success_protocol') == PROTOCOL:
        return (result.get('execution_reason') == 'task_success' and
                result.get('success') is True and proof.get('success') is True and
                proof.get('protocol') == PROTOCOL)
    return (not result.get('success_protocol') and
            result.get('execution_reason') == 'expert_completed' and
            result.get('expert_completed') is True and proof.get('success') is True)


def _rotation(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


class TaskJudge:
    """Observe actual motion; no expert phase, intended action or controller access.

    Independent placements may finish in either order. Contact operations depend
    on preceding subtasks; placements after a contact depend on that contact.
    Explicit depends_on indices can override this default dependency graph.
    """
    @staticmethod
    def required_paths(task):
        return sorted({s[k] for s in task.get('subtasks', [task])
                       for k in ('target', 'container', 'check_obj') if k in s})

    def __init__(self, task, initial_poses):
        self.subtasks = deepcopy(task.get('subtasks', [task]))
        if not self.subtasks:
            raise ValueError('Task must contain subtasks')
        self.paths = self.required_paths(task)
        self.initial = self._poses(initial_poses)
        self.dependencies = []
        for i, sub in enumerate(self.subtasks):
            if sub.get('type') not in ('place', 'drawer', 'rotate'):
                raise ValueError('Unsupported task type')
            if sub['type'] == 'place':
                sub['target']; sub['container']
                default = [j for j, prev in enumerate(self.subtasks[:i])
                           if prev['type'] != 'place' or prev.get('target') == sub['target']]
            else:
                sub['check_obj']
                default = list(range(i))
            deps = sub.get('depends_on', default)
            if not isinstance(deps, list) or any(not isinstance(j, int) or not 0 <= j < i for j in deps):
                raise ValueError('Dependencies must refer to earlier subtasks')
            self.dependencies.append(tuple(deps))
            if sub['type'] == 'drawer':
                direction = np.asarray(sub.get('direction_m'), dtype=float)
                if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
                    raise ValueError('Drawer requires a nonzero direction_m')
                if sub.get('operation', 'open') not in ('open', 'close'):
                    raise ValueError('Drawer operation must be open or close')
                if sub.get('operation') == 'close' and not any(
                        s['type'] == 'drawer' and s['check_obj'] == sub['check_obj']
                        and s.get('operation', 'open') == 'open' for s in self.subtasks[:i]
                        ) and 'closed_position_m' not in sub:
                    raise ValueError('Standalone close requires closed_position_m')
        self.history = deque()
        self.previous_time = None
        self.poses = self.initial
        self.tool = None
        self.jaw = None
        self.evidence = [None for _ in self.subtasks]
        self.records = [None for _ in self.subtasks]
        self.subtasks_done = [False for _ in self.subtasks]

    def _poses(self, poses):
        output = {}
        for path in self.paths:
            p, q = poses[path]
            p = np.array(p, dtype=float, copy=True)
            q = np.array(q, dtype=float, copy=True)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
                raise ValueError('Invalid measured pose: ' + path)
            output[path] = (p, q / np.linalg.norm(q))
        return output

    def _quiet(self, path, start, position_limit, rotation=False):
        rows = [(t, poses[path]) for t, poses in self.history if t >= start - 1e-9]
        if not rows:
            return False, 0., 0., 0.
        span = rows[-1][0] - rows[0][0]
        p, q = self.poses[path]
        drift = max(float(np.linalg.norm(v[0] - p)) for _, v in rows)
        angle = max(float(np.rad2deg(2 * np.arccos(np.clip(abs(np.dot(v[1], q)), 0, 1)))) for _, v in rows)
        return span > .9 and drift < position_limit and (not rotation or angle < .5), span, drift, angle

    def _placement_goal(self, sub, start):
        p, q = self.poses[sub['target']]
        c, cq = self.poses[sub['container']]
        delta = p - c
        center = np.asarray(sub.get('verification_center_offset_m', [0, 0, 0]))
        horizontal = float(np.linalg.norm(delta[:2] - center[:2]))
        low, high = sub.get('verification_vertical_range_m', [.025, .095])
        inside = True
        half = sub.get('container_inner_half_extents_xy_m')
        if half is not None:
            local = _rotation(cq).inv().apply(delta - center)
            inside = bool(np.all(np.abs(local[:2]) < np.asarray(half)))
        original = self.initial[sub['target']][1]
        relative = _rotation(q) * _rotation(original).inv()
        tilt = float(np.rad2deg(np.arccos(np.clip(relative.apply([0, 0, 1])[2], -1., 1.))))
        quiet, span, drift, _ = self._quiet(sub['target'], start, .005)
        valid = horizontal < .06 and low < delta[2] < high and inside and quiet and tilt < sub.get('verification_max_tilt_deg', float('inf'))
        return bool(valid), dict(horizontal_error_m=horizontal, vertical_offset_m=float(delta[2]),
            vertical_range_m=[low, high], inside_container_region=inside,
            upright_tilt_deg=tilt, stable_seconds=span, final_drift_m=drift)

    def _contact_goal(self, sub, start):
        path = sub['check_obj']
        p, q = self.poses[path]
        quiet, span, drift, angle = self._quiet(path, start, .003, rotation=True)
        if sub['type'] == 'drawer':
            origin = np.asarray(sub.get('closed_position_m', self.initial[path][0]))
            direction = np.asarray(sub['direction_m'], dtype=float)
            direction /= np.linalg.norm(direction)
            travel = float(np.dot(p - origin, direction))
            error = float(np.linalg.norm(p - origin))
            reached = error < .025 if sub.get('operation') == 'close' else travel > sub.get('minimum_travel_m', .30)
            details = dict(open_travel_m=travel, closed_error_m=error)
        else:
            degrees = float(np.rad2deg((_rotation(q) * _rotation(self.initial[path][1]).inv()).magnitude()))
            reached = degrees >= sub.get('angle', 75.)
            details = dict(rotation_deg=degrees, required_deg=sub.get('angle', 75.))
        return bool(reached and quiet), dict(details, stable_seconds=span,
            final_drift_m=drift, rotation_range_deg=angle)

    def update(self, time_s, poses, tool_position, gripper_finger_m):
        t = float(time_s)
        if not np.isfinite(t) or (self.previous_time is not None and t <= self.previous_time):
            raise ValueError('Judge requires increasing finite timestamps')
        dt = 0. if self.previous_time is None else t - self.previous_time
        self.previous_time = t
        self.poses = self._poses(poses)
        self.tool = np.array(tool_position, dtype=float, copy=True)
        self.jaw = float(gripper_finger_m)
        if self.tool.shape != (3,) or not np.isfinite(self.tool).all() or not np.isfinite(self.jaw):
            raise ValueError('Invalid measured robot state')
        self.history.append((t, self.poses))
        while self.history and self.history[0][0] < t - 1. - 1e-9:
            self.history.popleft()
        for i, sub in enumerate(self.subtasks):
            if self.records[i] is not None or not all(self.records[j] is not None for j in self.dependencies[i]):
                continue
            ev = self.evidence[i]
            if ev is None:
                ev = dict(start=t, max_lift_m=0., held_seconds=0., carried_xy_m=0., first_held=None,
                          origin=self.poses[sub['target']][0].copy() if sub['type'] == 'place' else None,
                          max_open_travel_m=0.)
                self.evidence[i] = ev
                sample_dt = 0.
            else:
                sample_dt = dt
            if sub['type'] == 'place':
                target = self.poses[sub['target']][0]
                lift = float(target[2] - ev['origin'][2])
                ev['max_lift_m'] = max(ev['max_lift_m'], lift)
                held = (lift > .08 and np.linalg.norm(target-self.tool) < .12 and
                        sub.get('min_loaded_finger_m', .004) < self.jaw < sub.get('max_loaded_finger_m', .055))
                if held:
                    ev['held_seconds'] += sample_dt
                    if ev['first_held'] is None:ev['first_held'] = target.copy()
                    ev['carried_xy_m'] = max(ev['carried_xy_m'], float(np.linalg.norm(target[:2]-ev['first_held'][:2])))
                goal, details = self._placement_goal(sub, ev['start'])
                retreat = float(np.linalg.norm(self.tool-target))
                passed = (goal and ev['max_lift_m'] > .10 and ev['held_seconds'] > .5
                          and ev['carried_xy_m'] > .10 and self.jaw > sub.get('release_finger_m', .045) and retreat > .15)
                details.update(max_lift_m=ev['max_lift_m'], held_seconds=ev['held_seconds'],
                    carried_xy_m=ev['carried_xy_m'], released=self.jaw > sub.get('release_finger_m', .045), tool_retreat_m=retreat)
            else:
                goal, details = self._contact_goal(sub, ev['start'])
                if sub['type'] == 'drawer':
                    ev['max_open_travel_m'] = max(ev['max_open_travel_m'], details['open_travel_m'])
                closed_after_open = (sub.get('operation') != 'close' or
                    ev['max_open_travel_m'] > sub.get('minimum_travel_m', .30))
                passed = goal and closed_after_open and self.jaw > sub.get('release_finger_m', .045)
                details.update(released=self.jaw > sub.get('release_finger_m', .045), observed_open_before_close=bool(closed_after_open))
            if passed:
                self.records[i] = dict(subtask_index=i, type=sub['type'], completed_time_s=t, success=True, **details)
        return self.report()

    def report(self):
        audits = []
        for i, sub in enumerate(self.subtasks):
            record = self.records[i]
            valid = False
            details = {}
            superseded = False
            if record is not None:
                if sub['type'] == 'place':
                    valid, details = self._placement_goal(sub, self.evidence[i]['start'])
                else:
                    superseded = any(s.get('check_obj') == sub['check_obj'] and self.records[j] is not None
                                     for j, s in enumerate(self.subtasks) if j > i)
                    if superseded:valid = True
                    else:valid, details = self._contact_goal(sub, self.evidence[i]['start'])
            self.subtasks_done[i] = bool(record is not None and valid)
            audits.append(dict(subtask_index=i, completed=record is not None,
                final_valid=bool(valid), superseded_by_later_contact=superseded,
                evidence=deepcopy(record), final_state=details))
        return dict(protocol=PROTOCOL, success=bool(all(self.subtasks_done)),
            completed_subtasks=sum(r is not None for r in self.records),
            required_subtasks=len(self.subtasks), subtasks_done=list(self.subtasks_done), subtasks=audits)
