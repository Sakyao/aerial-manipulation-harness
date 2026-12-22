"""Sensor-only policy interface and a privileged, newly authored place diagnostic."""
import numpy as np
from .contract import action8


def sensor_observation(io, cameras, instruction, time_s, *, robot=None):
    from .robot_io import array
    output = {}
    for name, camera in cameras.items():
        data = camera.data
        q = array(data.quat_w_ros)[0]
        output[name] = dict(rgb=array(data.output['rgb'])[0, ..., :3],
                            intrinsics=array(data.intrinsic_matrices)[0],
                            position_m=array(data.pos_w)[0], optical_quat_wxyz=q[[3,0,1,2]])
        if 'distance_to_image_plane' in data.output:
            output[name]['depth_m'] = array(data.output['distance_to_image_plane'])[0].squeeze(-1)
    return dict(instruction=instruction, time_s=float(time_s),
                robot=io.observation() if robot is None else robot, cameras=output)


class PlaceDiagnostic:
    """Measured-arrival task expert, with real carry/release verification.

    Scene truth is used to plan and score. This class never writes object poses,
    creates grasp joints, or changes the simulator state.
    """
    def __init__(self, task, pose_reader, start, quat):
        self.subtasks = task.get('subtasks', [task])
        if any(s['type'] != 'place' for s in self.subtasks):
            raise ValueError('--scripted supports place subtasks only')
        self.pose_reader = pose_reader
        self.quat = np.array(quat)
        self.index = self.stage = 0
        self.completed = False
        self.failure = None
        self.start = np.array(start, dtype=float)
        self.initial_tool = np.array(start)
        self.started = self.previous_time = 0.
        self.bias = np.zeros(3)
        self.settle_seconds = float(task.get('settle_seconds',0.))
        self.ready = self.settle_seconds == 0
        self.samples = []
        self.completed_placements = []
        self.scene_samples = []
        self.max_lift = 0.
        self.held_seconds = 0.
        self.held_positions = []
        self.last_gripper = None
        self.nominal = self.start.copy()
        self.command = np.r_[self.start, self.quat, 1.]
        self.segment_jaw = 1.
        self.filters = np.tile(self.start, (3, 1))
        self._plan()
        self._segment_duration()

    def _segment_duration(self):
        # Quintic peak speed is 1.875 * distance / duration.
        distance = np.linalg.norm(self.goals[self.stage][1] - self.start)
        sub = self.subtasks[self.index]
        contact = self.goals[self.stage][0] in ('descend','lower')
        speed = sub.get('contact_speed_m_s' if contact else 'motion_speed_m_s', .25)
        self.duration = max(2., 1.875 * distance / speed)

    def _begin_segment(self, time_s):
        # Continue the planned command, never replace it with measured tracking error.
        self.start = self.nominal.copy() - self.bias
        self.segment_jaw = float(self.command[7])
        self.started = time_s
        self._segment_duration()

    @property
    def phase(self):
        return 'warmup' if not self.ready else self.goals[self.stage][0]

    def _plan(self):
        sub = self.subtasks[self.index]
        target = self.pose_reader(sub['target'])[0]
        container = self.pose_reader(sub['container'])[0]
        self.initial_target = target.copy()
        self.initial_target_quat = np.array(self.pose_reader(sub['target'])[1],copy=True)
        grasp = target + np.asarray(sub.get('grasp_offset_m', [0,0,.02]))
        place = container + np.asarray(sub.get('place_offset_m', [0,0,.07]))
        high = max(max(grasp[2],place[2]) + .25,sub.get("safe_height_m",-float("inf")))
        closed_jaw=sub.get('closed_jaw',-1.)
        release_jaw=sub.get('release_jaw',.33 if 'bowl' in sub['container'] else 1.)
        self.goals = [('approach',np.r_[grasp[:2],high],1.),('descend',grasp,1.),
                      ('close',grasp,closed_jaw),('lift',np.r_[grasp[:2],high],closed_jaw),
                      ('transfer',np.r_[place[:2],high],closed_jaw),('lower',place,closed_jaw),
                      ('release',place,release_jaw),('retreat',place+[0,0,.25],release_jaw),
                      ('settle',place+[0,0,.25],1.)]

    def verification(self):
        if not self.samples:
            return {'success':False,'reason':'no_samples'}
        last=self.samples[-1]
        recent=[r for r in self.samples if r['t'] >= last['t']-1.]
        stable_time=last['t']-recent[0]['t']
        drift=max(np.linalg.norm(r['target']-last['target']) for r in recent)
        horizontal=float(np.linalg.norm((last['target']-last['container']-np.asarray(self.subtasks[self.index].get('verification_center_offset_m',[0,0,0])))[:2]))
        vertical=float(last['target'][2]-last['container'][2])
        carried=max((np.linalg.norm(p[:2]-self.held_positions[0][:2]) for p in self.held_positions),default=0.)
        sub=self.subtasks[self.index]
        lower,upper=sub.get('verification_vertical_range_m',[.025,.095])
        region_ok=self._inside_region(sub,last['target'],last['container'])
        tilt=self._target_tilt(sub,self.initial_target_quat)
        upright_ok=tilt<sub.get('verification_max_tilt_deg',float('inf'))
        success=(self.max_lift>.10 and self.held_seconds>.5 and carried>.10 and horizontal<.06
                 and lower<vertical<upper and region_ok and upright_ok and stable_time>.9 and drift<.005
                 and last['gripper'] is not None and last['gripper']>sub.get('release_finger_m',.045)
                 and np.linalg.norm(last['tool']-last['target'])>.15)
        return dict(success=bool(success),max_lift_m=float(self.max_lift),held_seconds=float(self.held_seconds),
                    carried_xy_m=float(carried),horizontal_error_m=horizontal,vertical_offset_m=vertical,
                    stable_seconds=float(stable_time),final_drift_m=float(drift),
                    inside_container_region=bool(region_ok),vertical_range_m=[lower,upper],
                    upright_tilt_deg=float(tilt),upright_ok=bool(upright_ok),
                    released=last['gripper'] is not None and last['gripper']>sub.get('release_finger_m',.045),
                    tool_retreat_m=float(np.linalg.norm(last['tool']-last['target'])),failure=self.failure)

    def _target_tilt(self,sub,initial_quat):
        from scipy.spatial.transform import Rotation
        current=np.asarray(self.pose_reader(sub['target'])[1])
        initial=np.asarray(initial_quat)
        relative=Rotation.from_quat(current[[1,2,3,0]])*Rotation.from_quat(initial[[1,2,3,0]]).inv()
        return float(np.rad2deg(np.arccos(np.clip(relative.apply([0,0,1])[2],-1.,1.))))

    def _inside_region(self,sub,target,container):
        half=sub.get('container_inner_half_extents_xy_m')
        if half is None:return True
        from scipy.spatial.transform import Rotation
        q=self.pose_reader(sub['container'])[1]
        local=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).inv().apply(target-container-np.asarray(sub.get('verification_center_offset_m',[0,0,0])))
        return bool(np.all(np.abs(local[:2])<np.asarray(half)))

    def task_verification(self):
        """Retain carry evidence and recheck prior placements at the final scene state."""
        current=self.verification()
        audits=[]
        if self.scene_samples:
            last=self.scene_samples[-1]
            recent=[r for r in self.scene_samples if r['t']>=last['t']-1.]
            for record in self.completed_placements:
                idx=record['subtask_index'];sub=self.subtasks[idx]
                target,container=last['poses'][sub['target']],last['poses'][sub['container']]
                delta=target-container
                delta[:2]-=np.asarray(sub.get("verification_center_offset_m",[0,0,0]))[:2]
                drift=max(np.linalg.norm(r['poses'][sub['target']]-target) for r in recent)
                lower,upper=sub.get('verification_vertical_range_m',[.025,.095])
                final_tilt=(self._target_tilt(sub,record['initial_target_quat'])
                    if 'initial_target_quat' in record else 0.)
                still_placed=(np.linalg.norm(delta[:2])<.06 and lower<delta[2]<upper
                    and self._inside_region(sub,target,container)
                    and final_tilt<sub.get('verification_max_tilt_deg',float('inf'))
                    and last['t']-recent[0]['t']>.9 and drift<.005)
                audits.append(dict(record,final_still_placed=bool(still_placed),
                    final_horizontal_error_m=float(np.linalg.norm(delta[:2])),
                    final_vertical_offset_m=float(delta[2]),final_scene_drift_m=float(drift),
                    final_upright_tilt_deg=float(final_tilt)))
        success=(self.completed and self.failure is None and len(audits)==len(self.subtasks)
                 and all(a['success'] and a['final_still_placed'] for a in audits))
        return dict(current,success=bool(success),required_subtasks=len(self.subtasks),
                    completed_subtasks=len(self.completed_placements),subtasks=audits)

    def advance(self,time_s,ee,gripper=None):
        ee=np.asarray(ee)
        dt=np.clip(time_s-self.previous_time,0.,.1)
        self.previous_time=time_s
        self.last_gripper=gripper
        if self.completed:
            return self.command.copy()
        if not self.ready:
            if time_s < self.settle_seconds:
                return action8(np.r_[self.initial_tool,self.quat,1.])
            self._plan()
            self.ready=True
            self.started=time_s
            self._begin_segment(time_s)
        paths={s[k] for s in self.subtasks for k in ('target','container')}
        self.scene_samples.append(dict(t=time_s,poses={p:self.pose_reader(p)[0].copy() for p in paths}))
        while self.scene_samples and self.scene_samples[0]['t']<time_s-1.1:
            self.scene_samples.pop(0)
        sub=self.subtasks[self.index]
        target=self.pose_reader(sub['target'])[0]
        container=self.pose_reader(sub['container'])[0]
        self.max_lift=max(self.max_lift,float(target[2]-self.initial_target[2]))
        grip_min=sub.get('min_loaded_finger_m',.008)
        grip_max=sub.get('max_loaded_finger_m',.055)
        if self.stage in (3,4,5) and target[2]>self.initial_target[2]+.08 and np.linalg.norm(target-ee)<.12 and gripper is not None and grip_min<gripper<grip_max:
            self.held_seconds+=dt
            self.held_positions.append(target.copy())
        self.samples.append(dict(t=time_s,target=target.copy(),container=container.copy(),tool=ee.copy(),gripper=gripper))
        name,goal,jaw=self.goals[self.stage]
        elapsed=time_s-self.started
        # Task-level reference correction, bounded to 12 cm and 2 cm/s per axis.
        # Keep the physical arrival goal unchanged; do not relax placement tolerances.
        if elapsed>=self.duration and name not in ('close','release','settle'):
            self.bias=np.clip(self.bias+np.clip(.8*(goal-ee)*dt,-.02*dt,.02*dt),-.12,.12)
        tolerance=.010 if name in ('descend','close','lower','release') else .020
        minimum=1. if name in ('close','release','settle') else max(2.5,self.duration+.4)
        if name == 'approach': tolerance = sub.get('approach_tolerance_m', tolerance)
        arrived=np.linalg.norm(ee-goal)<tolerance
        if name in ('descend','lower') or (name == 'approach' and sub.get('precise_approach',False)):
            recent_tool=[r for r in self.samples if r['t']>=time_s-.3]
            arrived=arrived and len(recent_tool)>1 and time_s-recent_tool[0]['t']>=.25 and max(np.linalg.norm(r['tool']-ee) for r in recent_tool)<.004
        if name=='release' and gripper is not None:
            arrived=gripper>sub.get('release_arrival_finger_m',.035 if 'bowl' in sub['container'] else .045)
        if name=='close' and gripper is not None:
            # Contact can shift the tool slightly; a loaded jaw and nearby payload
            # justify trying a lift. Lift/carry verification still decides success.
            arrived = grip_min < gripper < grip_max and np.linalg.norm(target-ee)<.12
        if name=='settle' and elapsed>=1.:
            if self.verification()['success']:
                self.completed_placements.append(dict(self.verification(),subtask_index=self.index,
                    target=sub['target'],container=sub['container'],
                    initial_target_quat=self.initial_target_quat.tolist()))
                if self.index+1==len(self.subtasks):
                    self.completed=True
                    if not self.task_verification()['success']:
                        self.failure='previous_placement_disturbed'
                else:
                    self.index+=1;self.stage=0
                    self.samples=[];self.max_lift=0.;self.held_seconds=0.;self.held_positions=[]
                    self._plan();self._begin_segment(time_s)
            elif elapsed>6.:
                self.failure='physical_placement_failed';self.completed=True
        elif name=='close' and elapsed>=max(minimum,sub.get('jaw_duration_s',1.)) and gripper is not None and gripper<grip_min:
            self.failure='empty_grasp';self.completed=True
        elif elapsed>=max(minimum,sub.get('jaw_duration_s',1.) if name=='close' else minimum) and arrived:
            if name=='close' and gripper is not None and gripper<grip_min:
                self.failure='empty_grasp';self.completed=True
            elif name=='lift' and self.max_lift<.08:
                self.failure='object_not_lifted';self.completed=True
            else:
                # Preserve the measured tool-to-payload offset for actual placement.
                if name=='close':
                    payload_offset=target-ee
                    place=container+np.asarray(sub.get('object_place_offset_m',[0,0,.05]))-payload_offset
                    place[2]+=sub.get('release_clearance_m',0.)
                    for idx in (5,6):self.goals[idx]=(self.goals[idx][0],place.copy(),self.goals[idx][2])
                    for idx in (7,8):self.goals[idx]=(self.goals[idx][0],place+[0,0,.25],self.goals[idx][2])
                if name=='approach':
                    # Objects have settled under gravity; re-ground the grasp height.
                    grasp=target+np.asarray(sub.get('grasp_offset_m',[0,0,.02]))
                    self.goals[1]=('descend',grasp.copy(),1.)
                    self.goals[2]=('close',grasp.copy(),sub.get('closed_jaw',-1.))
                self.stage+=1;self._begin_segment(time_s)
        elif elapsed>max(18.,self.duration+12.):
            self.failure='tracking_timeout_'+name;self.completed=True
        name,goal,jaw=self.goals[self.stage]
        u=np.clip((time_s-self.started)/self.duration,0,1)
        blend=u*u*u*(10.+u*(-15.+6.*u))
        self.nominal=self.start+(goal-self.start)*blend+self.bias
        # Three cascaded continuous low-pass states also smooth feedback bias.
        # Preserve these states across phases; time constant 50 ms per stage.
        # Substeps keep the filter stable even when callers skip control ticks.
        remaining=float(dt)
        while remaining>1e-10:
            h=min(.005,remaining)
            old=self.filters.copy()
            alpha=-np.expm1(-h/.05)
            self.filters[0]+=alpha*(self.nominal-old[0])
            self.filters[1]+=alpha*(old[0]-old[1])
            self.filters[2]+=alpha*(old[1]-old[2])
            remaining-=h
        j=np.clip((time_s-self.started)/sub.get('jaw_duration_s',1.),0,1)
        j=j*j*j*(10.+j*(-15.+6.*j))
        self.command=action8(np.r_[self.filters[2],self.quat,self.segment_jaw+(jaw-self.segment_jaw)*j])
        return self.command.copy()
