"""Physical grasp/pull/push/turn experts and mixed-task sequencing.

Only EE reference commands are emitted; scene bodies and their joints are never
written by these experts. Every articulated motion is checked on live body poses.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .contract import action8
from .policy import PlaceDiagnostic


def rot(q):return Rotation.from_quat(np.asarray(q)[[1,2,3,0]])
def quat(r):return r.as_quat()[[3,0,1,2]]
def blend(u):u=np.clip(u,0,1);return u*u*u*(10+u*(-15+6*u))
def interpolate(q0,q1,u):return quat(Slerp([0,1],Rotation.concatenate([rot(q0),rot(q1)]))(float(np.clip(u,0,1))))


class ContactExpert:
    def __init__(self,sub,pose,start,orientation,reference,episode_initial):
        self.sub=sub;self.pose_reader=pose;self.quat=np.array(orientation);self.completed=False;self.failure=None
        self.index=0;self.stage=0;self.started=0.;self.previous_time=0.;self.initial=episode_initial
        self.command=reference.copy();self.nominal=reference[:3].copy();self.bias=reference[:3]-start
        self.filters=np.tile(reference[:3],(3,1));self.samples=[];self.tool_samples=[];self.handle_tracking_delta=np.zeros(3)
        self.start_object=pose(sub['check_obj'])[0].copy();self.start_quat=pose(sub['check_obj'])[1].copy()
        if sub['type']=='drawer':
            self.handle=pose(sub['handle'])[0]+np.asarray(sub['handle_offset_m'])
            direction=np.asarray(sub['direction_m'])
            if sub.get('operation')=='close':
                delta=self.initial[sub['check_obj']][0]-self.start_object
            else:delta=direction*sub.get('travel_m',.36)
            approach=self.handle+[0,.16,0.]
            self.end=self.handle+delta;self.end_quat=self.quat.copy();duration=max(6.,1.875*np.linalg.norm(delta)/.04)
        else:
            self.handle=pose(sub['check_obj'])[0]+np.asarray(sub.get('grasp_offset_m',[0,0,.015]))
            approach=self.handle+[0,0,.25]
            self.pivot=pose(sub.get('pivot',sub['check_obj']))[0].copy()
            self.pivot[2]=self.handle[2]
            self.end=self.pivot+Rotation.from_euler('z',88,degrees=True).apply(self.handle-self.pivot);self.end_quat=quat(Rotation.from_rotvec(np.array(sub.get('axis',[0,0,1]))*np.deg2rad(88))*rot(self.quat));duration=7.
        pregrasp=sub.get('pregrasp_jaw',-.2 if sub['type']=='drawer' else 1.)
        release=sub.get('contact_release_jaw',-.2 if sub.get('operation')=='close' else 1.)
        retreat=self.end+([0,.15,.25] if sub['type']=='drawer' else [0,0,.25])
        self.goals=[('approach',approach,pregrasp,self.quat,3.),('grasp',self.handle,pregrasp,self.quat,3.),
            ('close',self.handle,-1.,self.quat,1.4),('actuate',self.end,-1.,self.end_quat,duration),
            ('release',self.end,release,self.end_quat,1.4),('retreat',retreat,1.,self.end_quat,3.),
            ('settle',retreat,1.,self.end_quat,1.2)]
        if sub.get('withdraw_after_release_m') is not None:
            displacement=np.asarray(sub['withdraw_after_release_m'],dtype=float)
            withdrawal=self.end+displacement
            withdrawal_seconds=max(2.,1.875*np.linalg.norm(displacement)/sub.get('withdraw_speed_m_s',.06))
            self.goals.insert(5,('withdraw',withdrawal,1.,self.end_quat,withdrawal_seconds))
        self._begin(0.)

    @property
    def phase(self):return self.goals[self.stage][0]
    def _begin(self,t):
        self.started=t;self.start=self.nominal-self.bias;self.start_quat=self.command[3:7].copy();self.start_jaw=self.command[7]
        self.duration=max(self.goals[self.stage][4],1.875*np.linalg.norm(self.goals[self.stage][1]-self.start)/.20)

    def motion(self):
        p,q=self.pose_reader(self.sub['check_obj']);origin=self.initial[self.sub['check_obj']][0]
        if self.sub['type']=='rotate':
            angle=float(np.rad2deg((rot(q)*rot(self.initial[self.sub['check_obj']][1]).inv()).magnitude()))
            return angle>=self.sub.get('angle',75),dict(rotation_deg=angle,required_deg=self.sub.get('angle',75))
        if self.sub.get('operation')=='close':
            distance=float(np.linalg.norm(p-origin));return distance<.025,dict(closed_error_m=distance)
        travel=float(np.dot(p-origin,np.asarray(self.sub['direction_m'])))
        return travel>self.sub.get('minimum_travel_m',.30),dict(open_travel_m=travel,required_m=self.sub.get('minimum_travel_m',.30))

    def task_verification(self):
        ok,metric=self.motion()
        if not self.samples:return dict(success=False,**metric)
        last=self.samples[-1];recent=[x for x in self.samples if x['t']>=last['t']-1.]
        drift=max(np.linalg.norm(x['p']-last['p']) for x in recent)
        stable=last['t']-recent[0]['t']>.9 and drift<.003
        released=last['jaw'] is not None and last['jaw']>self.sub.get('release_finger_m',.045)
        return dict(success=bool(ok and stable and released and self.completed and self.failure is None),**metric,
            stable_seconds=float(last['t']-recent[0]['t']),final_drift_m=float(drift),released=bool(released),failure=self.failure)

    def advance(self,t,ee,jaw):
        if self.completed:return self.command.copy()
        dt=float(np.clip(t-self.previous_time,0,.1));self.previous_time=t
        p,_=self.pose_reader(self.sub['check_obj']);self.samples.append(dict(t=t,p=p.copy(),jaw=jaw))
        name,goal,grip,qgoal,_=self.goals[self.stage];elapsed=t-self.started
        stage_at_start=self.stage
        self.tool_samples.append((t,np.array(ee,copy=True)))
        self.tool_samples=[x for x in self.tool_samples if x[0]>=t-.3-1e-9]
        if self.sub['type']=='drawer' and self.stage<=2 and self.sub.get('track_handle_before_grasp',False):
            measured=self.pose_reader(self.sub['handle'])[0]+np.asarray(self.sub['handle_offset_m'])
            desired=measured-self.handle
            self.handle_tracking_delta+=np.clip(desired-self.handle_tracking_delta,-.04*dt,.04*dt)
            for i in range(3):
                label,_,grip,orientation,duration=self.goals[i]
                point=self.handle+self.handle_tracking_delta+(np.array([0.,.16,0.]) if i==0 else 0.)
                self.goals[i]=(label,point,grip,orientation,duration)
            goal=self.goals[self.stage][1]
        if elapsed>=self.duration and name not in ('close','release','settle'):
            gain,rate=(.2,.005) if name=='actuate' else (.8,.02)
            self.bias=np.clip(self.bias+np.clip(gain*(goal-ee)*dt,-rate*dt,rate*dt),-.12,.12)
        arrived=np.linalg.norm(ee-goal)<(.015 if name in ('grasp','close') else .025)
        if name=='grasp' and self.sub.get('precise_grasp',False):
            quiet=len(self.tool_samples)>1 and t-self.tool_samples[0][0]>=.25 and max(np.linalg.norm(point-ee) for _,point in self.tool_samples)<.004
            arrived=np.linalg.norm(ee-goal)<self.sub.get('contact_arrival_tolerance_m',.005) and quiet
        if name=='close':arrived=jaw is not None and self.sub.get('min_loaded_finger_m',.002)<jaw<self.sub.get('max_loaded_finger_m',.056)
        if name=='actuate':
            recent=[x for x in self.samples if x['t']>=t-.6]
            quiet=len(recent)>1 and t-recent[0]['t']>.5 and max(np.linalg.norm(x['p']-p) for x in recent)<.002
            arrived=self.motion()[0] and quiet and np.linalg.norm(ee-goal)<.015
        if name=='settle' and elapsed>=1.2:
            self.completed=True
            if not self.task_verification()['success']:self.completed=False
        elif elapsed>=self.duration and arrived:
            self.stage+=1;self._begin(t)
        if self.stage==stage_at_start and not self.completed and elapsed>max(18.,self.duration+12.):
            self.failure='contact_timeout_'+name;self.completed=True
        name,goal,grip,qgoal,_=self.goals[self.stage]
        u=blend((t-self.started)/self.duration);self.nominal=self.start+(goal-self.start)*u+self.bias
        if name=='actuate' and self.sub['type']=='rotate':
            self.nominal=self.pivot+Rotation.from_euler('z',88*u,degrees=True).apply(self.handle-self.pivot)+self.bias
        remaining=dt
        while remaining>1e-10:
            h=min(.005,remaining);a=-np.expm1(-h/.05);old=self.filters.copy()
            self.filters[0]+=a*(self.nominal-old[0]);self.filters[1]+=a*(old[0]-old[1]);self.filters[2]+=a*(old[1]-old[2]);remaining-=h
        self.command=action8(np.r_[self.filters[2],interpolate(self.start_quat,qgoal,u),self.start_jaw+(grip-self.start_jaw)*blend((t-self.started)/1.2)])
        return self.command.copy()


class SafeTransit:
    """Raise and translate with a fixed arm posture before changing orientation."""
    def __init__(self,start,orientation,staging):
        self.command=action8(np.r_[start,orientation,1.]);self.nominal=np.array(start,copy=True)
        self.bias=np.zeros(3);self.filters=np.tile(start,(3,1));self.quat=np.array(orientation,copy=True)
        high=max(float(start[2]),float(staging[2]))
        self.goals=[('prepare_raise',np.r_[start[:2],high]),('prepare_translate',np.array(staging))]
        self.stage=0;self.started=self.previous_time=0.;self.completed=False;self.failure=None;self.samples=[]
        self._begin(0.)

    @property
    def phase(self):return self.goals[self.stage][0]

    def _begin(self,t):
        self.started=t;self.start=self.nominal-self.bias
        self.duration=max(3.,1.875*np.linalg.norm(self.goals[self.stage][1]-self.start)/.20)
        self.samples=[]

    def advance(self,t,ee,jaw):
        if self.completed:return self.command.copy()
        dt=float(np.clip(t-self.previous_time,0,.1));self.previous_time=t
        self.samples.append((t,np.array(ee,copy=True)))
        while self.samples and self.samples[0][0]<t-.3-1e-9:self.samples.pop(0)
        elapsed=t-self.started;goal=self.goals[self.stage][1]
        if elapsed>=self.duration:
            self.bias=np.clip(self.bias+np.clip(.8*(goal-ee)*dt,-.02*dt,.02*dt),-.12,.12)
        quiet=len(self.samples)>1 and t-self.samples[0][0]>=.25 and max(np.linalg.norm(p-ee) for _,p in self.samples)<.004
        if elapsed>=self.duration+.4 and np.linalg.norm(ee-goal)<.015 and quiet:
            if self.stage+1==len(self.goals):self.completed=True
            else:self.stage+=1;self._begin(t)
        elif elapsed>self.duration+18.:
            self.completed=True;self.failure='preparation_timeout_'+self.phase
        goal=self.goals[self.stage][1]
        self.nominal=self.start+(goal-self.start)*blend((t-self.started)/self.duration)+self.bias
        remaining=dt
        while remaining>1e-10:
            h=min(.005,remaining);a=-np.expm1(-h/.05);old=self.filters.copy()
            self.filters[0]+=a*(self.nominal-old[0]);self.filters[1]+=a*(old[0]-old[1]);self.filters[2]+=a*(old[1]-old[2]);remaining-=h
        self.command=action8(np.r_[self.filters[2],self.quat,1.])
        return self.command.copy()


class TaskExpert:
    """Sequence true contact skills and placements with a final scene audit."""
    def __init__(self,task,pose,start,orientation):
        self.task=task;self.subtasks=task.get('subtasks',[task]);self.pose_reader=pose;self.index=0
        paths={s[k] for s in self.subtasks for k in ('target','container','check_obj','handle','pivot') if k in s}
        self.initial={p:pose(p) for p in paths};self.records=[];self.scene_samples=[]
        self.completed=False;self.failure=None;self.bias=np.zeros(3);self.reference=action8(np.r_[start,orientation,1.])
        from .mount import MountedKinematics
        self.place_quat=(np.asarray(task['place_tool_quaternion_wxyz']) if 'place_tool_quaternion_wxyz' in task else MountedKinematics(task.get('arm_mount','below')).forwardKinematics([0,0,0],[1,0,0,0],np.deg2rad([30,90,0,0]))[1])
        self.current_arm_preference=np.array(task.get('arm_init_deg',[30.,90.,0.,0.]),dtype=float)
        self.orient_arm_start=self.current_arm_preference.copy()
        self.active=None;self.orient_started=0.;self.skill_started=0.;self.orient_start=self.reference[3:7].copy();self._goal_quat()
        self.preparation=(SafeTransit(start,orientation,np.asarray(task.get('drawer_staging_tool_position_m',[0.,.2,.8])))
                          if self.subtasks[0]['type']=='drawer' else None)

    def _goal_quat(self):
        from .mount import MountedKinematics
        sub=self.subtasks[self.index]
        if 'drawer_tool_quaternion_wxyz' in self.task:
            self.goal_quat=np.asarray(self.task['drawer_tool_quaternion_wxyz']) if sub['type']=='drawer' else quat(rot(self.place_quat)*Rotation.from_euler('x',-sub.get('grasp_roll_deg',0.),degrees=True))
            return
        self.goal_quat=(quat(Rotation.from_euler('z',-90,degrees=True)*rot(MountedKinematics(self.task.get('arm_mount','below')).forwardKinematics([0,0,0],[1,0,0,0],np.deg2rad([45,45,0,-90]))[1])) if sub['type']=='drawer' else self.place_quat.copy() if sub['type']=='rotate' else quat(rot(self.place_quat)*Rotation.from_euler('x',-sub.get('grasp_roll_deg',0.),degrees=True)))

    def _target_arm_preference(self):
        sub=self.subtasks[self.index]
        if 'place_arm_preference_deg' in self.task:return np.array(self.task['drawer_arm_preference_deg'] if sub['type']=='drawer' else self.task['place_arm_preference_deg'])
        if sub['type']=='drawer':return np.array([45.,45.,0.,-90.])
        return np.array([30.,90.,0.,sub.get('grasp_roll_deg',0.)])

    @property
    def arm_preference(self):return self.current_arm_preference.tolist()

    @property
    def stage(self):return self.active.stage if self.active is not None else -1
    @property
    def phase(self):return self.preparation.phase if self.preparation is not None else self.active.phase if self.active is not None else 'orient_for_'+self.subtasks[self.index]['type']

    def _start(self,t,ee):
        sub=self.subtasks[self.index]
        if sub['type']=='place':
            self.active=PlaceDiagnostic(sub,self.pose_reader,ee,self.goal_quat)
            self.active.bias=self.reference[:3]-ee
            self.active.start=ee.copy();self.active.nominal=self.reference[:3].copy();self.active.command=self.reference.copy();self.active.filters=np.tile(self.reference[:3],(3,1));self.active._segment_duration()
        else:self.active=ContactExpert(sub,self.pose_reader,ee,self.goal_quat,self.reference,self.initial)
        self.skill_started=t

    def advance(self,t,ee,jaw,tool_quaternion=None):
        if self.completed:return self.reference.copy()
        self.scene_samples.append(dict(t=t,poses={p:self.pose_reader(p) for p in self.initial}))
        while self.scene_samples and self.scene_samples[0]['t']<t-1.1:self.scene_samples.pop(0)
        if self.preparation is not None:
            self.reference=self.preparation.advance(t,ee,jaw);self.bias=self.preparation.bias.copy()
            if not self.preparation.completed:return self.reference.copy()
            if self.preparation.failure:
                self.failure=self.preparation.failure;self.completed=True;return self.reference.copy()
            self.preparation=None;self.orient_started=t;self.orient_start=self.reference[3:7].copy()
            self.orient_arm_start=self.current_arm_preference.copy()
        if self.active is None:
            angle=np.rad2deg((rot(self.goal_quat)*rot(self.orient_start).inv()).magnitude())
            arm_goal=self._target_arm_preference()
            duration=max(3.,angle/8.,1.875*np.max(np.abs(arm_goal-self.orient_arm_start))/12.)
            u=blend((t-self.orient_started)/duration)
            self.reference[3:7]=interpolate(self.orient_start,self.goal_quat,u)
            self.current_arm_preference=self.orient_arm_start+(arm_goal-self.orient_arm_start)*u
            if t-self.orient_started<duration:return self.reference.copy()
            tolerance=self.task.get('orientation_tracking_tolerance_deg')
            if tolerance is not None and tool_quaternion is not None:
                angle_error=np.rad2deg((rot(self.goal_quat)*rot(tool_quaternion).inv()).magnitude())
                position_error=np.linalg.norm(ee-self.reference[:3])
                if angle_error>tolerance or position_error>self.task.get('orientation_position_tolerance_m',.03):
                    if t-self.orient_started>duration+25.:
                        self.failure='orientation_tracking_timeout';self.completed=True
                    return self.reference.copy()
            self._start(t,ee)
        self.reference=self.active.advance(t-self.skill_started,ee,jaw);self.bias=self.active.bias.copy()
        if self.active.completed:
            proof=self.active.task_verification()
            if self.active.failure or not proof['success']:
                self.failure=self.active.failure or 'subtask_physical_verification_failed';self.completed=True
            else:
                self.records.append(dict(subtask_index=self.index,task=self.subtasks[self.index],verification=proof))
                if self.index+1==len(self.subtasks):
                    self.completed=True
                    if not self.task_verification()['success']:self.failure='final_scene_verification_failed'
                else:
                    self.index+=1;self.active=None;self.orient_started=t;self.orient_start=self.reference[3:7].copy();self.orient_arm_start=self.current_arm_preference.copy();self._goal_quat()
        return self.reference.copy()

    def task_verification(self):
        audits=[]
        if self.scene_samples:
            last=self.scene_samples[-1];recent=[r for r in self.scene_samples if r['t']>=last['t']-1.]
            for rec in self.records:
                sub=rec['task'];idx=rec['subtask_index'];ok=False;details={}
                if sub['type']=='place':
                    target=last['poses'][sub['target']][0];container=last['poses'][sub['container']][0]
                    delta=target-container;delta[:2]-=np.asarray(sub.get('verification_center_offset_m',[0,0,0]))[:2]
                    lo,hi=sub.get('verification_vertical_range_m',[.025,.095]);drift=max(np.linalg.norm(r['poses'][sub['target']][0]-target) for r in recent)
                    ok=np.linalg.norm(delta[:2])<.06 and lo<delta[2]<hi and drift<.005 and last['t']-recent[0]['t']>.9
                    details=dict(final_horizontal_error_m=float(np.linalg.norm(delta[:2])),final_vertical_offset_m=float(delta[2]),final_drift_m=float(drift))
                else:
                    superseded=any(s.get('check_obj')==sub['check_obj'] for s in self.subtasks[idx+1:])
                    if superseded:ok=True;details['superseded_by_later_contact_skill']=True
                    elif sub['type']=='rotate':
                        q=last['poses'][sub['check_obj']][1];angle=np.rad2deg((rot(q)*rot(self.initial[sub['check_obj']][1]).inv()).magnitude());ok=angle>=sub.get('angle',75);details['final_rotation_deg']=float(angle)
                    else:
                        p=last['poses'][sub['check_obj']][0];origin=self.initial[sub['check_obj']][0]
                        dist=np.linalg.norm(p-origin) if sub.get('operation')=='close' else np.dot(p-origin,sub['direction_m']);ok=dist<.025 if sub.get('operation')=='close' else dist>.30;details['final_drawer_measure_m']=float(dist)
                audits.append(dict(rec,final_still_placed=bool(ok),**details))
        success=self.completed and not self.failure and len(audits)==len(self.subtasks) and all(a['verification']['success'] and a['final_still_placed'] for a in audits)
        return dict(success=bool(success),completed_subtasks=len(self.records),required_subtasks=len(self.subtasks),subtasks=audits,failure=self.failure)


def make_expert(task,pose,start,orientation):
    if all(s['type']=='place' and not s.get('grasp_roll_deg') for s in task.get('subtasks',[task])):
        return PlaceDiagnostic(task,pose,start,orientation)
    return TaskExpert(task,pose,start,orientation)
