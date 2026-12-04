"""Measured startup gates for dynamic props and the controlled robot."""
from collections import deque
import numpy as np


class SettlingGate:
    def __init__(self, window_seconds=1., minimum_seconds=1.5,
                 linear_limit=.005, angular_limit=.05,
                 position_limit=.001, rotation_limit=np.deg2rad(.5)):
        self.window_seconds=window_seconds
        self.minimum_seconds=minimum_seconds
        self.linear_limit=linear_limit
        self.angular_limit=angular_limit
        self.position_limit=position_limit
        self.rotation_limit=float(rotation_limit)
        self.history=deque()
        self.paths=None

    def update(self,time_s,states):
        paths=tuple(sorted(states))
        if not paths:
            raise ValueError('No dynamic scene bodies found; cannot verify startup stability')
        if self.paths is None:self.paths=paths
        if paths!=self.paths:raise ValueError('Dynamic body set changed during settling')
        clean={}
        for path,state in states.items():
            p=np.array(state['position'],dtype=float,copy=True)
            q=np.array(state['quaternion_wxyz'],dtype=float,copy=True)
            v=np.array(state['linear_velocity'],dtype=float,copy=True)
            w=np.array(state['angular_velocity'],dtype=float,copy=True)
            if p.shape!=(3,) or q.shape!=(4,) or v.shape!=(3,) or w.shape!=(3,):
                raise ValueError(f'Invalid state shape: {path}')
            if not all(np.isfinite(x).all() for x in (p,q,v,w)) or np.linalg.norm(q)<1e-8:
                raise ValueError(f'Invalid/non-finite state: {path}')
            limit=float(state.get('angular_limit_rad_s',self.angular_limit))
            if not np.isfinite(limit) or limit<=0:raise ValueError('Invalid angular velocity limit')
            clean[path]=(p,q/np.linalg.norm(q),float(np.linalg.norm(v)),float(np.linalg.norm(w)),limit)
        self.history.append((float(time_s),clean))
        while self.history and self.history[0][0]<time_s-self.window_seconds-1e-9:
            self.history.popleft()
        span=self.history[-1][0]-self.history[0][0]
        metrics={}
        for path in self.paths:
            samples=[row[path] for _,row in self.history]
            positions=np.array([x[0] for x in samples])
            quaternions=np.array([x[1] for x in samples])
            position_range=float(np.linalg.norm(np.ptp(positions,axis=0)))
            rotation_range=float(2*np.arccos(np.clip(np.abs(quaternions@quaternions.T).min(),0,1)))
            linear=max(x[2] for x in samples);angular=max(x[3] for x in samples)
            angular_limit=min(x[4] for x in samples)
            metrics[path]=dict(position_range_m=position_range,rotation_range_rad=rotation_range,
                               max_linear_speed_m_s=linear,max_angular_speed_rad_s=angular,angular_limit_rad_s=angular_limit,
                               sleeping=bool(states[path].get('sleeping',False)),
                               stable=position_range<=self.position_limit and rotation_range<=self.rotation_limit
                                      and linear<=self.linear_limit and angular<=angular_limit)
        ready=(time_s>=self.minimum_seconds and span>=self.window_seconds-1e-8
               and all(x['stable'] for x in metrics.values()))
        return dict(ready=bool(ready),elapsed_seconds=float(time_s),window_seconds=float(span),bodies=metrics)



class PoseMotionSampler:
    """Differentiate live transforms each physics step, retaining solver diagnostics.

    Solver velocity can include contact correction that never integrates into the
    body's pose. Check actual motion, including peaks between control ticks.
    """
    def __init__(self):
        self.previous = None
        self.previous_time = None

    def update(self, time_s, states):
        if self.previous is not None and set(states) != set(self.previous):
            raise ValueError('Dynamic body set changed during motion sampling')
        dt = None if self.previous_time is None else time_s-self.previous_time
        if dt is not None and dt <= 0:
            raise ValueError('Motion sampling requires increasing physics time')
        output = {}
        for path, state in states.items():
            p = np.asarray(state['position'],dtype=float)
            q = np.asarray(state['quaternion_wxyz'],dtype=float)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or np.linalg.norm(q)<1e-8:
                raise ValueError(f'Invalid motion pose: {path}')
            q = q/np.linalg.norm(q)
            v = w = np.zeros(3)
            if dt is not None:
                old = self.previous[path]
                v = (p-old['position'])/dt
                oldq = old['quaternion_wxyz']
                scalar = float(np.dot(q,oldq))
                vector = oldq[0]*q[1:]-q[0]*oldq[1:]+np.cross(oldq[1:],q[1:])
                if scalar < 0: vector = -vector
                length = np.linalg.norm(vector)
                if length > 1e-15:
                    w = vector/length*(2*np.arctan2(length,abs(scalar))/dt)
            output[path] = dict(state,position=p.copy(),quaternion_wxyz=q.copy(),
                solver_linear_velocity=np.array(state['linear_velocity'],copy=True),
                solver_angular_velocity=np.array(state['angular_velocity'],copy=True),
                linear_velocity=v.copy(),angular_velocity=w.copy())
        self.previous=output
        self.previous_time=float(time_s)
        return output


def dynamic_scene_views(stage,sim):
    from pxr import Usd,UsdPhysics
    from .scoring_io import PoseView
    views={}
    for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()):
        path=str(prim.GetPath())
        if path.startswith('/World/envs/') or not prim.IsActive():continue
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):continue
        body=UsdPhysics.RigidBodyAPI(prim)
        if body.GetRigidBodyEnabledAttr().Get() is False or body.GetKinematicEnabledAttr().Get():continue
        view=PoseView(stage,sim,path)
        if view.view is None:raise ValueError(f'No live physics body: {path}')
        if path.startswith('/World/bolt/'):
            # A ~35 mm part can have harmless angular jitter while its entire
            # surface moves below 2.5 mm/s. Keep the same pose-window limits.
            from pxr import UsdGeom
            bound=UsdGeom.BBoxCache(0,['default','proxy','render']).ComputeWorldBound(prim).ComputeAlignedBox()
            radius=max(float(np.linalg.norm(np.asarray(bound.GetSize())))/2.,.001)
            view.settling_angular_limit=max(.05,min(.15,.0025/radius))
        views[path]=view
    return views


def read_states(views):
    import omni.usd
    from omni.physx.bindings._physx import acquire_physx_simulation_interface
    from pxr.PhysicsSchemaTools import sdfPathToInt
    physics=acquire_physx_simulation_interface()
    stage_id=omni.usd.get_context().get_stage_id()
    states={}
    for path,view in views.items():
        pos,quat=view.get_world_poses()
        value=view.view.get_velocities()
        velocities=value.numpy()[0] if hasattr(value,'numpy') else np.asarray(value)[0]
        states[path]=dict(position=pos[0],quaternion_wxyz=quat[0],
                          linear_velocity=velocities[:3],angular_velocity=velocities[3:6],
                          sleeping=physics.is_sleeping(stage_id,sdfPathToInt(path)),
                          angular_limit_rad_s=getattr(view,'settling_angular_limit',.05))
    return states


class RobotSettlingGate:
    """Require a quiet base, actual arm and applied targets over the same window."""
    def __init__(self, window_seconds=1., minimum_seconds=3., num_joints=4):
        self.num_joints=num_joints
        self.base_gate = SettlingGate(window_seconds, minimum_seconds,
            linear_limit=.01, angular_limit=np.deg2rad(2.),
            position_limit=.003, rotation_limit=np.deg2rad(.5))
        self.history = deque()
        self.window_seconds = window_seconds
        self.previous_command = None
        self.previous_time = None

    def update(self, time_s, base_state, arm_velocity, arm_command, tool_error):
        velocity = np.asarray(arm_velocity, dtype=float)
        command = np.asarray(arm_command, dtype=float)
        if velocity.shape != (self.num_joints,) or command.shape != (self.num_joints,) or not np.isfinite(velocity).all() or not np.isfinite(command).all() or not np.isfinite(tool_error):
            raise ValueError('Invalid robot settling state')
        speed = float('inf')
        if self.previous_time is not None:
            dt = time_s - self.previous_time
            if dt <= 0:raise ValueError('Robot settling requires increasing time')
            speed = float(np.max(np.abs(command-self.previous_command))/dt)
        self.previous_time = time_s
        self.previous_command = command.copy()
        self.history.append((time_s, float(np.max(np.abs(velocity))), speed, float(tool_error)))
        while self.history and self.history[0][0] < time_s-self.window_seconds-1e-9:
            self.history.popleft()
        report = self.base_gate.update(time_s, {'base':base_state})
        report['max_arm_speed_rad_s'] = max(x[1] for x in self.history)
        report['max_arm_target_speed_rad_s'] = max(x[2] for x in self.history)
        report['max_tool_tracking_error_m'] = max(x[3] for x in self.history)
        report['tool_tracking_error_range_m'] = max(x[3] for x in self.history)-min(x[3] for x in self.history)
        report['ready'] = bool(report['ready'] and
            report['max_arm_speed_rad_s'] <= np.deg2rad(2.) and
            report['max_arm_target_speed_rad_s'] <= np.deg2rad(2.) and
            report['max_tool_tracking_error_m'] <= .12 and
            report['tool_tracking_error_range_m'] <= .002)
        return report


def wait_until_settled(stage,sim,scene,pipeline,io,physics_dt,control_dt,output,max_seconds=30.,gui=False):
    import json
    gate=SettlingGate()
    robot_gate=RobotSettlingGate(num_joints=len(io.armJointIndices))
    views=dynamic_scene_views(stage,sim)
    motion=PoseMotionSampler()
    peaks={}
    start,quat,_=io.getEEPose(toolOffset=io.kin.toolOffset)
    command=np.r_[start,quat,1.]
    decimation=max(1,round(control_dt/physics_dt))
    report={'ready':False,'elapsed_seconds':0.,'bodies':{}}
    with (output/'startup_trace.jsonl').open('w',buffering=1) as trace, (output/'startup_states.jsonl').open('w') as raw_trace:
        for step in range(round(max_seconds/physics_dt)+1):
            if sim.is_stopped():raise RuntimeError('Simulation stopped during startup settling')
            time_s=step*physics_dt
            states=motion.update(time_s,read_states(views))
            raw_trace.write(json.dumps(dict(time_s=time_s,bodies=states),default=lambda a:a.tolist())+'\n')
            for path,state in states.items():
                prior=peaks.get(path,state)
                peaks[path]=dict(state)
                for key in ('linear_velocity','angular_velocity'):
                    if np.linalg.norm(prior[key])>np.linalg.norm(state[key]):
                        peaks[path][key]=prior[key].copy()
            if step%decimation==0:
                report=gate.update(time_s,peaks)
                peaks={}
                base_pos,base_quat=io.getBasePose()
                linear,_,angular=io.getBaseVelocity()
                tool,_,_=io.getEEPose(toolOffset=io.kin.toolOffset)
                robot_report=robot_gate.update(time_s,
                    dict(position=base_pos,quaternion_wxyz=base_quat,
                         linear_velocity=linear,angular_velocity=angular),
                    io.getArmJointVelocities(),pipeline.controller.lastArmCmd,
                    np.linalg.norm(tool-command[:3]))
                report['scene_ready']=report['ready']
                report['robot']=robot_report
                report['ready']=bool(report['scene_ready'] and robot_report['ready'])
                trace.write(json.dumps(report)+'\n')
                if report['ready']:
                    break
                pipeline.step(command,time_s)
            if step==round(max_seconds/physics_dt):break
            pipeline.hold()
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(physics_dt)
            if gui and step%round(.05/physics_dt)==0:sim.render()
    report.update(dynamic_body_count=len(views),max_seconds=max_seconds,
                  limits=dict(linear_speed_m_s=gate.linear_limit,angular_speed_rad_s=gate.angular_limit,
                              position_range_m=gate.position_limit,rotation_range_rad=gate.rotation_limit),
                  stable_window_required_seconds=gate.window_seconds,
                  velocity_source='live_pose_difference_each_physics_step_peak_over_control_tick')
    (output/'startup_settling.json').write_text(json.dumps(report,indent=2))
    return report
