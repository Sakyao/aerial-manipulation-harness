#!/usr/bin/env python3
"""Run one or all published embodiment-specific experts; admit only physically verified trajectories."""
import argparse,json,os,subprocess,sys,time,shutil
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
from amg_airvla.task_judge import successful_result
CATALOG=ROOT/'scripts/amg_expert_tasks_30.json'

def export_trajectory(run):
    rows=[json.loads(line) for line in (run/'trace.jsonl').read_text().splitlines()]
    rows=[r for r in rows if 'action' in r]
    if not rows:raise ValueError('No control samples')
    paths=sorted(rows[0]['objects'])
    numeric=['allocation_torque_scale','action_position_error_m','action_rotation_error_rad','time_s','action','base','base_quat_wxyz','base_linear_velocity_world','base_angular_velocity_body','tool','tool_quat_wxyz','measured_tool','arm_joints','arm_joint_velocities','arm_targets','arm_mpc_targets','arm_target_velocity','arm_slew_limited','base_force','base_torque','motors','gripper_finger_m','mpc_status','solver_status','arm_joint_torques','motor_thrusts_n','mpc_predicted_state','mpc_disturbance','mpc_solve_time_s','mpc_cost','mpc_rti_passes','mpc_warm_start_recovery','expert_subtask','subtasks','legacy_subtasks']
    data={key:np.asarray([r[key] for r in rows]) for key in numeric if all(key in r for r in rows)}
    data['object_paths']=np.asarray(paths)
    data['object_positions']=np.asarray([[r['objects'][p] for p in paths] for r in rows])
    data['object_quaternions_wxyz']=np.asarray([[r['object_quaternions'][p] for p in paths] for r in rows])
    data['phase']=np.asarray([r.get('expert_phase','') for r in rows])
    np.savez_compressed(run/'trajectory.npz',**data)
    result=json.loads((run/'result.json').read_text())
    metadata=dict(control_revision=result.get('control_revision'),episode_budget_seconds=result.get('episode_budget_seconds'),robot=result.get('robot','amg'),arm_dof=len(rows[0]['arm_joints']),rotor_count=len(rows[0]['motors']),samples=len(rows),control_hz=50,physics_hz=250,action='absolute world tool XYZ, quaternion WXYZ, jaw [-1,1]',units='metres, seconds, radians; motor commands retain AMG native convention',fields={k:list(v.shape) for k,v in data.items()},actuation_mode=result.get('actuation_mode','joint_position'),scope='Privileged expert with common 8D tool actions; not the original AIR-VLA 12D action schema')
    if result.get('actuation_mode')=='rotor_thrust_and_joint_torque':
        metadata['whole_body_mpc_state']='world position XYZ, roll/pitch/yaw, arm q[7], body linear XYZ, body angular XYZ, arm qdot[7]'
        metadata['actuator_fields']={'motor_thrusts_n':'four independent forces in N','arm_joint_torques':'seven independent torques in Nm','motors':'normalized thrust; force=command*maximum_thrust_per_rotor_n'}
        metadata['arm_targets_semantics']='arm_targets and arm_mpc_targets are predicted next-step angles; they are not joint position commands'
    (run/'trajectory_metadata.json').write_text(json.dumps(metadata,indent=2))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',help='expert_id or full source_dataset_task')
    p.add_argument('--all',action='store_true')
    p.add_argument('--group',choices=['manipulation','object','long'])
    p.add_argument('--robot',choices=('amg','airvla'),default='amg')
    p.add_argument('--output',type=Path)
    p.add_argument('--video',action='store_true')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--mpc-config',type=Path)
    p.add_argument('--attempts',type=int,default=1)
    p.add_argument('--duration',type=float,help='Override episode seconds; default 200, or 300 for native three-subtask tasks')
    p.add_argument('--force',action='store_true')
    p.add_argument('--wall-timeout',type=float,help='Wall-clock timeout per attempt; simulation episode budget is separate')
    args=p.parse_args(argv)
    if args.duration is not None and args.duration<=0:p.error('--duration must be positive')
    if args.wall_timeout is not None and args.wall_timeout<=0:p.error('--wall-timeout must be positive')
    tasks=json.loads(CATALOG.read_text())
    chosen=[t for t in tasks if (not args.task or args.task in (t['expert_id'],t['source_dataset_task'])) and (not args.group or t['group']==args.group)]
    if not (args.task or args.all or args.group):p.error('Select --task, --group or --all')
    if not chosen:p.error('No matching task')
    if args.output is None:args.output=ROOT/('expert_videos_airvla_mpc_30' if args.robot=='airvla' else 'expert_videos_30')
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    manifest_path=root/'run_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(task_count=30,task_catalog='scripts/amg_expert_tasks_30.json',successful={},failed={},scope='Only fully physically verified task trajectories are admitted; partial/failed attempts remain separate.')
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1'
    for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]='1'
    acados=ROOT.parent/'wrj/acados'
    if 'ACADOS_SOURCE_DIR' not in env and (acados/'lib/libacados.so').exists():env['ACADOS_SOURCE_DIR']=str(acados)
    env['LD_LIBRARY_PATH']=env.get('ACADOS_SOURCE_DIR','')+'/lib:'+env.get('LD_LIBRARY_PATH','')
    env['MPLCONFIGDIR']='/tmp/airvla_amg_mpl'
    library=Path(sys.prefix)/'lib/libstdc++.so.6'
    if library.exists():env['LD_PRELOAD']=str(library)
    for task in chosen:
        tid=task['expert_id'];destination=root/'successful'/tid
        if destination.exists():
            previous=json.loads((destination/'result.json').read_text())
            if previous.get('robot','amg')!=args.robot:p.error('Output contains another robot; use a different --output')
            if args.robot=='airvla' and previous.get('control')!='quad_panda_whole_body_nmpc' and not args.force:
                p.error('Output contains historical geometric-controller data; use the new default directory or --force')
        if destination.exists() and not args.force and successful_result(previous) and (destination/'trajectory.npz').exists() and (not args.video or (destination/'perspective.mp4').exists()):
            # A collected dataset may have no runner manifest yet. Rebuild the
            # admitted entry rather than print a misleading zero success count.
            manifest['successful'][tid]=dict(source_dataset_task=task['source_dataset_task'],scene=Path(task['usd']).stem,
                reason=previous.get('execution_reason','task_success'),
                trajectory=str((destination/'trajectory.npz').relative_to(root)),
                result=str((destination/'result.json').relative_to(root)),
                physical_verification=previous['physical_verification'])
            manifest['failed'].pop(tid,None)
            manifest['successful_count']=len(manifest['successful']);manifest['failed_count']=len(manifest['failed'])
            manifest_path.write_text(json.dumps(manifest,indent=2))
            print('SKIP verified '+tid,flush=True);continue
        scene=Path(task['usd']).stem
        local=[t for t in tasks if t['usd']==task['usd']]
        index=next(i for i,t in enumerate(local) if t['expert_id']==tid)
        passed=False
        for number in range(args.attempts):
            attempt=root/'attempts'/tid/time.strftime('%Y%m%d_%H%M%S')
            attempt.mkdir(parents=True,exist_ok=False)
            episode_duration=args.duration if args.duration is not None else (300. if args.robot=='airvla' and len(task.get('subtasks',[task]))>2 else 200.)
            wall_timeout=args.wall_timeout or (max(1800. if args.video else 900.,15.*episode_duration+300.) if args.robot=='airvla' else (1800. if args.video else 900.))
            cmd=[sys.executable,str(ROOT/'scripts/run_amg.py'),'--robot',args.robot,'--scene',scene,'--tasks-json',str(CATALOG),'--task-index',str(index),'--scripted','--arm-mount','below','--duration',str(episode_duration),'--device',args.device,'--output',str(attempt)]
            if args.mpc_config:cmd+=['--mpc-config',str(args.mpc_config.resolve())]
            if args.video:cmd+=['--video','--video-camera','perspective']
            print('START '+tid+' -> '+str(attempt),flush=True)
            started=time.time()
            with (attempt/'console.log').open('w') as log:
                try:code=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=wall_timeout).returncode
                except subprocess.TimeoutExpired:code=124
            result=json.loads((attempt/'result.json').read_text()) if (attempt/'result.json').exists() else {}
            physical=result.get('physical_verification',{})
            passed=(code==0 and successful_result(result))
            record=dict(source_dataset_task=task['source_dataset_task'],scene=scene,attempt=str(attempt.relative_to(root)),exit_code=code,wall_timeout_seconds=wall_timeout,seconds=round(time.time()-started,2),reason=result.get('execution_reason','process_failed'),physical_verification=physical)
            (attempt/'admission.json').write_text(json.dumps(dict(record,admitted=bool(passed)),indent=2))
            if passed:
                export_trajectory(attempt)
                if destination.exists():
                    archive=root/'superseded'/(tid+'_'+time.strftime('%Y%m%d_%H%M%S'));archive.parent.mkdir(exist_ok=True);destination.rename(archive)
                destination.parent.mkdir(exist_ok=True);attempt.rename(destination)
                record['trajectory']=str((destination/'trajectory.npz').relative_to(root));record['result']=str((destination/'result.json').relative_to(root))
                record.pop('attempt',None)
                manifest['successful'][tid]=record;manifest['failed'].pop(tid,None)
            else:manifest['failed'][tid]=record
            manifest['successful_count']=len(manifest['successful']);manifest['failed_count']=len(manifest['failed'])
            manifest_path.write_text(json.dumps(manifest,indent=2))
            print(('PASS ' if passed else 'FAIL ')+tid+' '+record['reason']+'; success '+str(manifest['successful_count'])+'/30',flush=True)
            if passed:break
    print('FINISHED '+str(len(manifest['successful']))+'/30 verified',flush=True)

if __name__=='__main__':main()
