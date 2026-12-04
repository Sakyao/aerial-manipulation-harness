"""Check the physical admissions and numerical schema of the 30 expert rollouts."""
from pathlib import Path
import argparse,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
from amg_airvla.task_judge import successful_result

def verify(root,robot='amg'):
    tasks=json.loads((ROOT/'scripts/amg_expert_tasks_30.json').read_text())
    report=dict(expected_tasks=len(tasks),verified_tasks=0,total_samples=0,tasks={})
    required={'time_s','action','base','base_quat_wxyz','base_linear_velocity_world','base_angular_velocity_body','tool','tool_quat_wxyz','measured_tool','arm_joints','arm_joint_velocities','arm_targets','motors','gripper_finger_m','expert_subtask','object_paths','object_positions','object_quaternions_wxyz','phase'}
    for task in tasks:
        tid=task['expert_id'];p=root/'successful'/tid
        result=json.loads((p/'result.json').read_text())
        assert result.get('robot','amg')==robot,'Robot mismatch'
        assert successful_result(result),tid
        assert result['physical_verification']['success'] and result['startup_settling']['ready'],tid
        assert result['task']['source_dataset_task']==task['source_dataset_task'],tid
        admission=json.loads((p/'admission.json').read_text());assert admission['admitted'],tid
        with np.load(p/'trajectory.npz',allow_pickle=False) as a:
            assert required.issubset(a.files),(tid,required-set(a.files))
            status_key='solver_status' if robot=='airvla' else 'mpc_status'
            assert status_key in a.files,tid
            n=len(a['time_s']);assert n>50,tid
            np.testing.assert_allclose(np.diff(a['time_s']),.02,atol=1e-9)
            for k in a.files:
                v=a[k]
                if k!='object_paths':assert len(v)==n,(tid,k)
                if v.dtype.kind in 'fiu':assert np.isfinite(v).all(),(tid,k)
            for k,width in [('action',8),('base',3),('tool',3),('arm_joints',7 if robot=='airvla' else 4),('arm_joint_velocities',7 if robot=='airvla' else 4),('motors',4 if robot=='airvla' else 6)]:
                assert a[k].shape==(n,width),(tid,k,a[k].shape)
            count=len(a['object_paths'])
            assert a['object_positions'].shape==(n,count,3),tid
            assert a['object_quaternions_wxyz'].shape==(n,count,4),tid
            for k in ['base_quat_wxyz','tool_quat_wxyz','object_quaternions_wxyz']:
                np.testing.assert_allclose(np.linalg.norm(a[k],axis=-1),1.,atol=1e-3)
            np.testing.assert_allclose(np.linalg.norm(a['action'][:,3:7],axis=-1),1.,atol=1e-6)
            assert np.max(np.abs(a['action'][:,7]))<=1.+1e-6,tid
            force_validation = {}
            if robot == 'airvla':
                from scipy.spatial.transform import Rotation
                assert 'base_force' in a.files,tid
                rotation=Rotation.from_quat(a['base_quat_wxyz'][:,[1,2,3,0]]).as_matrix()
                body_force=np.einsum('nji,nj->ni',rotation,a['base_force'])
                thrust_max=result['robot_configuration']['simulation_parameters']['maximum_thrust_per_rotor_n']
                collective=np.linalg.norm(a['base_force'],axis=1)
                realised=thrust_max*a['motors'].sum(axis=1)
                np.testing.assert_allclose(body_force[:,:2],0.,atol=1e-6)
                np.testing.assert_allclose(collective,realised,atol=1e-5)
                assert np.all((a['motors']>=0.)&(a['motors']<=1.)),tid
                if result.get('control')=='quad_panda_whole_body_nmpc':
                    assert result.get('actuation_mode')=='rotor_thrust_and_joint_torque',tid
                    for key,width in [('arm_joint_torques',7),('motor_thrusts_n',4),('mpc_predicted_state',26),('mpc_disturbance',13)]:
                        assert key in a.files and a[key].shape==(n,width),(tid,key)
                    assert np.all(a[status_key]==0),tid
                    assert 'arm_ik_targets' not in a.files,tid
                    np.testing.assert_allclose(a['motor_thrusts_n'],a['motors']*thrust_max,atol=1e-4)
                    limits=np.array(result['robot_configuration']['whole_body_mpc']['joint_effort_limits_nm'])
                    assert np.all(np.abs(a['arm_joint_torques'])<=limits+1e-4),tid
                    assert 'mpc_solve_time_s' in a.files and np.all(a['mpc_solve_time_s']>0),tid
                    config=result['robot_configuration']['whole_body_mpc']['config']
                    rate=np.r_[np.full(4,config['motor_force_rate_n_s']),np.full(4,config['shoulder_torque_rate_nm_s']),np.full(3,config['wrist_torque_rate_nm_s'])]
                    command=np.c_[a['motor_thrusts_n'],a['arm_joint_torques']]
                    assert np.all(np.abs(np.diff(command,axis=0))<=rate*.02+1e-4),tid
                force_validation=dict(max_body_lateral_force_n=float(np.abs(body_force[:,:2]).max()),
                                      max_collective_allocation_error_n=float(np.abs(collective-realised).max()))
            if 'mpc_solve_time_s' in a.files:
                force_validation['mpc_solve_time_ms_p50_p95_max']=(1000*np.quantile(a['mpc_solve_time_s'],[.5,.95,1.])).tolist()
            report['tasks'][tid]=dict(control_revision=result.get('control_revision'),samples=n,duration_s=float(a['time_s'][-1]),object_count=count,solver_status_values=np.unique(a[status_key]).tolist(),robot=robot,**force_validation)
            report['total_samples']+=n
        report['verified_tasks']+=1
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot',choices=['amg','airvla'],default='amg')
    p.add_argument('--output',type=Path)
    p.add_argument('--report',type=Path)
    args=p.parse_args();args.output=args.output or ROOT/('expert_videos_airvla_mpc_30' if args.robot=='airvla' else 'expert_videos_30');report=verify(args.output.resolve(),args.robot)
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['verified_tasks']}/{report['expected_tasks']} verified; {report['total_samples']} samples")
