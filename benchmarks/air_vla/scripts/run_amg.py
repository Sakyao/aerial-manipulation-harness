#!/usr/bin/env python3
"""Run AIR-VLA tasks with a separately configured AMG robot and control pipeline."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/amg'))
from amg_airvla.contract import SCENES, load_tasks


def main(argv=None, *, grasp_trial=None, kit=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot',choices=('amg','airvla'),default='amg')
    p.add_argument('--scene',choices=(*SCENES,'all'),default='manipulation_room')
    p.add_argument('--arm-mount', choices=('above','below'), default='below', help='Arm installation; below is the default')
    p.add_argument('--tasks-json',type=Path)
    p.add_argument('--task-index',type=int,default=0)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--list',action='store_true')
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--check',action='store_true')
    policy=p.add_mutually_exclusive_group()
    policy.add_argument('--scripted',action='store_true')
    policy.add_argument('--policy',help='module:factory; factory(scene,instruction) returns an EE8 policy')
    p.add_argument('--duration',type=float,default=60.)
    p.add_argument('--steps',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--mpc-config',type=Path,help='Native whole-body MPC configuration JSON')
    p.add_argument('--base',type=float,nargs=3,help='Override initial base world XYZ, in metres')
    p.add_argument('--video',action='store_true',help='Record output/overview.mp4 from a third-person camera')
    p.add_argument('--video-camera',choices=('overview','perspective'),default='overview',
                   help='Use overview or the original scene Camera_Perspective pose and optics')
    p.add_argument('--gui',action='store_true')
    p.add_argument('--airvla-hybrid-policy', action='store_true',
                   help='Use training-camera RGB and 20 Hz policy updates for hybrid AIR-VLA policies')
    p.add_argument('--cameras',action='store_true',help='Enable AMG front/wrist RGB-D sensors; implied by --policy')
    p.add_argument('--output',type=Path)
    args=p.parse_args(argv)
    if args.airvla_hybrid_policy and (args.robot != 'airvla' or not args.policy):
        p.error('--airvla-hybrid-policy requires --robot airvla and --policy')
    args.cameras = args.cameras or bool(args.policy) or grasp_trial is not None
    if args.duration <= 0 or (args.steps is not None and args.steps <= 0):
        p.error('duration and steps must be positive')
    scenes=SCENES if args.scene=='all' else [args.scene]
    tasks_by_scene={s:load_tasks(ROOT,s,args.tasks_json) for s in scenes}
    if args.robot=='airvla':
        from amg_airvla.robots.airvla.profile import task_for_robot
        tasks_by_scene={s:[task_for_robot(t) for t in ts] for s,ts in tasks_by_scene.items()}
    if args.list:
        print(json.dumps(tasks_by_scene,indent=2));return 0
    if args.prepare:
        from amg_airvla.prepare import prepare_scene,prepare_robot
        if args.robot=='airvla':
            from amg_airvla.robots.airvla.asset import prepare
            prepare(ROOT)
        else:prepare_robot(ROOT)
        for s in scenes:print(json.dumps(prepare_scene(ROOT,s,tasks_by_scene[s]),indent=2))
        return 0
    if args.check:
        from pxr import Sdf,Usd,UsdPhysics
        from amg_airvla.contract import task_paths
        for s in scenes:
            path=ROOT/'amg_generated'/f'{s}.usda'
            stage=Usd.Stage.Open(str(path))
            if stage is None:raise ValueError(f'Prepare {s} first')
            for task in tasks_by_scene[s]:
                for name in task_paths(task):
                    prim=stage.GetPrimAtPath(name)
                    if not prim or not prim.IsActive():raise ValueError(f'Missing {name}')
            for name in ('Franka','quadcopter'):
                prim=stage.GetPrimAtPath('/World/'+name)
                assert not prim or not prim.IsActive()
            report=json.loads(path.with_suffix('.json').read_text())
            assert report['collision_prims']>0
            print(s,'task paths, collisions, original robot exclusion: OK')
        robot=Usd.Stage.Open(str(ROOT/'amg_generated'/('airvla_quad_panda.usda' if args.robot=='airvla' else 'amg_physx_below.usda' if args.arm_mount == 'below' else 'amg_physx.usda')))
        roots=[str(p.GetPath()) for p in robot.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        assert len(roots)==1,roots
        print(args.robot + ' articulation:',roots[0])
        return 0
    if args.scene=='all':p.error('--scene all is supported for --list, --prepare and --check; run physics in separate processes')
    if not 0 <= args.task_index < len(tasks_by_scene[args.scene]):p.error('task-index out of range')
    if not os.environ.get('ACADOS_SOURCE_DIR'):p.error('Set ACADOS_SOURCE_DIR or source scripts/amg_env.sh')
    if args.output is None:
        from datetime import datetime
        args.output=ROOT/'results'/args.robot/args.scene/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    args.output=args.output.resolve()
    report_path=ROOT/'amg_generated'/f'{args.scene}.json'
    if not report_path.exists():p.error('Run --prepare for this scene first')
    from amg_airvla.runtime import run
    return run(ROOT,args,tasks_by_scene[args.scene][args.task_index],json.loads(report_path.read_text()),
               grasp_trial=grasp_trial, kit=kit)


if __name__=='__main__':
    raise SystemExit(main())
