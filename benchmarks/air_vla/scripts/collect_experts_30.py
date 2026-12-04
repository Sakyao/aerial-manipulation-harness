"""Consolidate physically verified group trajectories without admitting failures."""
from pathlib import Path
import json,shutil,argparse,os
ROOT=Path(__file__).resolve().parents[1]
from amg_airvla.task_judge import successful_result
def collect(root,robot='amg'):
 catalog=json.loads((ROOT/'scripts/amg_expert_tasks_30.json').read_text());expected={t['expert_id']:t for t in catalog}
 destination=root/'successful';destination.mkdir(parents=True,exist_ok=True)
 for group in (root/'group_runs').glob('*'):
  for source in (group/'successful').glob('*'):
   if (destination/source.name).exists():continue
   result=json.loads((source/'result.json').read_text())
   if not successful_result(result):continue
   shutil.copytree(source,destination/source.name,ignore=shutil.ignore_patterns('acados_*'))
 manifest=dict(robot=robot,total_tasks=30,successful_count=0,successful={},pending=[],scope='Only full physically verified tasks; scripts/configs alone do not count.')
 for tid,t in expected.items():
  d=destination/tid
  if not (d/'trajectory.npz').exists():manifest['pending'].append(tid);continue
  r=json.loads((d/'result.json').read_text());p=r.get('physical_verification',{});assert r.get('robot','amg')==robot,'Robot mismatch'
  assert successful_result(r),tid
  assert r['task']['source_dataset_task']==t['source_dataset_task']
  manifest['successful'][tid]=dict(control_revision=r.get('control_revision'),episode_budget_seconds=r.get('episode_budget_seconds'),source_dataset_task=t['source_dataset_task'],scene=t['usd'],trajectory=str((d/'trajectory.npz').relative_to(root)),result=str((d/'result.json').relative_to(root)),physical_verification=p)
 manifest['control_revision_counts']={}
 for entry in manifest['successful'].values():
  revision=entry.get('control_revision','unknown')
  manifest['control_revision_counts'][revision]=manifest['control_revision_counts'].get(revision,0)+1
 manifest['successful_count']=len(manifest['successful'])
 (root/'verified_manifest.json').write_text(json.dumps(manifest,indent=2))
 lines=['# 30 项专家脚本与成功轨迹索引','',f"已通过完整物理验收：{manifest['successful_count']}/30。未通过项没有成功轨迹链接。",'', '| 场景 | 任务 | 专家入口 | 成功轨迹 | 补录视频 |','| --- | --- | --- | --- | --- |']
 if len(manifest['control_revision_counts'])>1:
  lines[4:4]=['本目录是成功示范覆盖集，包含不同控制版本；实际版本见每条 result.json，不代表固定版本的重复运行成功率。','']
 for tid,t in expected.items():
  group,slug=t['source_dataset_task'].split('/')
  script=Path(os.path.relpath(ROOT/'scripts/experts_30'/group/(slug+'.py'),root)).as_posix()
  trajectory=f'[trajectory.npz](successful/{tid}/trajectory.npz) · [验收](successful/{tid}/result.json)' if tid in manifest['successful'] else '待通过'
  video=root/'successful'/tid/'perspective.mp4'
  video_link=f'[播放]({Path(os.path.relpath(video,root)).as_posix()})' if video.exists() else '待录制'
  lines.append(f'| {group} | {slug} | [脚本]({script}) | {trajectory} | {video_link} |')
 lines+=['','仅保留 successful 中的一套成功数据；同目录的视频和轨迹来自同一次执行。']
 (root/'TRAJECTORIES.md').write_text('\n'.join(lines)+'\n')

 print(str(manifest['successful_count'])+'/30 verified; '+str(len(manifest['pending']))+' pending')
 return manifest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--robot',choices=['amg','airvla'],default='amg');p.add_argument('--output',type=Path);a=p.parse_args();a.output=a.output or ROOT/('expert_videos_airvla_mpc_30' if a.robot=='airvla' else 'expert_videos_30');collect(a.output.resolve(),a.robot)
