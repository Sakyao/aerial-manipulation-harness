"""Collect only complete, decodable videos from physically successful experts."""
from pathlib import Path
import json,shutil,argparse,os
import cv2
ROOT=Path(__file__).resolve().parents[1]
from amg_airvla.task_judge import successful_result

def collect(root,recheck=False,robot='amg'):
    tasks=json.loads((ROOT/'scripts/amg_expert_tasks_30.json').read_text())
    manifest=dict(total_tasks=30,video_count=0,successful={},pending=[],camera='original Camera_Perspective; 640x480; simulation-time playback')
    rows=[f'# 30 项 {robot.upper()} 专家任务录像','', '| 场景 | 任务 | 视频 |','| --- | --- | --- |']
    for task in tasks:
        tid=task['expert_id'];group,slug=task['source_dataset_task'].split('/')
        canonical=root/'successful'/tid
        run=canonical
        if not (run/'result.json').exists():
            candidates=[p/'successful'/tid for p in (root/'group_runs').glob('*') if (p/'successful'/tid/'result.json').exists()]
            if candidates:run=candidates[0]
        result_path=run/'result.json';video=run/'perspective.mp4';record=None
        if result_path.exists() and video.exists():
            result=json.loads(result_path.read_text());assert result.get('robot','amg')==robot,'Robot mismatch'
            assert successful_result(result),tid
            assert result['task']['source_dataset_task']==task['source_dataset_task'] and result['video_camera']=='perspective',tid
            assert json.loads((run/'admission.json').read_text())['admitted'],tid
            if not canonical.exists():
                canonical.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(run,canonical,ignore=shutil.ignore_patterns('acados_*','startup_trace.jsonl','startup_states.jsonl','console.log'))
            run=canonical;result_path=run/'result.json';video=run/'perspective.mp4'
            target=video
            if recheck or not target.exists() or not target.with_suffix('.validation.json').exists() or target.stat().st_size!=video.stat().st_size:
                cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);frames=0;shape=None
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    frames+=1;shape=list(frame.shape[:2])
                cap.release()
                assert frames==result['video_frames'] and frames>1 and shape==[480,640],(tid,frames,result['video_frames'],shape)
                assert abs(frames/fps-result['simulation_seconds'])<.2,(tid,frames/fps,result['simulation_seconds'])
                (target.with_suffix('.validation.json')).write_text(json.dumps(dict(decoded_frames=frames,fps=fps,duration_s=frames/fps,shape=shape),indent=2))
            validation=json.loads(target.with_suffix('.validation.json').read_text())
            record=dict(video=str(target.relative_to(root)),result=str(result_path.relative_to(root)),**validation)
        if record:
            if not canonical.exists():
                canonical.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(run,canonical,ignore=shutil.ignore_patterns('acados_*','startup_trace.jsonl','startup_states.jsonl','console.log'))
            record['result']=str((canonical/'result.json').relative_to(root))
            manifest['successful'][tid]=record
            rows.append(f"| {group} | {slug} | [播放]({record['video']}) |")
        else:
            manifest['pending'].append(tid);rows.append(f'| {group} | {slug} | 待录制通过 |')
    manifest['video_count']=len(manifest['successful'])
    rows[1]=f"\n已录制并通过整项物理验收、完整解码检查：**{manifest['video_count']}/30**。\n"
    rows+=['','视频、trajectory.npz、trace.jsonl 和物理验收均位于同一 successful/<expert_id>/ 目录，来自同一次执行。']
    (root/'INDEX.md').write_text('\n'.join(rows)+'\n')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"{manifest['video_count']}/30 verified videos")
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--robot',choices=['amg','airvla'],default='amg');p.add_argument('--output',type=Path);p.add_argument('--recheck',action='store_true');a=p.parse_args();a.output=a.output or ROOT/('expert_videos_airvla_mpc_30' if a.robot=='airvla' else 'expert_videos_30');a.output.mkdir(parents=True,exist_ok=True);collect(a.output.resolve(),a.recheck,a.robot)
