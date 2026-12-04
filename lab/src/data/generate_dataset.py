"""Spawn independent MuJoCo workers; one canonical LeRobot v3 writer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import cv2
import numpy as np
from src.common import JOINTS,CAMERAS,TASKS,STATE_DIMS,POLICY_STATE_DIMS,config
from src.perception.canonical_view import TARGET_NAMES

def encode_frame(row):
    out=dict(row)
    for key in list(out):
        if key.startswith('observation.images.'):
            ok,buf=cv2.imencode('.png',out[key][...,::-1]);
            if not ok: raise RuntimeError('PNG encoding failed')
            out[key]=buf.tobytes()
    return out

def decode_frame(row):
    out=dict(row)
    for key in list(out):
        if key.startswith('observation.images.') and isinstance(out[key],bytes):
            out[key]=cv2.imdecode(np.frombuffer(out[key],np.uint8),cv2.IMREAD_COLOR)[...,::-1].copy()
    return out

def rollout(args):
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    seed,task,profile,telemetry,wrist=args; e=SO101Env(dr_profile=profile,telemetry_mode=telemetry,wrist_color_mode=wrist)
    try:
        obs,_=e.reset(seed=seed,options={'task':task}); teacher=Teacher(e); teacher.encode=encode_frame; return teacher.clear(obs) if task==-1 else [teacher.run(obs)]
    finally: e.close()

def features(dim,h,w,local=False):
    names=[*JOINTS,*('tracking_error.'+j for j in JOINTS),*('load_residual.'+j for j in JOINTS)][:dim-7]+list(TARGET_NAMES); cams=('wrist',) if local else CAMERAS
    return {'observation.state':{'dtype':'float32','shape':(dim,),'names':names},'action':{'dtype':'float32','shape':(6,),'names':list(JOINTS)},**{'observation.images.'+k:{'dtype':'video','shape':(3,256,256) if k=='top' else (3,h,w),'names':['channels','height','width']} for k in cams}}

def make_writer(root,repo_id,dim,local=False):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    c=config(); return LeRobotDataset.create(repo_id=repo_id,root=root,fps=c['fps'],robot_type='so101',features=features(dim,c['height'],c['width'],local),use_videos=True,image_writer_threads=2)

def write_episode(writer,rows,local=False):
    for row in rows:
        row=decode_frame(row)
        if local: row={k:v for k,v in row.items() if not k.startswith('observation.images.') or k.endswith('.wrist')}
        writer.add_frame(row)
    writer.save_episode()

def generate(root,episodes=1000,workers=2,seed=1000,profile='full_dr',telemetry='full_smoothed_force',wrist='grayscale',repo_id='local/so101_multitask',local_root=None,max_attempts_per_episode=20,tasks=tuple(range(5)),mode='clearing'):
    from src.data.validate_dataset import validate_frames
    root=Path(root); root.parent.mkdir(parents=True,exist_ok=True); failures=root.parent/(root.name+'_failed.jsonl'); manifest=root.parent/(root.name+'_accepted.jsonl'); quotas={t:episodes//len(tasks)+(i<episodes%len(tasks)) for i,t in enumerate(tasks)}; counts={t:0 for t in tasks}; dim=POLICY_STATE_DIMS[telemetry]; writer=make_writer(root,repo_id,dim); local_writer=make_writer(Path(local_root),repo_id+'_local',dim,True) if local_root else None; attempt=0
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool, failures.open('w') as bad, manifest.open('w') as good:
            while sum(counts.values())<episodes and attempt<episodes*max_attempts_per_episode:
                pending=[t for t in tasks if counts[t]<quotas[t]]; batch=[]
                for i in range(min(workers,episodes*max_attempts_per_episode-attempt)):
                    t=-1 if mode=='clearing' else pending[i%len(pending)]; batch.append((seed+attempt,t,profile,telemetry,wrist)); attempt+=1
                for args,results in zip(batch,pool.map(rollout,batch)):
                    for segment,result in enumerate(results):
                        t=result.skill; item={'seed':result.seed,'task':result.task,'skill':t,'target':result.target,'target_brick_id':result.target,'target_bin_id':result.destination,'remaining':result.remaining,'segment_index':segment,'initial_count':results[0].remaining,'reason':result.reason,'frames':len(result.frames)}
                        if not result.success:
                            bad.write(json.dumps(item)+'\n'); bad.flush(); continue
                        if t not in quotas or counts[t]>=quotas[t]: continue
                        try: validate_frames(result.frames,dim,config()['height'],config()['width'],wrist)
                        except ValueError as exc: bad.write(json.dumps({**item,'reason':str(exc)})+'\n'); bad.flush(); continue
                        write_episode(writer,result.frames); counts[t]+=1
                        if local_writer and result.local_frames: write_episode(local_writer,result.local_frames,True)
                        good.write(json.dumps({**item,'episode_index':sum(counts.values())-1})+'\n'); good.flush(); print('accepted',counts,flush=True)
    finally:
        writer.finalize()
        if local_writer: local_writer.finalize()
    if sum(counts.values())<episodes: raise RuntimeError(f'only {counts} successful episodes; inspect {failures}')
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--episodes',type=int,default=1000); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=1000); p.add_argument('--profile',choices=['nominal','full_dr'],default='full_dr'); p.add_argument('--telemetry',choices=STATE_DIMS,default='full_smoothed_force'); p.add_argument('--wrist',choices=['rgb','grayscale'],default='grayscale'); p.add_argument('--local-root'); p.add_argument('--max-attempts',type=int,default=20); p.add_argument('--mode',choices=['clearing','focused'],default='clearing'); p.add_argument('--tasks',type=int,nargs='+',choices=range(5),default=list(range(5))); a=p.parse_args(); generate(a.root,a.episodes,a.workers,a.seed,a.profile,a.telemetry,a.wrist,a.repo_id,a.local_root,a.max_attempts,tuple(a.tasks),a.mode)
if __name__=='__main__': main()
