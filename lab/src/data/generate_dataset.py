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
    seed,task,profile,telemetry,wrist,disturbance,contact_root,novel,*extra=args; opts=extra.pop() if extra and isinstance(extra[-1],dict) else {}; e=SO101Env(dr_profile=profile,telemetry_mode=telemetry,wrist_color_mode=wrist)
    from src.sim.hand import HAND_KINDS
    include_hand=disturbance>0 and bool(set(opts.get('disturbance_kinds',()))&set(HAND_KINDS))
    def setup_teacher(index=0):
        teacher=Teacher(e,disturbance_prob=disturbance,**opts);teacher.encode=encode_frame
        if contact_root:
            from src.control.contact_net import ContactRecorder
            teacher.contact_recorder=ContactRecorder()
        return teacher
    def save_contact(teacher,index=0):
        if contact_root and teacher.contact_recorder.windows:teacher.contact_recorder.save(Path(contact_root)/f'{seed}_{index}.npz')
    try:
        if extra:
            # All targets use identical reset task and seed; reset physical state each time.
            results=[]; slots=extra[0]
            for slot in slots:
                obs,_=e.reset(seed=seed,options={'task':2,'brick_count':6,'include_novel_objects':novel,'include_hand':include_hand}); teacher=setup_teacher(slot)
                brick=next(b for b in e.rnd.bricks if e.rnd.scatter_slots[b.name]==slot)
                result=teacher.run(obs,task=2,brick=brick); result.scatter_slot=slot; result.target_xy=brick.pos[:2].tolist(); result.counterfactual=True; results.append(result);save_contact(teacher,slot)
            return results
        obs,_=e.reset(seed=seed,options={'task':task,'include_novel_objects':novel,'include_hand':include_hand}); teacher=setup_teacher(); results=teacher.clear(obs) if task==-1 else [teacher.run(obs)];save_contact(teacher);return results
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

def generate(root,episodes=1000,workers=2,seed=1000,profile='full_dr',telemetry='full_smoothed_force',wrist='rgb',repo_id='local/so101_multitask',local_root=None,max_attempts_per_episode=20,tasks=tuple(range(5)),mode='clearing',disturbance_prob: float=.2,contact_root=None,include_novel_objects: bool=False,counterfactual_episodes: int=180,corrective_approach_prob: float=0.,grasp_affordances: bool=False,modality_augmentation: bool=True,delay_augmentation: int=0,disturbance_kinds: tuple[str,...]=('nudge','slip','bin_shift')):
    from src.data.validate_dataset import validate_frames
    from src.sim.hand import DISTURBANCE_KINDS,HAND_KINDS
    if not disturbance_kinds or not set(disturbance_kinds)<=set(DISTURBANCE_KINDS):raise ValueError('invalid disturbance kinds')
    teacher_options={'disturbance_kinds':tuple(disturbance_kinds),'corrective_approach_prob':corrective_approach_prob,'grasp_affordances':grasp_affordances,'modality_augmentation':modality_augmentation and wrist=='rgb'}
    if not 0<=delay_augmentation<=4:raise ValueError('delay augmentation must be 0..4')
    if not 0<=corrective_approach_prob<=1:raise ValueError('invalid corrective probability')
    if not 0<=disturbance_prob<=1: raise ValueError('invalid disturbance probability')
    if mode=='counterfactual': tasks=(2,)
    cf_budget=episodes if mode=='counterfactual' else counterfactual_episodes if mode=='mixed' else 0
    if cf_budget and cf_budget<6:raise ValueError('counterfactual coverage requires >=6 episodes')
    slot_counts={i:0 for i in range(6)}
    if contact_root:Path(contact_root).mkdir(parents=True,exist_ok=True)
    root=Path(root); root.parent.mkdir(parents=True,exist_ok=True); failures=root.parent/(root.name+'_failed.jsonl'); manifest=root.parent/(root.name+'_accepted.jsonl'); quotas={t:episodes//len(tasks)+(i<episodes%len(tasks)) for i,t in enumerate(tasks)}; counts={t:0 for t in tasks};
    if mode=='mixed' and (2 not in quotas or cf_budget>quotas[2]):raise ValueError('counterfactual budget must fit skill 2 quota')
    dim=POLICY_STATE_DIMS[telemetry]; writer=make_writer(root,repo_id,dim); local_writer=make_writer(Path(local_root),repo_id+'_local',dim,True) if local_root else None; attempt=0
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool, failures.open('w') as bad, manifest.open('w') as good:
            while sum(counts.values())<episodes and attempt<episodes*max_attempts_per_episode:
                pending=[t for t in tasks if counts[t]<quotas[t]]; batch=[]
                for i in range(min(workers,episodes*max_attempts_per_episode-attempt)):
                    t=-1 if mode in ('clearing','mixed') else pending[i%len(pending)]
                    if sum(slot_counts.values())<cf_budget:
                        slots=tuple(sorted(slot_counts,key=lambda k:(slot_counts[k],(k-attempt)%6))[:3]); batch.append((seed+attempt,2,profile,telemetry,wrist,disturbance_prob,contact_root,include_novel_objects,slots,teacher_options))
                    else: batch.append((seed+attempt,t,profile,telemetry,wrist,disturbance_prob,contact_root,include_novel_objects,teacher_options))
                    attempt+=1
                for args,results in zip(batch,pool.map(rollout,batch)):
                    for segment,result in enumerate(results):
                        t=result.skill; item={'seed':result.seed,'task':result.task,'skill':t,'target':result.target,'target_brick_id':result.target,'target_bin_id':result.destination,'remaining':result.remaining,'segment_index':segment,'initial_count':results[0].remaining,'reason':result.reason,'frames':len(result.frames),'scatter_slot':getattr(result,'scatter_slot',None),'target_xy':getattr(result,'target_xy',None),'counterfactual':getattr(result,'counterfactual',False),'disturbance':result.disturbance,**(result.disturbance_metrics or {})}
                        if not result.success:
                            bad.write(json.dumps(item)+'\n'); bad.flush(); continue
                        if t not in quotas or counts[t]>=quotas[t]: continue
                        try: validate_frames(result.frames,dim,config()['height'],config()['width'],wrist)
                        except ValueError as exc: bad.write(json.dumps({**item,'reason':str(exc)})+'\n'); bad.flush(); continue
                        if item['scatter_slot'] is not None and t in (2,3,4):
                            item['target_xy']=decode_frame(result.frames[0])['observation.state'][-7:-5].tolist()
                        if result.counterfactual:
                            slot=result.scatter_slot; cap=cf_budget//6+(slot<cf_budget%6)
                            if slot_counts[slot]>=cap:continue
                            item['target_xy']=decode_frame(result.frames[0])['observation.state'][-7:-5].tolist();slot_counts[slot]+=1
                        if delay_augmentation:
                            from src.data.delay import delay_rows
                            delay=int(np.random.default_rng(result.seed+segment).integers(1,delay_augmentation+1));result.frames=delay_rows(result.frames,delay);item['observation_delay']=delay
                        write_episode(writer,result.frames); counts[t]+=1
                        if local_writer and result.local_frames: write_episode(local_writer,result.local_frames,True)
                        good.write(json.dumps({**item,'episode_index':sum(counts.values())-1})+'\n'); good.flush(); print('accepted',counts,flush=True)
    finally:
        writer.finalize()
        if local_writer: local_writer.finalize()
    if sum(counts.values())<episodes: raise RuntimeError(f'only {counts} successful episodes; inspect {failures}')
    from src.data.coverage import guard_dataset
    guard_dataset(root)
    from src.data.quantiles import update_quantiles
    update_quantiles(root)
    if mode in ('counterfactual','mixed'):
        from src.data.coverage import coverage,read_manifest
        report=coverage(read_manifest(root)); print(json.dumps(report,indent=2))
        if not report['passed']: raise RuntimeError('counterfactual coverage gate failed')
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--episodes',type=int,default=1000); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=1000); p.add_argument('--profile',choices=['nominal','full_dr'],default='full_dr'); p.add_argument('--telemetry',choices=STATE_DIMS,default='full_smoothed_force'); p.add_argument('--wrist','--wrist-color-mode',choices=['rgb','grayscale'],default='rgb'); p.add_argument('--corrective-approach-prob',type=float,default=0.); p.add_argument('--grasp-affordances',action='store_true'); p.add_argument('--no-modality-augmentation',action='store_true');p.add_argument('--delay-augmentation',type=int,choices=range(5),default=0); p.add_argument('--local-root'); p.add_argument('--max-attempts',type=int,default=20); p.add_argument('--counterfactual-episodes',type=int,default=180); p.add_argument('--contact-root'); p.add_argument('--include-novel-objects',action='store_true'); p.add_argument('--disturbance-prob',type=float,default=.2); from src.sim.hand import DISTURBANCE_KINDS; p.add_argument('--disturbance-kinds',nargs='+',choices=DISTURBANCE_KINDS,default=['nudge','slip','bin_shift']); p.add_argument('--mode',choices=['clearing','focused','counterfactual','mixed'],default='clearing'); p.add_argument('--tasks',type=int,nargs='+',choices=range(5),default=list(range(5))); a=p.parse_args();
    if a.mode=='counterfactual': a.tasks=[2]
    generate(a.root,a.episodes,a.workers,a.seed,a.profile,a.telemetry,a.wrist,a.repo_id,a.local_root,a.max_attempts,tuple(a.tasks),a.mode,a.disturbance_prob,a.contact_root,a.include_novel_objects,a.counterfactual_episodes,a.corrective_approach_prob,a.grasp_affordances,not a.no_modality_augmentation,a.delay_augmentation,tuple(a.disturbance_kinds))
if __name__=='__main__': main()
