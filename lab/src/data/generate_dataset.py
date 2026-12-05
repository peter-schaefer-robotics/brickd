"""Spawn independent MuJoCo workers; one canonical LeRobot v3 writer."""
import os
import argparse
from collections import deque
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

def dataset_cameras(cameras=None,wrist_size=None) -> tuple[tuple[str,...],int|None]:
    """Stored policy cameras and square wrist size; defaults from configs/sim_env.yaml `dataset:`."""
    ds=config().get('dataset',{})
    cams=tuple(cameras or ds.get('cameras',CAMERAS))
    if 'top' not in cams or not set(cams)<=set(CAMERAS):raise ValueError(f'cameras must include top and be among {CAMERAS}')
    size=ds.get('wrist_size') if wrist_size is None else (wrist_size or None)
    return tuple(k for k in CAMERAS if k in cams),(int(size) if size else None)

def make_encoder(cameras=CAMERAS,wrist_size=None):
    """Drop unstored cameras and resize the wrist view before PNG encoding (worker side)."""
    def encode(row):
        out={k:v for k,v in row.items() if not k.startswith('observation.images.') or k.rsplit('.',1)[-1] in cameras}
        # wrist and inspect are stored square at wrist_size (inspect was 480x640: ~4.7x the pixels of top).
        for cam in ('wrist','inspect'):
            if wrist_size and 'observation.images.'+cam in out:
                out['observation.images.'+cam]=cv2.resize(out['observation.images.'+cam],(wrist_size,wrist_size),interpolation=cv2.INTER_AREA)
        return encode_frame(out)
    return encode

def decode_frame(row):
    out=dict(row)
    for key in list(out):
        if key.startswith('observation.images.') and isinstance(out[key],bytes):
            out[key]=cv2.imdecode(np.frombuffer(out[key],np.uint8),cv2.IMREAD_COLOR)[...,::-1].copy()
    return out

def rollout(args):
    from time import perf_counter
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Rollout, Teacher
    seed,task,profile,telemetry,wrist,disturbance,contact_root,novel,*extra=args; opts=dict(extra.pop()) if extra and isinstance(extra[-1],dict) else {}
    env_opts=opts.pop('env',{}); cfg=config()
    start_state=opts.pop('start_state',None)
    for section,values in env_opts.get('overrides',{}).items():cfg.setdefault(section,{}).update(values)
    cameras=tuple(env_opts.get('cameras',CAMERAS)); wrist_size=env_opts.get('wrist_size')
    gripper_model=start_state['scene']['gripper'] if start_state is not None else None
    e=SO101Env(cfg=cfg,dr_profile=profile,telemetry_mode=telemetry,wrist_color_mode=wrist,cameras=cameras,gripper_model=gripper_model)
    from src.sim.hand import HAND_KINDS
    include_hand=disturbance>0 and bool(set(opts.get('disturbance_kinds',()))&set(HAND_KINDS))
    def setup_teacher(index=0):
        teacher=Teacher(e,disturbance_prob=disturbance,**opts);teacher.encode=make_encoder(cameras,wrist_size)
        if contact_root:
            from src.control.contact_net import ContactRecorder
            teacher.contact_recorder=ContactRecorder()
        return teacher
    def save_contact(teacher,index=0):
        if contact_root and teacher.contact_recorder.windows:teacher.contact_recorder.save(Path(contact_root)/f'{seed}_{index}.npz')
    try:
        if start_state is not None:
            started=perf_counter()
            try:
                obs,_=e.reset(seed=seed,options=start_state['scene']['reset'])
                teacher=setup_teacher()
                result=teacher.run(obs,start_state=start_state)
            except (KeyError,ValueError,TypeError) as exc:
                result=Rollout(start_state['prompt'],[],False,f'invalid correction start: {exc}',seed,[],
                               skill=task,target=start_state['target'],target_kind=start_state['target_kind'])
            result.disturbance_metrics={
                **(result.disturbance_metrics or {}),'dagger_start':True,'start_frame':start_state['frame'],
                'attempt_frame':start_state['attempt_frame'],'failure_reason':start_state['reason'],
                'teacher_s':round(perf_counter()-started,3),
            }
            return [result]
        if extra:
            from src.common import config as _config
            nslot=1 if _config()['brick'].get('placement')=='uniform' else 6
            # All targets use identical reset task and seed; reset physical state each time.
            results=[]; slots=extra[0]
            for slot in slots:
                # Uniform placement: 2-5 bricks per scene (dense 5-brick scenes only would distort distractor layouts).
                count=int(np.random.default_rng([seed,13]).integers(2,6)) if nslot==1 else 6
                obs,_=e.reset(seed=seed,options={'task':2,'brick_count':count,'include_novel_objects':novel,'include_hand':include_hand}); teacher=setup_teacher(slot)
                brick=next(b for b in e.rnd.bricks if e.rnd.scatter_slots.get(b.name)==slot)
                # Alternate scenes between COMBINED and phased PICK(+PLACE) (Gemini review): otherwise the PICK
                # prompt never gets multi-brick target-selection supervision, though the runtime uses it on clean bricks.
                cf_task=4 if (opts.get('phase_mode')=='vla' and seed%2) else 2
                result=teacher.run(obs,task=cf_task,brick=brick); result.scatter_slot=slot; result.target_xy=brick.pos[:2].tolist(); result.counterfactual=True; results.append(result);save_contact(teacher,slot)
            return results
        obs,_=e.reset(seed=seed,options={'task':task,'include_novel_objects':novel,'include_hand':include_hand}); teacher=setup_teacher(); results=teacher.clear(obs) if task==-1 else [teacher.run(obs)];save_contact(teacher);return results
    finally: e.close()

def image_shape(camera,h,w,wrist_size=None):
    if camera=='top':return (3,256,256)
    if camera in ('wrist','inspect') and wrist_size:return (3,wrist_size,wrist_size)
    return (3,h,w)

def features(dim,h,w,local=False,cameras=CAMERAS,wrist_size=None):
    names=[*JOINTS,*('tracking_error.'+j for j in JOINTS),*('load_residual.'+j for j in JOINTS)][:dim-7]+list(TARGET_NAMES); cams=('wrist',) if local else cameras
    return {'observation.state':{'dtype':'float32','shape':(dim,),'names':names},'action':{'dtype':'float32','shape':(6,),'names':list(JOINTS)},**{'observation.images.'+k:{'dtype':'video','shape':image_shape(k,h,w,wrist_size),'names':['channels','height','width']} for k in cams}}

def make_writer(root,repo_id,dim,local=False,*,streaming=False,resume=False,cameras=CAMERAS,wrist_size=None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    options={'streaming_encoding':streaming,'encoder_threads':2 if streaming else None}
    if resume:
        writer=LeRobotDataset(repo_id=repo_id,root=root,**options)
        if not streaming:writer.start_image_writer(0,2)
        return writer
    c=config()
    return LeRobotDataset.create(repo_id=repo_id,root=root,fps=c['fps'],robot_type='so101',
                                 features=features(dim,c['height'],c['width'],local,cameras,wrist_size),use_videos=True,
                                 image_writer_threads=0 if streaming else 2,**options)

def write_episode(writer,rows,local=False):
    for row in rows:
        row=decode_frame(row)
        if local: row={k:v for k,v in row.items() if not k.startswith('observation.images.') or k.endswith('.wrist')}
        writer.add_frame(row)
    writer.save_episode()

def generate(root,episodes=None,workers=2,seed=1000,profile='full_dr',telemetry='full_smoothed_force',wrist='rgb',repo_id='local/so101_multitask',local_root=None,max_attempts_per_episode=20,tasks=tuple(range(5)),mode='clearing',disturbance_prob: float=.2,contact_root=None,include_novel_objects: bool=False,counterfactual_episodes: int=180,corrective_approach_prob: float=0.,grasp_affordances: bool=False,modality_augmentation: bool=True,delay_augmentation: int=0,disturbance_kinds: tuple[str,...]=('nudge','slip','bin_shift'),*,streaming=False,resume=False,stop_file=None,max_localization_error_mm: float=15.0,cameras=None,wrist_size=None,gripper=None,scatter_jitter_mm=None,quality_gate: bool=True,min_quality_score: float=0.,phase_mode: str='legacy',recovery_start_prob: float=0.,start_states=None,brick_kinds: dict|None=None,jam_recovery_prob: float=0.):
    from src.data.validate_dataset import validate_frames
    from src.sim.hand import DISTURBANCE_KINDS,HAND_KINDS
    if not disturbance_kinds or not set(disturbance_kinds)<=set(DISTURBANCE_KINDS):raise ValueError('invalid disturbance kinds')
    if max_localization_error_mm<=0:raise ValueError('max_localization_error_mm must be positive')
    states=None
    correction_cap=episodes if start_states is not None else None
    if start_states is not None:
        if resume or mode!='clearing' or scatter_jitter_mm is not None or delay_augmentation:
            raise ValueError('correction states require a fresh dataset without scene or delay overrides')
        states=[json.loads(line) for line in Path(start_states).read_text().splitlines() if line.strip()]
        if not states:
            raise ValueError('no correction states supplied')
        telemetry,wrist=states[0]['scene']['telemetry'],states[0]['scene']['wrist']
        if any((s['scene']['telemetry'],s['scene']['wrist'])!=(telemetry,wrist) for s in states):
            raise ValueError('correction states must share telemetry and wrist modalities')
        episodes=len(states) if episodes is None else episodes
        phase_mode='vla'
        modality_augmentation=False
        tasks=(2,4)
    elif episodes is None:
        episodes=1000
    if episodes<1:
        raise ValueError('episode count must be positive')
    cameras,wrist_size=dataset_cameras(cameras,wrist_size)
    overrides={}
    if gripper is not None:overrides['gripper']={'model':gripper}
    if scatter_jitter_mm is not None:overrides['brick']={'scatter_jitter':scatter_jitter_mm/1000.0}
    if brick_kinds:overrides.setdefault('brick',{})['kinds']=dict(brick_kinds)  # shape mix, e.g. more hard bricks
    teacher_options={'disturbance_kinds':tuple(disturbance_kinds),'corrective_approach_prob':corrective_approach_prob,'grasp_affordances':grasp_affordances,'modality_augmentation':modality_augmentation and wrist=='rgb','max_localization_error_m':max_localization_error_mm/1000.0,'phase_mode':phase_mode,'recovery_start_prob':recovery_start_prob,'jam_recovery_prob':jam_recovery_prob,
                     'env':{'cameras':cameras,'wrist_size':wrist_size,'overrides':overrides}}
    if not 0<=delay_augmentation<=4:raise ValueError('delay augmentation must be 0..4')
    if not 0<=corrective_approach_prob<=1:raise ValueError('invalid corrective probability')
    if not 0<=disturbance_prob<=1: raise ValueError('invalid disturbance probability')
    if mode=='counterfactual': tasks=(2,4) if phase_mode=='vla' else (2,)  # vla: scenes alternate COMBINED / PICK+PLACE
    cf_budget=episodes if mode=='counterfactual' else counterfactual_episodes if mode=='mixed' else 0
    if cf_budget and cf_budget<6:raise ValueError('counterfactual coverage requires >=6 episodes')
    # Uniform placement: one target per multi-brick scene (brick 0, placed first and uniformly), so
    # no layout is reused across episodes; legacy slot layouts keep 6 slot quotas and up to 3 targets per scene.
    from src.common import config as _config
    nslot=1 if _config()['brick'].get('placement')=='uniform' else 6
    slot_counts={i:0 for i in range(nslot)}; planned={i:0 for i in range(nslot)}
    if contact_root:Path(contact_root).mkdir(parents=True,exist_ok=True)
    root=Path(root); root.parent.mkdir(parents=True,exist_ok=True); failures=root.parent/(root.name+'_failed.jsonl'); manifest=root.parent/(root.name+'_accepted.jsonl'); weights_path=root.parent/(root.name+'_chunk_weights.jsonl'); quotas={t:episodes//len(tasks)+(i<episodes%len(tasks)) for i,t in enumerate(tasks)}; counts={t:0 for t in tasks};
    if states is not None: quotas=dict.fromkeys(tasks,episodes)
    if mode=='mixed' and (2 not in quotas or cf_budget>quotas[2]):raise ValueError('counterfactual budget must fit skill 2 quota')
    dim=POLICY_STATE_DIMS[telemetry]; attempt=0; n_written=0
    if resume:
        if mode!='counterfactual' or local_root:
            raise ValueError('resume requires counterfactual mode without a local dataset')
        from src.data.validate_dataset import validate
        rows=[json.loads(line) for line in manifest.read_text().splitlines()]
        failed=[json.loads(line) for line in failures.read_text().splitlines()]
        report=validate(root)
        if (report['episodes']!=len(rows) or report['state_dim']!=dim or len(rows)>episodes
                or any(r['episode_index']!=i or r['skill']!=2 or not r['counterfactual']
                       for i,r in enumerate(rows))):
            raise ValueError('existing dataset and accepted manifest do not match the requested collection')
        for row in rows:slot_counts[row['scatter_slot']]+=1
        if any(n>cf_budget//nslot+(slot<cf_budget%nslot) for slot,n in slot_counts.items()):
            raise ValueError('existing dataset exceeds the requested slot quotas')
        counts[2]=len(rows); n_written=len(rows)
        attempt=max((r['seed']-seed+1 for r in rows+failed),default=0)
    writer=make_writer(root,repo_id,dim,streaming=streaming,resume=resume,cameras=cameras,wrist_size=wrist_size)
    local_writer=make_writer(Path(local_root),repo_id+'_local',dim,True,streaming=streaming,wrist_size=wrist_size) if local_root else None
    manifest_mode='a' if resume else 'w'
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool, failures.open(manifest_mode) as bad, manifest.open(manifest_mode) as good, weights_path.open(manifest_mode) as weight_file:
            # Rolling submission: keep 2x workers rollouts in flight and consume them in submission order, so
            # no worker waits for the slowest rollout of a batch or for the main process writing episodes.
            inflight=deque(); stop=False; limit=len(states) if states is not None else episodes*max_attempts_per_episode; window=max(2*workers,workers+1)
            while True:
                while not stop and len(inflight)<window and attempt<limit and sum(counts.values())<episodes:
                    if stop_file and Path(stop_file).exists(): stop=True; break
                    pending=[t for t in tasks if counts[t]<quotas[t]]
                    t=-1 if mode in ('clearing','mixed') else pending[attempt%len(pending)]
                    if states is not None:
                        state=states[attempt]
                        t=4 if state['phase']=='PICK' else 2
                        args=(state['seed'],t,state['scene']['profile'],telemetry,wrist,0.,None,False,
                              {**teacher_options,'start_state':state})
                    elif sum(slot_counts.values())<cf_budget:
                        open_slots=[k for k,n in slot_counts.items() if n<cf_budget//nslot+(k<cf_budget%nslot)]
                        slots=tuple(sorted(open_slots,key=lambda k:(slot_counts[k]+planned[k],(k-attempt)%nslot))[:3])
                        for k in slots: planned[k]+=1
                        args=(seed+attempt,2,profile,telemetry,wrist,disturbance_prob,contact_root,include_novel_objects,slots,teacher_options)
                    else: args=(seed+attempt,t,profile,telemetry,wrist,disturbance_prob,contact_root,include_novel_objects,teacher_options)
                    inflight.append((args,pool.submit(rollout,args))); attempt+=1
                if not inflight: break
                args,future=inflight.popleft(); results=future.result()
                if len(args)==10:
                    for k in args[8]: planned[k]-=1
                for segment,result in enumerate(results):
                    t=result.skill; gt_xy=getattr(result,'target_xy',None); loc_err_mm=getattr(result,'localization_error_mm',None)
                    item={'seed':result.seed,'task':result.task,'skill':t,'target':result.target,'target_kind':result.target_kind,'target_brick_id':result.target,'target_bin_id':result.destination,'remaining':result.remaining,'segment_index':segment,'initial_count':results[0].remaining,'reason':result.reason,'frames':len(result.frames),'scatter_slot':getattr(result,'scatter_slot',None),'target_xy':gt_xy,'gt_target_xy':gt_xy,'localization_error_mm':loc_err_mm,'counterfactual':getattr(result,'counterfactual',False),'disturbance':result.disturbance,'grasp_yaw':result.grasp_yaw,'state_yaw':result.state_yaw,'yaw_flip':result.yaw_flip,'dagger_start':False,**(result.disturbance_metrics or {})}
                    if states is not None: item['teacher_success']=bool(result.success)
                    quality=result.quality
                    if quality is not None:
                        from src.data.quality import summary
                        item.update(summary(quality))
                    if not result.success:
                        bad.write(json.dumps(item)+'\n'); bad.flush(); continue
                    if t not in quotas or counts[t]>=quotas[t]: continue
                    if quality is not None and quality['rejected'] and (result.disturbance or (result.disturbance_metrics or {}).get('recovery_start') or (result.disturbance_metrics or {}).get('dagger_start') or (result.disturbance_metrics or {}).get('jam_recovery')):  # corrections are slow by nature: safety gates only (64/101 were rejected on pace)
                        # Disturbed / recovery-start demos are slow and re-grasp by design (a slip's re-approach reads as a
                        # 5 s "release", hand waits as dead holds): only the physical-safety gates apply to them.
                        safety=[r for r in quality['reject_reasons'] if r.split('=')[0] in ('robot_force_n','tracking_error_rad','carry_one_jaw_frac','carry_tilt_deg') or r=='task failed']   # a one-jaw 'fork' carry is never taught, corrections included
                        quality={**quality,'rejected':bool(safety),'reject_reasons':safety,'relaxed_gates':True}
                        from src.data.quality import summary
                        item.update(summary(quality)); item['relaxed_gates']=True
                    if quality is not None and quality_gate and (quality['rejected'] or (quality['score']<min_quality_score and not quality.get('relaxed_gates'))):
                        reason='quality gate: '+('; '.join(quality['reject_reasons']) or f"score {quality['score']:.1f}<{min_quality_score:g}")
                        bad.write(json.dumps({**item,'reason':reason})+'\n'); bad.flush(); continue
                    try: validate_frames(result.frames,dim,config()['height'],config()['width'],wrist,cameras=cameras,wrist_size=wrist_size)
                    except ValueError as exc: bad.write(json.dumps({**item,'reason':str(exc)})+'\n'); bad.flush(); continue
                    pick=getattr(result,'pick_frames',None)
                    if pick is not None:
                        try: validate_frames(pick,dim,config()['height'],config()['width'],wrist,cameras=cameras,wrist_size=wrist_size)
                        except ValueError as exc: bad.write(json.dumps({**item,'reason':'pick segment: '+str(exc)})+'\n'); bad.flush(); continue
                    state_xy=decode_frame((pick or result.frames)[0])['observation.state'][-7:-5]
                    loc_limit=max(max_localization_error_mm,25.0) if (result.disturbance_metrics or {}).get('dagger_start') else max_localization_error_mm  # failure states may have nudged the brick
                    if loc_err_mm is not None and loc_err_mm>loc_limit:
                        bad.write(json.dumps({**item,'reason':f'localization error {loc_err_mm:.1f}mm exceeds {loc_limit:.1f}mm gate'})+'\n'); bad.flush(); continue
                    if gt_xy is not None and t in (1,2,3,4):
                        state_err_mm=float(np.linalg.norm(np.asarray(gt_xy)-state_xy)*1000.0)
                        jitter_margin=max(12.0,1500*float(os.environ.get('SO101_MARKER_BIG_M',.010)) if float(os.environ.get('SO101_MARKER_BIG_FRAC',0))>0 else 0) if (modality_augmentation and wrist=='rgb') else 0.0  # v2: large coord-error episodes
                        if state_err_mm>max_localization_error_mm+jitter_margin:
                            bad.write(json.dumps({**item,'localization_error_mm':state_err_mm,'reason':f'state target_xy error {state_err_mm:.1f}mm exceeds gate'})+'\n'); bad.flush(); continue
                    if item['scatter_slot'] is not None and t in (2,3,4):
                        item['target_xy']=state_xy.tolist()
                    if result.counterfactual:
                        slot=result.scatter_slot; cap=cf_budget//nslot+(slot<cf_budget%nslot)
                        if slot_counts[slot]>=cap:continue
                        item['target_xy']=state_xy.tolist();slot_counts[slot]+=1
                    if delay_augmentation:
                        from src.data.delay import delay_rows
                        delay=int(np.random.default_rng(result.seed+segment).integers(1,delay_augmentation+1));result.frames=delay_rows(result.frames,delay);item['observation_delay']=delay
                        if pick is not None: pick=delay_rows(pick,delay)
                    weights=list(quality['chunk_weights']) if quality is not None else None
                    if weights is not None:
                        # Correction windows (jam lift/re-centre, corrective re-alignment) move away from or around the
                        # grasp point, so pace weighting zeroes them; keep them at >= 1 so the policy learns the correction.
                        dm=result.disturbance_metrics or {}
                        for a,b in [w for w in ((dm.get('jam_recovery') or {}).get('frames'),dm.get('corrective_frames')) if w]:
                            weights[a:b]=[max(x,1.0) for x in weights[a:b]]
                    if pick is not None:
                        # Phased task 4: separate PICK episode, then the PLACE episode (different prompts).
                        write_episode(writer,pick); n_written+=1
                        if weights is not None:
                            weight_file.write(json.dumps({'episode_index':n_written-1,'weights':weights[:len(pick)]})+'\n'); weights=weights[len(pick):]
                        good.write(json.dumps({**item,'segment':'pick','frames':len(pick),'episode_index':n_written-1})+'\n')
                    write_episode(writer,result.frames); counts[t]+=1; n_written+=1
                    if weights is not None:
                        weight_file.write(json.dumps({'episode_index':n_written-1,'weights':weights[:len(result.frames)]})+'\n'); weight_file.flush()
                    if local_writer and result.local_frames: write_episode(local_writer,result.local_frames,True)
                    segment_name='place' if pick is not None else 'pick' if states is not None and t==4 else 'full'
                    good.write(json.dumps({**item,'segment':segment_name,'episode_index':n_written-1})+'\n'); good.flush(); print('accepted',counts,flush=True)
                    if stop_file and Path(stop_file).exists(): stop=True; break
                if stop or sum(counts.values())>=episodes:
                    for _,pending_future in inflight: pending_future.cancel()
                    break
    finally:
        writer.finalize()
        if local_writer: local_writer.finalize()
    if stop_file and Path(stop_file).exists() and sum(counts.values())<episodes:
        raise SystemExit(f'Collection paused after finalizing {sum(counts.values())} episodes')
    if sum(counts.values())<episodes:
        message=f'only {counts} accepted episodes; inspect {failures}'
        if states is None or not n_written: raise RuntimeError(message)
        print(message,flush=True)
    from src.data.coverage import guard_dataset
    guard_dataset(root)
    from src.data.quantiles import update_quantiles
    update_quantiles(root)
    if mode in ('counterfactual','mixed'):
        from src.data.coverage import coverage,read_manifest
        report=coverage(read_manifest(root)); print(json.dumps(report,indent=2))
        # Per-shard coverage is not meaningful (shards are merged later); warn, never discard a finalized shard.
        if not report['passed']: print('WARNING: counterfactual coverage gate not met for this shard',flush=True)
    if correction_cap is not None and n_written<correction_cap:
        raise RuntimeError(f'finalized {n_written}/{correction_cap} correction episodes; inspect {failures}')
    return counts

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--resume',action='store_true'); p.add_argument('--streaming',action='store_true'); p.add_argument('--stop-file',type=Path,help='finalize and pause at the next episode boundary when this file exists'); p.add_argument('--max-localization-error-mm',type=float,default=15.0,help='reject demonstrations whose overhead RGB-D target error exceeds this gate'); p.add_argument('--repo-id',default='local/so101_multitask'); p.add_argument('--episodes',type=int); p.add_argument('--workers',type=int,default=2); p.add_argument('--seed',type=int,default=1000); p.add_argument('--profile',choices=['nominal','full_dr'],default='full_dr'); p.add_argument('--telemetry',choices=STATE_DIMS,default='full_smoothed_force'); p.add_argument('--wrist','--wrist-color-mode',choices=['rgb','grayscale'],default='rgb'); p.add_argument('--corrective-approach-prob',type=float,default=0.); p.add_argument('--jam-recovery-prob',type=float,default=0.,help='demos that touch the brick top off-centre, lift, re-centre and grasp'); p.add_argument('--grasp-affordances',action='store_true'); p.add_argument('--no-modality-augmentation',action='store_true');p.add_argument('--delay-augmentation',type=int,choices=range(5),default=0); p.add_argument('--local-root'); p.add_argument('--max-attempts',type=int,default=20); p.add_argument('--counterfactual-episodes',type=int,default=180); p.add_argument('--contact-root'); p.add_argument('--include-novel-objects',action='store_true'); p.add_argument('--disturbance-prob',type=float,default=.2); from src.sim.hand import DISTURBANCE_KINDS; p.add_argument('--disturbance-kinds',nargs='+',choices=DISTURBANCE_KINDS,default=['nudge','slip','bin_shift']); p.add_argument('--mode',choices=['clearing','focused','counterfactual','mixed'],default='clearing'); p.add_argument('--tasks',type=int,nargs='+',choices=range(5),default=list(range(5)))
    p.add_argument('--cameras',nargs='+',choices=CAMERAS,help='stored policy cameras (default: configs/sim_env.yaml dataset.cameras)')
    p.add_argument('--wrist-size',type=int,help='square stored wrist resolution; 0 keeps 480x640 (default: dataset.wrist_size)')
    p.add_argument('--gripper',choices=['rigid','flex'],help='override gripper.model')
    p.add_argument('--scatter-jitter-mm',type=float,help='override brick.scatter_jitter (mm)')
    p.add_argument('--no-quality-gate',action='store_true',help='log quality metrics but admit every successful demo')
    p.add_argument('--min-quality-score',type=float,default=0.,help='also reject demos below this 0-100 judge score')
    p.add_argument('--phase-mode',choices=['legacy','vla'],default='legacy',help="vla: fixed PICK/PLACE/COMBINED prompts; task 4 = recorded pick, unrecorded scripted inspection, recorded place")
    p.add_argument('--recovery-start-prob',type=float,default=0.,help='vla mode: fraction of skills started from a mid-air pose (re-pick after slips)')
    p.add_argument('--brick-kinds',help='shape mix, e.g. brick_2x2=0.2,brick_2x4=0.2,plate_2x4=0.15,... (default: configs/sim_env.yaml)')
    p.add_argument('--start-states',type=Path,help='failure snapshot JSONL; try each state once and optionally cap accepted episodes with --episodes')
    a=p.parse_args();
    if a.mode=='counterfactual': a.tasks=[2,4] if a.phase_mode=='vla' else [2]
    generate(a.root,a.episodes,a.workers,a.seed,a.profile,a.telemetry,a.wrist,a.repo_id,a.local_root,a.max_attempts,tuple(a.tasks),a.mode,a.disturbance_prob,a.contact_root,a.include_novel_objects,a.counterfactual_episodes,a.corrective_approach_prob,a.grasp_affordances,not a.no_modality_augmentation,a.delay_augmentation,tuple(a.disturbance_kinds),streaming=a.streaming,resume=a.resume,stop_file=a.stop_file,max_localization_error_mm=a.max_localization_error_mm,cameras=a.cameras,wrist_size=a.wrist_size,gripper=a.gripper,scatter_jitter_mm=a.scatter_jitter_mm,quality_gate=not a.no_quality_gate,min_quality_score=a.min_quality_score,phase_mode=a.phase_mode,recovery_start_prob=a.recovery_start_prob,start_states=a.start_states,brick_kinds=dict((k,float(v)) for k,v in (x.split('=') for x in a.brick_kinds.split(','))) if a.brick_kinds else None,jam_recovery_prob=a.jam_recovery_prob)
if __name__=='__main__': main()
