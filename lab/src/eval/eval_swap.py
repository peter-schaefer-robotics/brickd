"""Independent target selection on identical resets; strict per-cell and swap gates."""
import argparse,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.common import target_prompt
from src.sim.hand import HAND_KINDS,EVAL_KINDS

DEFAULT_LIMIT=360  # policy ticks (12 s); the teacher's p95 episode is ~6.5 s


def evaluate(seeds: list[int],checkpoint: str|None=None,count: int=6,profile: str='nominal',device: str='cpu',limit: int=DEFAULT_LIMIT,*,flow_steps: int|None=None,wrist: str='rgb',gripper: str|None=None,inference_horizon: int=20,ir: str|None=None,device_map: str|None=None,adaptive_budget: bool=False,ov_device: str='GPU',ir_variants: str|None=None,disturbance: str|None=None,calibration_offset_mm: float=0.,semantic_monitor: bool=False,video_dir: str|None=None) -> dict:
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    from src.control.run_sim import SimExecutor
    from src.control.fsm import Decision,Phase
    from src.control.policy import PolicyRunner
    from src.sim.geometry import exposed
    e=SO101Env(dr_profile=profile,held_out=True,wrist_color_mode=wrist,gripper_model=gripper); runner=PolicyRunner(checkpoint,device=device,seed=42,self_contained=not bool(ir),ir=ir,device_map=device_map,flow_steps=flow_steps,ov_device=ov_device,ir_variants=ir_variants) if checkpoint else None; rows=[]
    if video_dir and not checkpoint:raise ValueError("use preview_disturbance for teacher video")
    if not 0<=calibration_offset_mm<=30:raise ValueError('calibration offset must be 0..30 mm')
    if calibration_offset_mm:
        original=e.camera_calibration
        def biased(name='top'):
            K,T=original(name)
            if name=='top':T[:3,3]+=np.array([calibration_offset_mm/1000,0.,0.])
            return K,T
        e.camera_calibration=biased
    try:
        for seed in seeds:
            for i in range(count):
                from src.eval.benchmark import energy_counter,energy_delta
                start=time.perf_counter();power=energy_counter();obs,_=e.reset(seed=seed,options={'task':2,'brick_count':count,'include_hand':disturbance in HAND_KINDS}); b=e.rnd.bricks[i]; from src.eval.perturbations import ExternalDisturbance
                perturb=ExternalDisturbance(e,b.name,disturbance) if disturbance else None
                video=None
                if video_dir:
                    import cv2
                    Path(video_dir).mkdir(parents=True,exist_ok=True)
                    video=cv2.VideoWriter(str(Path(video_dir)/f'{seed}_{b.name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,960))
                    if not video.isOpened():raise RuntimeError('video encoder unavailable')
                from src.data.quality import SimTraceRecorder
                tracer=SimTraceRecorder(e,b.name,'bin_good')
                def on_tick():
                    tracer.capture(e.target)
                    if perturb:perturb.tick()
                    if video is not None:
                        from src.eval.preview_disturbance import write_frame
                        raw=e.observe();row=ex.prepare_policy(raw);write_frame(video,raw,row,f'{disturbance or "clean"} | tick {e.frame}')
                ex=SimExecutor(e,'smolvla_multitask' if runner else 'classical_ik',runner,sort_limit=limit,adaptive_budget=adaptive_budget,semantic_monitor=semantic_monitor,on_policy_tick=on_tick,inference_horizon=inference_horizon); graph=ex.scan(); target=next((k for k,n in graph['nodes'].items() if n['source_id']==b.name and not n['missed']),None)
                # Tracking can expire the selected node while the arm occludes it.
                target_xy=np.asarray(graph['nodes'][target]['pos_3d'][:2]).tolist() if target is not None else None
                if runner:
                    runner.rng.manual_seed(seed); candidates={k:n['pos_3d'] for k,n in graph['nodes'].items() if not n['missed'] and not n.get('in_bin')}; ok=bool(target in candidates and ex.execute(Decision(Phase.SORT,target_prompt(2,target,candidates),target,'bin_good'),graph)); reason=ex.guard.fault
                else:
                    # Trace through the teacher's own hook: an on_step callback would force per-tick rendering.
                    teacher=Teacher(e,on_step=(lambda obs:perturb.tick()) if perturb else None); teacher.watchdog=ex.guard; teacher.external_tracer=tracer;
                    from src.control.safety_watchdog import SafetyFault
                    try:result=teacher.run(obs,record=False,task=2,brick=b); ok=result.success; reason=result.reason
                    except SafetyFault as exc:ok=False;reason=str(exc)
                if video is not None:video.release()
                if perturb:perturb.close()
                wrong=[other.name for other in e.rnd.bricks if other.name!=b.name and any(e.settled_in_bin(other.name,d) for d in e.rnd.bins)]
                success=bool(ok and e.settled_in_bin(b.name,'bin_good') and not wrong and not ex.guard.fault and (perturb is None or perturb.valid))
                from src.data.quality import judge,summary,config_from
                quality=summary(judge(tracer.trace(),config_from(e.cfg.get('quality')),success=success)) if tracer.rows['q'] else {}
                rows.append({'time_to_success_s':e.frame/e.fps if success else None,**quality,'seed':seed,'brick':b.name,'slot':e.rnd.scatter_slots[b.name],'target_xy':target_xy,'success':success,'wrong':wrong,'fault':ex.guard.fault,'reason':reason,'steps':e.frame,'wall_seconds':time.perf_counter()-start,'rapl_package_joules':energy_delta(power),'latencies_ms':[v*1000 for v in ex.policy_latencies],'vla_actions':ex.vla_actions,'brick_size':np.asarray(b.size).tolist(),'bin_side':'left' if e.bin_position('bin_good')[1]>0 else 'right','bin_kind':e.rnd.bin_specs['bin_good']['kind'],'backbone':runner.kind if runner else 'classical_ik','disturbance':None,'calibration_offset_mm':calibration_offset_mm,'ik_fallback_actions':0,**(perturb.report() if perturb else {})}); print(json.dumps(rows[-1]),flush=True)
    finally:e.close()
    return summarize(rows,oracle=not checkpoint,count=count)

def summarize(rows: list[dict],oracle: bool=False,count: int=6) -> dict:
    cells=defaultdict(list); scenes=defaultdict(list)
    for r in rows:cells[r['slot']].append(r['success']);scenes[r['seed']].append(r)
    rates={str(i):float(np.mean(cells[i])) if cells[i] else 0. for i in range(6)}; wrong=sum(bool(r['wrong']) for r in rows); faults=sum(bool(r['fault']) for r in rows)
    pairs=[]
    for seed,scene in scenes.items():
        for a,b in zip(scene[::2],scene[1::2]):pairs.append(bool(a['success'] and b['success']))
    if oracle:
        # Teacher sanity gate; thresholds in configs/sim_env.yaml `oracle_gate` (the varied layouts are harder:
        # +-15 mm jitter, full 2x4 yaw, tight neighbours).
        from src.common import config
        g=config().get('oracle_gate',{'min_cell':.9,'min_mean':.9,'max_fault_rate':0.})
        passed=(len(scenes)>=10 and all(len(cells[i])>=10 and rates[str(i)]>=g['min_cell'] for i in range(6))
                and float(np.mean([r['success'] for r in rows]))>=g['min_mean'] and not wrong
                and faults<=g['max_fault_rate']*len(rows))
    else:passed=len(pairs)>=6 and sum(pairs)/len(pairs)>=4/6 and all(any(r['success'] and r['slot']//2==i for r in rows) for i in range(3)) and not wrong and not faults
    times=[r['time_to_success_s'] for r in rows if r.get('time_to_success_s') is not None]
    scores=[r['quality_score'] for r in rows if r.get('quality_score') is not None]
    def mean(key):
        values=[r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(values)) if values else None
    speed={'success_rate':float(np.mean([r['success'] for r in rows])) if rows else 0.,
           'median_time_to_success_s':float(np.median(times)) if times else None,
           'mean_quality_score':float(np.mean(scores)) if scores else None,
           'mean_decisiveness':mean('q_decisiveness'),'mean_dead_hold_s':mean('q_dead_hold_s'),
           'mean_idle_fraction':mean('q_idle_fraction'),'mean_oscillation_s':mean('q_oscillation_s')}
    return {'passed':passed,**speed,'cell_success':rates,'cell_counts':{str(i):len(cells[i]) for i in range(6)},'pairs_success':sum(pairs),'pairs_total':len(pairs),'wrong':wrong,'faults':faults,'click_gate':count==4 and len(scenes)==1 and sum(r['success'] for r in rows)>=3 and not wrong and not faults,'rows':rows}

def evaluate_parallel(seeds, workers, **options):
    """Evaluate different seeds in independent MuJoCo and policy processes."""
    if workers < 1:
        raise ValueError('workers must be positive')
    if workers == 1 or len(seeds) <= 1:
        return evaluate(seeds, **options)
    if len(set(seeds)) != len(seeds):
        raise ValueError('parallel evaluation requires distinct seeds')
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    workers = min(workers, len(seeds))
    groups = [seeds[i * len(seeds) // workers:(i + 1) * len(seeds) // workers]
              for i in range(workers)]
    # CUDA and EGL state must be initialized in the worker that uses it.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        reports = list(pool.map(partial(evaluate, **options), groups))
    rows = [row for report in reports for row in report['rows']]
    return summarize(rows, oracle=not options.get('checkpoint'), count=options.get('count',6))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=list(range(91000,91010)));p.add_argument('--checkpoint');p.add_argument('--count',type=int,default=6);p.add_argument('--limit',type=int,default=DEFAULT_LIMIT,help=f'policy tick budget; clean click gate requires {DEFAULT_LIMIT}');p.add_argument('--profile',default='nominal',choices=['nominal','full_dr']);p.add_argument('--device',default='cpu');p.add_argument('--output',default='swap.json');p.add_argument('--click-gate',action='store_true');p.add_argument('--flow-steps',type=int,choices=[1,3,5,10]);p.add_argument('--wrist-color-mode',choices=['rgb','grayscale'],default='rgb');p.add_argument('--gripper',choices=['rigid','flex']);p.add_argument('--inference-horizon',type=int,default=20,help='actions executed per chunk');p.add_argument('--ir');p.add_argument('--ir-variants');p.add_argument('--device-map');p.add_argument('--ov-device',default='GPU');p.add_argument('--adaptive-budget',action='store_true');p.add_argument('--disturbance',choices=EVAL_KINDS);p.add_argument('--calibration-offset-mm',type=float,default=0.);p.add_argument('--semantic-monitor',action='store_true');p.add_argument('--video-dir');p.add_argument('--workers',type=int,default=1,help='parallel independent seed groups');a=p.parse_args();
    if a.workers<1:p.error('--workers must be positive')
    if a.click_gate and (a.limit!=DEFAULT_LIMIT or a.disturbance):p.error(f'click gate requires clean {DEFAULT_LIMIT}-tick evaluation')
    report=evaluate_parallel(a.seeds,a.workers,checkpoint=a.checkpoint,count=a.count,profile=a.profile,device=a.device,limit=a.limit,flow_steps=a.flow_steps,wrist=a.wrist_color_mode,ir=a.ir,device_map=a.device_map,adaptive_budget=a.adaptive_budget,ov_device=a.ov_device,ir_variants=a.ir_variants,disturbance=a.disturbance,calibration_offset_mm=a.calibration_offset_mm,semantic_monitor=a.semantic_monitor,video_dir=a.video_dir,gripper=a.gripper,inference_horizon=a.inference_horizon);Path(a.output).write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'});raise SystemExit(0 if report['click_gate' if a.click_gate else 'passed'] else 1)
if __name__=='__main__':main()
