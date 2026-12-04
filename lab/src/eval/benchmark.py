"""Held-out evaluation with identical seeds, contact verification and measured time/energy."""
import argparse,json,time
from pathlib import Path
from statistics import mean
import numpy as np
from src.common import config,TASKS,target_prompt,task_index,destination_for
from src.sim.geometry import exposed,clearance,unsorted,safe_on_table

def energy_counter():
    files=sorted(Path('/sys/class/powercap').glob('intel-rapl:*/energy_uj'))
    if not files: return None
    try: return [(p,int(p.read_text()),int((p.parent/'max_energy_range_uj').read_text())) for p in files]
    except (OSError,ValueError): return None

def energy_delta(before):
    if before is None:return None
    try: return sum((int(p.read_text())-v)%maxv for p,v,maxv in before)/1e6
    except (OSError,ValueError): return None

def scan(env,graph,fusion):
    from src.perception.detector import GTDetector
    rgb,depth,seg,K,T=env.camera('top'); ds=GTDetector(env.model).detect(seg); result=graph.update(ds,depth,K,T); scores={}
    for k,node in result['nodes'].items():
        if not node['missed']: scores[k]=fusion.update(k,node,rgb,node['mask'])[0]
    return result,scores

def evaluate(mode,seeds,telemetry,wrist,profile,checkpoint=None,ir=None,ov_device='GPU',tasks=range(5),max_frames=600):
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher,IK
    from src.control.policy import PolicyRunner
    from src.perception.scene_graph import SceneGraph
    from src.perception.anomaly import AnomalyFusion,MarkerBaseline
    from src.control.fsm import ScanFSM
    from src.control.safety_watchdog import Watchdog,SafetyFault
    from src.control.robot_interface import SimRobot
    e=SO101Env(dr_profile=profile,telemetry_mode=telemetry,wrist_color_mode=wrist,held_out=True); rows=[]; runner=PolicyRunner(checkpoint,ir=ir,ov_device=ov_device) if mode!='classical_ik' else None
    try:
        for seed in seeds:
            for task in tasks:
                obs,_=e.reset(seed=seed,options={'task':task}); start=time.perf_counter(); power=energy_counter(); lat=[]; graph=SceneGraph(); fusion=AnomalyFusion(MarkerBaseline()); fsm=ScanFSM(); result=None
                for _ in range(3): result,_=scan(e,graph,fusion)
                fsm.scanned=True; decision=fsm.next(result); teacher=Teacher(e); success=False; reason=''; chosen=teacher.choose(task) if task else None; brick=chosen or e.rnd.bricks[0]; prompt=target_prompt(task,brick.name,{b.name:e.brick_position(b.name) for b in exposed(e,unsorted(e))}) if chosen else TASKS[task]
                if task and chosen is None:
                    reason='no eligible target for focused task'
                elif mode=='classical_ik':
                    roll=teacher.run(obs,record=False); success=roll.success; reason=roll.reason
                else:
                    from src.control.run_sim import SimExecutor
                    from src.control.fsm import Decision,Phase
                    executor=SimExecutor(e,mode,runner); live=executor.scan()
                    if task==0: forced=Decision(Phase.SCAN,TASKS[0],None,None)
                    else:
                        # Focused benchmark specifies the requested skill; target must still be observed.
                        candidates={k:n for k,n in live['nodes'].items() if not n['missed'] and not n.get('in_bin')}
                        match=min(candidates,key=lambda k:np.linalg.norm(candidates[k]['pos_3d']-e.brick_position(brick.name)),default=None)
                        dest=destination_for(brick,e.rnd.bins) if task in (2,3) else None
                        if match is None or np.linalg.norm(candidates[match]['pos_3d']-e.brick_position(brick.name))>.045:
                            reason='focused target not observed'; forced=None
                        else: forced=Decision({1:Phase.SINGULATE,2:Phase.SORT,3:Phase.SORT,4:Phase.INSPECT}[task],prompt,match,dest)
                    if forced is not None:
                        success=executor.execute(forced,live); lat=executor.policy_latencies; reason=executor.guard.fault or 'measured policy outcome'
                joules=energy_delta(power); row={'seed':seed,'task':prompt,'mode':mode,'success':bool(success),'reason':reason,'scan_decision':decision.phase.value,'sim_seconds':e.frame/e.fps,'wall_seconds':time.perf_counter()-start,'mean_policy_latency_ms':mean(lat)*1000 if lat else None,'rapl_package_joules':joules}; rows.append(row); print(json.dumps(row),flush=True)
    finally:e.close()
    correct_sorts=sum(r['success'] and task_index(r['task'])>=2 for r in rows); energies=[r['rapl_package_joules'] for r in rows]; summary={'success_rate':mean(r['success'] for r in rows),'correct_sorts':correct_sorts,'mean_cycle_seconds':mean(r['sim_seconds'] for r in rows),'joules_per_correct_sort':sum(energies)/correct_sorts if correct_sorts and all(x is not None for x in energies) else None}; return {'summary':summary,'episodes':rows}
def evaluate_clearing(mode,seeds,telemetry,wrist,profile,checkpoint=None,ir=None,ov_device='GPU'):
    """Closed-loop table-level benchmark using the same seeds and the live scene graph."""
    from src.sim.env import SO101Env
    from src.control.run_sim import SimExecutor
    from src.control.policy import PolicyRunner
    e=SO101Env(dr_profile=profile,telemetry_mode=telemetry,wrist_color_mode=wrist,held_out=True)
    runner=PolicyRunner(checkpoint,ir=ir,ov_device=ov_device) if mode!='classical_ik' else None
    rows=[]
    try:
        for seed in seeds:
            _,info=e.reset(seed=seed,options={'task':-1}); start=time.perf_counter(); power=energy_counter()
            result=SimExecutor(e,mode,runner).run(max_cycles=28)
            n=len(result['sorts']); correct=sum(b['correct'] for b in result['sorts']); row={'seed':seed,'scenario':info['scenario'],'mode':mode,'initial_bricks':n,'correct_sorts':correct,'success':correct==n and not result['fault'],'sim_seconds':e.frame/e.fps,'wall_seconds':time.perf_counter()-start,'rapl_package_joules':energy_delta(power),**result}; rows.append(row)
    finally:e.close()
    correct=sum(r['correct_sorts'] for r in rows); energies=[r['rapl_package_joules'] for r in rows]
    return {'summary':{'table_success_rate':mean(r['success'] for r in rows),'brick_sort_accuracy':correct/sum(r['initial_bricks'] for r in rows),'correct_sorts':correct,'mean_cycle_seconds':mean(r['sim_seconds'] for r in rows),'joules_per_correct_sort':sum(energies)/correct if correct and all(v is not None for v in energies) else None},'episodes':rows}

if __name__=='__main__':
    c=config('ablations.yaml'); p=argparse.ArgumentParser(description=__doc__); p.add_argument('--controller-mode',choices=c['controller_mode'],default='classical_ik'); p.add_argument('--telemetry-mode',choices=c['telemetry_mode'],default='full_smoothed_force'); p.add_argument('--wrist-color-mode',choices=c['wrist_color_mode'],default='grayscale'); p.add_argument('--dr-profile',choices=c['dr_profile'],default='full_dr'); p.add_argument('--seeds',type=int,nargs='+',default=c['held_out_seeds']); p.add_argument('--tasks',type=int,nargs='+',default=list(range(5))); p.add_argument('--table-clearing',action='store_true'); p.add_argument('--swap-gate',action='store_true'); p.add_argument('--brick-count',type=int,default=6); p.add_argument('--checkpoint'); p.add_argument('--ir'); p.add_argument('--ov-device',default='GPU'); p.add_argument('--output',default='benchmark.json'); p.add_argument('--compare-backbones',nargs='+'); p.add_argument('--device',default='cpu'); a=p.parse_args();
    if a.compare_backbones:
        from src.eval.compare_backbones import compare_backbones
        compare_backbones(a.compare_backbones,a.seeds,Path(a.output),a.device,a.wrist_color_mode);raise SystemExit(0)
    if a.controller_mode!='classical_ik' and not a.checkpoint:p.error('--checkpoint required')
    if a.swap_gate:
        from src.eval.eval_swap import evaluate as swap_evaluate
        report=swap_evaluate(a.seeds,a.checkpoint,a.brick_count,a.dr_profile);Path(a.output).write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'});raise SystemExit(0 if report['passed'] else 1)
    report=evaluate_clearing(a.controller_mode,a.seeds,a.telemetry_mode,a.wrist_color_mode,a.dr_profile,a.checkpoint,a.ir,a.ov_device) if a.table_clearing else evaluate(a.controller_mode,a.seeds,a.telemetry_mode,a.wrist_color_mode,a.dr_profile,a.checkpoint,a.ir,a.ov_device,a.tasks); Path(a.output).write_text(json.dumps(report,indent=2)); print(report['summary'])
