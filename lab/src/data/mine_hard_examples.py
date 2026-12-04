"""Capture real simulation failure states and attempt verified oracle recoveries."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from src.data.generate_dataset import make_writer,write_episode
from src.data.validate_dataset import validate_frames
from src.common import config,target_prompt

def snapshot(env) -> dict:
    import mujoco as mj
    kind=mj.mjtState.mjSTATE_INTEGRATION; state=np.empty(mj.mj_stateSize(env.model,kind));mj.mj_getState(env.model,env.data,state,kind)
    t=env.telemetry
    return {'state':state,'frame':env.frame,'start_time':env.start_time,'target':env.target.copy(),'applied':env.applied.copy(),'commands':np.array(env.commands),'ema':np.array(t.ema),'queue':np.array(t.queue),'full_state':env.full_state.copy(),'rng':json.dumps(env.rnd.r.bit_generator.state),'telemetry_rng':json.dumps(t.rng.bit_generator.state)}

def restore(env,snap: dict) -> None:
    import mujoco as mj
    from collections import deque
    kind=mj.mjtState.mjSTATE_INTEGRATION; mj.mj_setState(env.model,env.data,np.asarray(snap['state']),kind);mj.mj_forward(env.model,env.data)
    env.frame=int(snap['frame']);env.start_time=float(snap['start_time']);env.target=np.array(snap['target']);env.applied=np.array(snap['applied']);env.commands=deque(np.array(snap['commands']),maxlen=env.commands.maxlen);env.telemetry.ema=np.array(snap['ema']);env.telemetry.queue=deque(np.array(snap['queue']),maxlen=env.telemetry.queue.maxlen);env.full_state=np.array(snap['full_state']);env.state=env.full_state[:len(env.state)];env.rnd.r.bit_generator.state=json.loads(str(snap['rng']));env.telemetry.rng.bit_generator.state=json.loads(str(snap['telemetry_rng']))

def mine(root: Path,checkpoint: str,seeds: list[int],profile: str='full_dr',device: str='cpu',count: int=6,sim_delay_steps: int=0,wrist: str='grayscale',max_delayed_states: int=2) -> dict:
    from src.sim.env import SO101Env
    from src.control.run_sim import SimExecutor
    from src.control.policy import PolicyRunner
    from src.control.fsm import Decision,Phase
    from src.sim.ik_teacher import Teacher
    from src.sim.geometry import safe_on_table,exposed,unsorted
    from src.control.safety_watchdog import SafetyFault
    if not 0<=sim_delay_steps<=6 or max_delayed_states<1:raise ValueError('invalid delay mining settings')
    root=Path(root);snapdir=root.parent/(root.name+'_failure_states');snapdir.mkdir(parents=True,exist_ok=False);writer=make_writer(root,'local/'+root.name,25);runner=PolicyRunner(checkpoint,device=device,self_contained=True);e=SO101Env(dr_profile=profile,held_out=True,wrist_color_mode=wrist);report=[]
    try:
        for seed in seeds:
            for i in range(count):
                e.reset(seed=seed,options={'task':2,'brick_count':count});brick=e.rnd.bricks[i]; delayed=[]
                def on_delay(obs,committed,k):
                    # Snapshot the true state at execution time, not an earlier oracle trajectory.
                    from src.data.generate_dataset import encode_frame
                    delayed.append((snapshot(e),encode_frame(obs),committed.copy(),k))
                    if len(delayed)>max_delayed_states:delayed.pop(0)
                ex=SimExecutor(e,'smolvla_multitask',runner,sort_limit=240,sim_delay_steps=sim_delay_steps,on_delayed_state=on_delay if sim_delay_steps else None);g=ex.scan();nodes={k:n for k,n in g['nodes'].items() if not n['missed'] and not n.get('in_bin')};target=next((k for k,n in nodes.items() if n['source_id']==brick.name),None);runner.rng.manual_seed(seed)
                ok=target is not None and ex.execute(Decision(Phase.SORT,target_prompt(2,target,{k:n['pos_3d'] for k,n in nodes.items()}),target,'bin_good'),g)
                wrong=any(e.settled_in_bin(b.name,d) for b in e.rnd.bricks if b.name!=brick.name for d in e.rnd.bins)
                student_final=snapshot(e)
                if sim_delay_steps:
                    from src.data.generate_dataset import decode_frame
                    # Query synchronous teacher from the saved execution-time configurations.
                    # The stale observation is retained separately; the v3 shard stays aligned.
                    for j,(snap,stale,prefix,k) in enumerate(delayed):
                        file=snapdir/f'{seed}_{brick.name}_delay{j}.npz';np.savez_compressed(file,**snap,committed_actions=prefix,delay_steps=k,**{f'stale_{name}':value for name,value in stale.items()})
                        e.reset(seed=seed,options={'task':2,'brick_count':count});restore(e,snap);b=e.rnd.bricks[i];teacher=Teacher(e);rec=SimExecutor(e);teacher.watchdog=rec.guard
                        r={'seed':seed,'brick':b.name,'snapshot':str(file),'delay_steps':k,'recovered':False,'student_success':bool(ok),'kind':'delayed'}
                        if safe_on_table(e,b) and not teacher.contacts(b.name) and b.name in {v.name for v in exposed(e,unsorted(e))}:
                            try:
                                result=teacher.run(e.observe(),task=2,brick=b);r['reason']=result.reason
                                if result.success:
                                    validate_frames(result.frames,25,config()['height'],config()['width'],wrist);write_episode(writer,result.frames);r['recovered']=True
                            except (SafetyFault,ValueError) as exc:r['reason']=str(exc)
                        else:r['reason']='execution-time target not accessible'
                        report.append(r);(snapdir/'report.json').write_text(json.dumps(report,indent=2))
                    # Restore the actual final student state before conventional failure mining.
                    e.reset(seed=seed,options={'task':2,'brick_count':count});restore(e,student_final);brick=e.rnd.bricks[i]
                if ok and not wrong and not ex.guard.fault:continue
                snap=snapshot(e); file=snapdir/f'{seed}_{brick.name}.npz';np.savez_compressed(file,**snap);row={'seed':seed,'brick':brick.name,'snapshot':str(file),'fault':ex.guard.fault,'wrong':wrong,'recovered':False}
                # Preserve actual failed state. Unsafe or inaccessible configurations are retained
                # as diagnostic snapshots, not fabricated successful recovery trajectories.
                obs,_=e.reset(seed=seed,options={'task':2,'brick_count':count});restore(e,snap);brick=e.rnd.bricks[i];teacher=Teacher(e); recovery_executor=SimExecutor(e);teacher.watchdog=recovery_executor.guard
                if safe_on_table(e,brick) and brick.name in {b.name for b in exposed(e,unsorted(e))} and not teacher.contacts(brick.name) and not wrong:
                    try:
                        result=teacher.run(e.observe(),task=2,brick=brick);row['reason']=result.reason
                        if result.success:
                            c=config();validate_frames(result.frames,25,c['height'],c['width'],wrist);write_episode(writer,result.frames);row['recovered']=True
                    except (SafetyFault,ValueError) as exc:row['reason']=str(exc)
                else:row['reason']='unsafe or target not accessible; manual reset required'
                report.append(row);(snapdir/'report.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
    finally:writer.finalize();e.close()
    return {'failures':len(report),'recoveries':sum(r['recovered'] for r in report),'rows':report}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--seeds',type=int,nargs='+',required=True);p.add_argument('--device',default='cpu');p.add_argument('--profile',default='full_dr');p.add_argument('--sim-delay-steps',type=int,choices=range(7),default=0);p.add_argument('--wrist-color-mode',choices=['rgb','grayscale'],default='grayscale');p.add_argument('--max-delayed-states',type=int,default=2);a=p.parse_args();print(mine(Path(a.root),a.checkpoint,a.seeds,a.profile,a.device,sim_delay_steps=a.sim_delay_steps,wrist=a.wrist_color_mode,max_delayed_states=a.max_delayed_states))
if __name__=='__main__':main()
