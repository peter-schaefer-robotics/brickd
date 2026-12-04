"""Stage timings, RAPL energy and correct-sort throughput; no fabricated power."""
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path
import time,json,subprocess
import numpy as np
class Profiler:
    def __init__(self,wattmeter: list[str]|None=None):self.samples=defaultdict(list);self.wattmeter=wattmeter;self.start_time=time.perf_counter();self.start_energy=self.energy()
    def energy(self):
        if self.wattmeter:return float(subprocess.check_output(self.wattmeter,text=True).strip())
        for p in Path('/sys/class/powercap').glob('intel-rapl:*'):
            if ':' in p.name.split(':',1)[1]:continue
            try:return int((p/'energy_uj').read_text())/1e6
            except OSError:continue
        return None
    @contextmanager
    def stage(self,name: str,device: str='CPU'):
        t=time.perf_counter()
        try:yield
        finally:self.samples[name,device].append((time.perf_counter()-t)*1000)
    def report(self,correct: int) -> dict:
        elapsed=time.perf_counter()-self.start_time; end=self.energy(); joules=None if end is None or self.start_energy is None or end<self.start_energy else end-self.start_energy
        return {'seconds':elapsed,'correct':correct,'energy_j':joules,'joules_per_correct':joules/correct if joules is not None and correct else None,'correct_per_hour':correct*3600/elapsed,'stages':[{'stage':k[0],'device':k[1],'n':len(v),'median_ms':float(np.median(v)),'p95_ms':float(np.percentile(v,95))} for k,v in self.samples.items()]}

def compare(reports: dict[str,dict],output: Path) -> None:
    output.write_text(json.dumps(reports,indent=2)); rows=['| Mode | Correct | Correct/hour | J/correct |','|---|---:|---:|---:|']
    for name,r in reports.items():rows.append(f"| {name} | {r['correct']} | {r['correct_per_hour']:.1f} | {r['joules_per_correct'] if r['joules_per_correct'] is not None else 'unavailable'} |")
    output.with_suffix('.md').write_text('\n'.join(rows)+'\n')

def benchmark_modes(checkpoint: str,seeds: list[int],device: str='cpu',ir: str|None=None,ov_device: str='GPU',wattmeter: list[str]|None=None) -> dict:
    from src.control.policy import PolicyRunner
    from src.control.run_sim import SimExecutor
    from src.sim.env import SO101Env
    reports={};runner=PolicyRunner(checkpoint,device=device,ir=ir,ov_device=ov_device,self_contained=not bool(ir))
    for mode,horizon in [('continuous_vla',1),('scan_first_event_driven',12)]:
        p=Profiler(wattmeter); correct=0;faults=0;e=SO101Env(held_out=True)
        try:
            for seed in seeds:
                e.reset(seed=seed,options={'task':-1});runner.rng.manual_seed(seed);result=SimExecutor(e,'smolvla_multitask',runner,profiler=p,inference_horizon=horizon).run(max_cycles=28);correct+=sum(r['correct'] for r in result['sorts']);faults+=bool(result['fault'])
        finally:e.close()
        reports[mode]={**p.report(correct),'faults':faults,'action_horizon':horizon,'seeds':seeds}
    return reports

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint');p.add_argument('--seeds',type=int,nargs='+',default=[91000]);p.add_argument('--device',default='cpu');p.add_argument('--ir');p.add_argument('--ov-device',default='GPU');p.add_argument('--wattmeter-command',nargs='+',help='command returning cumulative joules, not watts');p.add_argument('--output',default='profile.json');p.add_argument('--compare-backbones',nargs='+');a=p.parse_args();
    if a.compare_backbones:
        from src.eval.compare_backbones import compare_backbones
        compare_backbones(a.compare_backbones,a.seeds,Path(a.output),a.device);raise SystemExit(0)
    if not a.checkpoint:p.error('--checkpoint required')
    compare(benchmark_modes(a.checkpoint,a.seeds,a.device,a.ir,a.ov_device,a.wattmeter_command),Path(a.output))
