"""Simulation-only controlled conflicts between language, marker and goal state."""
from dataclasses import dataclass
from pathlib import Path
import argparse,json
import numpy as np
from src.common import target_prompt
CONDITIONS=(('A','A','A'),('B','B','B'),('A','B','B'),('A','A','B'),('A','B','A'),('A',None,'A'))

@dataclass
class CausalCondition:
    visual: dict|None
    numeric: dict
    def prepare(self,conditioning,raw: dict) -> dict:
        out=conditioning.prepare(raw);view=conditioning.view
        image=view.render(raw['observation.images.top'],raw['top_depth'],raw['top_K'],raw['top_T']);out['observation.images.top']=view.annotate(image,self.visual,conditioning.bin_node,conditioning.target_bin_id)
        yaw=float(self.numeric['yaw']);out['observation.state'][-7:-3]=[*self.numeric['pos_3d'],(yaw+np.pi/2)%np.pi-np.pi/2];return out

def summarize(rows: list[dict]) -> list[dict]:
    report=[]
    for c in CONDITIONS:
        label='/'.join(x or 'None' for x in c);r=[x for x in rows if x['condition']==label];n=len(r)
        report.append({'condition':label,'trials':n,**{k:sum(x['outcome']==k for x in r)/n if n else None for k in ('A','B','both','other','none','fault')}})
    return report

def evaluate(checkpoint: str,seeds: list[int],device: str='cpu',count: int=4,wrist: str='rgb') -> dict:
    from src.control.policy import PolicyRunner
    from src.control.run_sim import SimExecutor
    from src.control.fsm import Phase,Decision
    from src.sim.env import SO101Env
    e=SO101Env(dr_profile='nominal',held_out=True,wrist_color_mode=wrist);runner=PolicyRunner(checkpoint,device=device,self_contained=True);rows=[]
    try:
        for seed in seeds:
            for condition in CONDITIONS:
                e.reset(seed=seed,options={'task':2,'brick_count':count});ex=SimExecutor(e,'smolvla_multitask',runner,sort_limit=240);g=ex.scan();nodes={k:n for k,n in g['nodes'].items() if not n['missed'] and not n.get('in_bin')};physical=sorted(e.rnd.bricks,key=lambda b:e.rnd.scatter_slots[b.name]);ids={letter:next((k for k,n in nodes.items() if n['source_id']==b.name),None) for letter,b in zip(('A','B'),(physical[0],physical[-1]))};label='/'.join(v or 'None' for v in condition)
                if None in ids.values():rows.append({'seed':seed,'condition':label,'outcome':'none','reason':'target not observed'});continue
                lang,vis,num=condition;target=ids[lang];ex.causal=CausalCondition(nodes[ids[vis]] if vis else None,nodes[ids[num]]);runner.rng.manual_seed(seed);prompt=target_prompt(2,target,{k:n['pos_3d'] for k,n in nodes.items()});ex.execute(Decision(Phase.SORT,prompt,target,'bin_good'),g)
                placed=[b.name for b in e.rnd.bricks if any(e.settled_in_bin(b.name,d) for d in e.rnd.bins)];a,b=physical[0].name,physical[-1].name
                outcome='fault' if ex.guard.fault else 'other' if any(x not in (a,b) for x in placed) else 'both' if a in placed and b in placed else 'A' if a in placed else 'B' if b in placed else 'none'
                rows.append({'seed':seed,'condition':label,'outcome':outcome,'placed':placed,'fault':ex.guard.fault,'ticks':e.frame});print(rows[-1],flush=True)
    finally:e.close()
    return {'matrix':summarize(rows),'rows':rows}

def write(report: dict,path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)); lines=['| Language/visual/state | N | A | B | Both | Other | None | Fault |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['matrix']:lines.append('| '+' | '.join(str(r[k]) if k in ('condition','trials') else '—' if r[k] is None else f'{r[k]:.1%}' for k in ('condition','trials','A','B','both','other','none','fault'))+' |')
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True);p.add_argument('--seeds',type=int,nargs='+',default=[91005,91006]);p.add_argument('--device',default='cpu');p.add_argument('--wrist-color-mode',choices=['rgb','grayscale'],default='rgb');p.add_argument('--output',default='causal.json');a=p.parse_args();write(evaluate(a.checkpoint,a.seeds,a.device,wrist=a.wrist_color_mode),Path(a.output))
