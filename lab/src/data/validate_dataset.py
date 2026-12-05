"""Check schema and actual decoded samples; generation filters failures before persistence."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from src.common import CAMERAS,TASKS,task_index
LOW=np.array([-1.91986,-1.74533,-1.69,-1.65806,-2.74385,-.17453]); HIGH=np.array([1.91986,1.74533,1.69,1.65806,2.84121,1.74533])
def validate_frames(rows,dim,h,w,wrist='grayscale',*,cameras=CAMERAS,wrist_size=None):
    from src.data.generate_dataset import decode_frame
    if not rows: raise ValueError('empty episode')
    task=rows[0]['task']
    for encoded in rows:
        row=decode_frame(encoded); state=row['observation.state']; action=row['action']
        if state.shape!=(dim,) or state.dtype!=np.float32 or not np.isfinite(state).all(): raise ValueError('invalid state')
        if action.shape!=(6,) or action.dtype!=np.float32 or not np.isfinite(action).all() or np.any(action<LOW-.001) or np.any(action>HIGH+.001): raise ValueError('invalid action')
        if row['task']!=task: raise ValueError('invalid task')
        task_index(task)
        for k in cameras:
            im=row['observation.images.'+k]
            expected=(256,256,3) if k=='top' else ((wrist_size,wrist_size,3) if k in ('wrist','inspect') and wrist_size else (h,w,3))
            if im.shape!=expected or im.dtype!=np.uint8: raise ValueError('invalid camera')
            if k=='wrist' and wrist=='grayscale' and not (np.array_equal(im[...,0],im[...,1]) and np.array_equal(im[...,1],im[...,2])): raise ValueError('wrist not grayscale')

def validate(root,local=False):
    import pyarrow.parquet as pq
    root=Path(root); info=json.loads((root/'meta/info.json').read_text()); f=info['features']; dim=f['observation.state']['shape'][0]
    if info['fps']!=30 or dim not in (13,19,25) or f['action']['shape']!=[6] or info['codebase_version']!='v3.0': raise ValueError('incorrect v3 schema')
    cams=('wrist',) if local else tuple(k for k in CAMERAS if 'observation.images.'+k in f)
    if not local and 'top' not in cams: raise ValueError('camera schema mismatch: top view missing')
    for k in cams:
        shape=f['observation.images.'+k]['shape']
        ok=shape==[3,256,256] if k=='top' else (shape==[3,480,640] or (k in ('wrist','inspect') and shape[0]==3 and shape[1]==shape[2]))
        if not ok: raise ValueError('camera schema mismatch')
    data=sorted((root/'data').rglob('*.parquet')); n=0; prev={}; tasks=Counter()
    for path in data:
        for batch in pq.ParquetFile(path).iter_batches(columns=['observation.state','action','episode_index','timestamp','task_index']):
            d=batch.to_pydict(); states=np.asarray(d['observation.state']); actions=np.asarray(d['action']);
            if states.shape!=(len(states),dim) or actions.shape!=(len(states),6) or not np.isfinite(states).all() or not np.isfinite(actions).all() or np.any(actions<LOW-.001) or np.any(actions>HIGH+.001): raise ValueError(f'bad numeric data {path}')
            for e,t,task in zip(d['episode_index'],d['timestamp'],d['task_index']):
                if e in prev and abs(t-prev[e]-1/30)>1e-4: raise ValueError('timestamp discontinuity')
                if e not in prev: tasks[task]+=1
                prev[e]=t; n+=1
    if not n or n!=info['total_frames'] or len(prev)!=info['total_episodes']: raise ValueError('metadata count mismatch')
    if not all(list((root/'videos'/('observation.images.'+k)).rglob('*.mp4')) for k in cams): raise ValueError('missing video')
    # A spatial selector creates multiple task strings per skill. Aggregate by base skill.
    task_file=root/'meta/tasks.parquet'; skill_counts=Counter()
    if task_file.exists():
        table=pq.read_table(task_file).to_pandas()
        for label,row in table.iterrows():
            prompt=row.get('task',label); idx=int(row['task_index']); skill_counts[task_index(str(prompt))]+=tasks[idx]
        if not local and len(skill_counts)==5 and max(skill_counts.values())-min(skill_counts.values())>1: raise ValueError('unbalanced skill episodes')
    return {'frames':n,'episodes':len(prev),'task_episode_counts':dict(tasks),'state_dim':dim,'skill_episode_counts':dict(skill_counts)}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--local',action='store_true'); p.add_argument('--quantiles',action='store_true'); p.add_argument('--coverage',action='store_true'); p.add_argument('--heldout-report'); a=p.parse_args(); report=validate(a.root,a.local)
    if a.quantiles:
        from src.data.quantiles import update_quantiles
        stats=update_quantiles(Path(a.root)); report['quantiles']={k:{q:stats[k][q] for q in ('q01','q99')} for k in ('observation.state','action')}
    if a.coverage:
        from src.data.coverage import coverage,read_manifest
        held=None
        if a.heldout_report:
            rows=json.loads(Path(a.heldout_report).read_text())['rows']; held=np.array([r['target_xy'] for r in rows if r['target_xy'] is not None]);
            if len(held)!=len(rows):raise ValueError('held-out target not observed')
        report['coverage']=coverage(read_manifest(Path(a.root)),held)
        stats=json.loads((Path(a.root)/'meta/stats.json').read_text());std=float(np.asarray(stats['observation.state']['std']).reshape(-1)[-1]);report['coverage']['target_bin_z_std']=std;report['coverage']['passed'] &= std>=.02-1e-8
    print(json.dumps(report,indent=2))
    if a.coverage and not report['coverage']['passed']: raise SystemExit(1)
