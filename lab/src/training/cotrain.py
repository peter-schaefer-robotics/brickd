"""Pinned LeRobot 0.4.4 single-process co-training adapter, real-anchored stats.

Uses exact per-batch quotas (with fractional carry) instead of dataset-size weighting.
Only the LeRobot training process is patched, never installed package files.
"""
import argparse,copy,sys,math,subprocess,json
from pathlib import Path
import numpy as np

class MixedDataset:
    def __init__(self,real,sim):
        if {k:(v['dtype'],tuple(v['shape']),v.get('names')) for k,v in real.meta.features.items()}!={k:(v['dtype'],tuple(v['shape']),v.get('names')) for k,v in sim.meta.features.items()} or real.meta.fps!=sim.meta.fps:raise ValueError('real/sim LeRobot feature schemas or FPS differ')
        self.real=real;self.sim=sim;self.meta=real.meta;self.num_frames=len(real)+len(sim);self.num_episodes=real.num_episodes+sim.num_episodes;self.episodes=None
    def __len__(self):return self.num_frames
    def __getitem__(self,i):return self.real[i] if i<len(self.real) else self.sim[i-len(self.real)]

class MixedBatchSampler:
    def __init__(self,n_real: int,n_sim: int,batch: int,real_fraction: float=.7,seed: int=42):
        if min(n_real,n_sim)<1 or batch<2 or not 0<real_fraction<1:raise ValueError('invalid mix')
        self.nr=n_real;self.ns=n_sim;self.batch=batch;self.ratio=real_fraction;self.rng=np.random.default_rng(seed);self.carry=0.
    def __len__(self):return max(1,math.ceil((self.nr+self.ns)/self.batch))
    def __iter__(self):
        for _ in range(len(self)):
            desired=self.batch*self.ratio+self.carry; nr=int(np.floor(desired+1e-8));self.carry=desired-nr;nr=min(self.batch-1,max(1,nr));ns=self.batch-nr
            ids=np.r_[self.rng.integers(self.nr,size=nr),self.nr+self.rng.integers(self.ns,size=ns)];self.rng.shuffle(ids);yield ids.tolist()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sim-root');p.add_argument('--sim-repo-id',default='local/so101_sim');p.add_argument('--real-fraction',type=float,default=.7);p.add_argument('--swap-every',type=int,default=0);p.add_argument('--swap-patience',type=int,default=2);p.add_argument('--swap-seeds',type=int,nargs='+',default=[91000,91001]);p.add_argument('--swap-device',default='cpu');p.add_argument('--swap-wrist',choices=['rgb','grayscale'],default='grayscale'); a,rest=p.parse_known_args()
    import torch, importlib.metadata
    from lerobot.scripts import lerobot_train as lt
    if importlib.metadata.version('lerobot')!='0.4.4':raise RuntimeError('co-training adapter requires lerobot==0.4.4')
    original_make=lt.make_dataset; original_loader=torch.utils.data.DataLoader; original_save=lt.save_checkpoint
    def make(cfg):
        real=original_make(cfg)
        if not a.sim_root:return real
        if cfg.policy.type!='smolvla' or cfg.dataset.streaming or cfg.resume:raise ValueError('mix supports fresh non-streaming SmolVLA fine-tuning only')
        other=copy.deepcopy(cfg);other.dataset.root=Path(a.sim_root);other.dataset.repo_id=a.sim_repo_id;other.dataset.episodes=None
        return MixedDataset(real,original_make(other))
    class MixedLoader(original_loader):
        def __init__(self,dataset,*args,**kwargs):
            if isinstance(dataset,MixedDataset):
                b=kwargs.pop('batch_size');kwargs.pop('shuffle',None);kwargs.pop('sampler',None);kwargs.pop('drop_last',None);kwargs['batch_sampler']=MixedBatchSampler(len(dataset.real),len(dataset.sim),b,a.real_fraction)
            super().__init__(dataset,*args,**kwargs)
    best=-1.;stale=0
    class EarlyStop(Exception):
        """Stop only after a successfully persisted checkpoint."""
    def save(*args,**kwargs):
        nonlocal best,stale
        original_save(*args,**kwargs);step=kwargs['step']
        if not a.swap_every or step%a.swap_every:return
        ck=Path(kwargs['checkpoint_dir'])/'pretrained_model';out=ck.parent/'heldout_swap.json'
        cmd=[sys.executable,'-m','src.eval.eval_swap','--checkpoint',str(ck),'--seeds',*map(str,a.swap_seeds),'--device',a.swap_device,'--wrist-color-mode',a.swap_wrist,'--output',str(out)]
        result=subprocess.run(cmd,check=False)
        if not out.exists():raise RuntimeError('held-out evaluation crashed')
        report=json.loads(out.read_text());score=report['pairs_success']/max(1,report['pairs_total']);score=score if not report['wrong'] and not report['faults'] else -1.
        if score>best:best=score;stale=0
        else:stale+=1
        if stale>=a.swap_patience:raise EarlyStop(f'held-out swap score has not improved for {stale} evaluations; best={best}')
    lt.make_dataset=make;torch.utils.data.DataLoader=MixedLoader;lt.save_checkpoint=save;sys.argv=[sys.argv[0],*rest]
    try:
        if int(__import__('os').environ.get('WORLD_SIZE','1'))!=1:raise RuntimeError('use a single training process for this adapter')
        lt.train()
    except EarlyStop as exc:print(exc,flush=True)
    finally:lt.make_dataset=original_make;torch.utils.data.DataLoader=original_loader;lt.save_checkpoint=original_save
if __name__=='__main__':main()
