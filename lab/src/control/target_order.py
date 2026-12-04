"""Exact precedence-constrained routing over supplied joint configurations."""
from functools import lru_cache
import numpy as np

def optimal_order(start: np.ndarray, picks: dict[str,np.ndarray], drops: dict[str,np.ndarray], tiers: dict[str,int]) -> tuple[list[str],float,float]:
    keys=sorted(picks); n=len(keys)
    if n>10 or set(keys)!=set(drops) or set(keys)!=set(tiers):raise ValueError('routing supports at most ten complete goals')
    if not n:return [],0.,0.
    def cost(a,b):return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
    def available(mask):
        remain=[i for i in range(n) if not mask>>i&1]
        return [i for i in remain if tiers[keys[i]]==min(tiers[keys[j]] for j in remain)] if remain else []
    def transition(last,i):
        k=keys[i];return cost(start if last<0 else drops[keys[last]],picks[k])+cost(picks[k],drops[k])
    @lru_cache(None)
    def solve(mask,last):
        if mask==(1<<n)-1:return 0.,()
        choices=[]
        for i in available(mask):
            rest,order=solve(mask|1<<i,i);choices.append((transition(last,i)+rest,(i,*order)))
        return min(choices)
    distance,indices=solve(0,-1);mask=0;last=-1;greedy=0.
    while mask!=(1<<n)-1:
        i=min(available(mask),key=lambda j:(transition(last,j),j));greedy+=transition(last,i);mask|=1<<i;last=i
    return [keys[i] for i in indices],distance,greedy
