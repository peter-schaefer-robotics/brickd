"""Measured scene-level progress alarms; never generates joint commands."""
import numpy as np
class SemanticMonitor:
    def __init__(self,neighbor_threshold: float=.025,attempt_limit: int=3):
        self.threshold=neighbor_threshold;self.limit=attempt_limit;self.initial={};self.target=None;self.failures=0;self.in_bin=False
    def begin(self,graph: dict,target: str) -> None:
        self.target=target;self.initial={k:np.asarray(n['pos_3d']).copy() for k,n in graph['nodes'].items() if not n.get('missed') and not n.get('in_bin')};self.failures=0;self.in_bin=False
    def check(self,graph: dict,tcp: np.ndarray,*,descending: bool=False,grasp_failed: bool=False,singulating: bool=False) -> str|None:
        nodes=graph['nodes'];target=nodes.get(self.target)
        if target and not target.get('missed'):
            if self.in_bin and not target.get('in_bin'):return 'bin bounce-out'
            self.in_bin|=bool(target.get('in_bin'))
            if descending and not target.get('in_bin'):
                d=np.linalg.norm(np.asarray(target['pos_3d'])-tcp)
                for k,n in nodes.items():
                    if k!=self.target and not n.get('missed') and not n.get('in_bin') and np.linalg.norm(np.asarray(n['pos_3d'])-tcp)<.025 and d>.045:return 'wrong-brick approach'
        if not singulating:
            for k,p in self.initial.items():
                n=nodes.get(k)
                if k!=self.target and n and not n.get('missed') and np.linalg.norm(n['pos_3d']-p)>self.threshold:return 'neighbor displacement'
        self.failures+=int(grasp_failed)
        return 'repeated failed grasp' if self.failures>=self.limit else None
