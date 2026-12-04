"""Parallel-jaw OBB candidates; optional numerical IK and transport checks for teachers."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
@dataclass(frozen=True)
class Grasp:
    yaw: float
    clearance: float
    score: float
    blockers: tuple[str,...]

def candidates(key: str,nodes: dict,ik_score: Callable[[np.ndarray,float],float|None]|None=None,jaw_margin: float=.012) -> list[Grasp]:
    from src.perception.scene_graph import xy_gap
    node=nodes[key];p=np.asarray(node['pos_3d']);out=[]
    for i in range(2):
        yaw=float(node['yaw']+i*np.pi/2);axis=np.array([-np.sin(yaw),np.cos(yaw)]);extent=float(node['size_3d'][(i+1)%2])/2; blockers=[];gaps=[]
        for sign in (-1,1):
            jaw={'pos_3d':np.r_[p[:2]+sign*axis*(extent+jaw_margin/2),p[2]],'yaw':yaw,'size_3d':np.array([.032,jaw_margin,.025])}
            for other,n in nodes.items():
                if other==key or n.get('missed') or n.get('in_bin') or abs(n['pos_3d'][2]-p[2])>(n['size_3d'][2]+.025)/2:continue
                gap=xy_gap(jaw,n);gaps.append(gap)
                if gap<.003:blockers.append(other)
        clearance=min(gaps,default=.10); feasibility=ik_score(p,yaw) if ik_score else 0.
        if feasibility is None:continue
        out.append(Grasp(yaw,clearance,clearance+float(feasibility)-.10*len(set(blockers)),tuple(sorted(set(blockers)))))
    return sorted(out,key=lambda g:-g.score)

def relations(nodes: dict) -> list[tuple[str,str,str]]:
    result=[]
    for k,n in nodes.items():
        if n.get('missed') or n.get('in_bin'):continue
        for i,g in enumerate(candidates(k,nodes)):
            if not g.blockers:result.append((k,'GRASPABLE_FROM',f'yaw:{g.yaw:.4f}'))
            for other in g.blockers:result.append((other,'BLOCKS_GRASP',k))
    return sorted(set(result))

def push_direction(key: str,nodes: dict,distance: float=.035) -> np.ndarray:
    from src.perception.scene_graph import xy_gap
    node=nodes[key];p=np.asarray(node['pos_3d']);others=[n for k,n in nodes.items() if k!=key and not n.get('missed') and not n.get('in_bin')]
    if not others:raise ValueError('no cluster')
    center=np.mean([n['pos_3d'][:2] for n in others],axis=0);outward=p[:2]-center;dirs=np.c_[np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)]
    def score(d):
        shifted={**node,'pos_3d':p+np.r_[d*distance,0]}; moved={**nodes,key:shifted};return max((g.score for g in candidates(key,moved)),default=-1)+min(xy_gap(shifted,n) for n in others)+.05*float(d@outward)
    valid=[d for d in dirs if d@outward>0]
    return max(valid or list(dirs),key=score)
