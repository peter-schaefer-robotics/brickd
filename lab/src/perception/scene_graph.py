"""Depth geometry with explicit visibility limitations and persistent association."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.perception.detector import Detection
from src.common import BIN_IDS

def unproject(mask,depth,K,T):
    v,u=np.nonzero(mask&np.isfinite(depth)&(depth>0)); z=depth[v,u]; rays=np.c_[u,v,np.ones(len(u))]@np.linalg.inv(K).T; return (rays*z[:,None])@T[:3,:3].T+T[:3,3]

def obb(points,table_z=0.,plane_normal=None):
    if len(points)<12: raise ValueError('insufficient valid depth')
    # Fit XY principal axes; tabletop top-view sees only upper surfaces. Infer height from support plane.
    xy=points[:,:2]; center=np.median(xy,axis=0); _,_,V=np.linalg.svd(xy-center,full_matrices=False); R=V.T
    if np.linalg.det(R)<0: R[:,1]*=-1
    p=(xy-center)@R; lo,hi=np.percentile(p,[1,99],axis=0); pos=center+R@((lo+hi)/2); size=hi-lo; yaw=float(np.arctan2(R[1,0],R[0,0])); top=float(np.percentile(points[:,2],98)); bottom=float(table_z(pos) if callable(table_z) else table_z); height=max(top-bottom,.001)
    return np.array([*pos,bottom+height/2]),np.array([*size,height]),yaw,top,float(np.percentile(points[:,2],2))

def corners(node):
    x,y=node['size_3d'][:2]/2; yaw=node['yaw']; R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]); return np.array([[-x,-y],[-x,y],[x,y],[x,-y]])@R.T+node['pos_3d'][:2]

def xy_gap(a,b):
    # Separating-axis lower bound on polygon clearance; zero implies overlap.
    A,B=corners(a),corners(b); gaps=[]
    for C in (A,B):
        for e in (C[1]-C[0],C[2]-C[1]):
            axis=e/max(np.linalg.norm(e),1e-9); p=A@axis; q=B@axis; gaps.append(max(p.min()-q.max(),q.min()-p.max(),0))
    return max(gaps)

class SceneGraph:
    def __init__(self,height_reject=.034,association=.065,max_missed=4,*,affordances: bool=False):
        self.affordances=affordances; self.nodes={}; self.edges=[]; self.bins={}; self.next_id=0; self.threshold=height_reject; self.association=association; self.max_missed=max_missed
    def update(self,detections,depth,K,T,table_z=0.,view='top'):
        candidates=[]
        for d in detections:
            pts=unproject(d.mask,depth,K,T)
            if len(pts)<12: continue
            p,size,yaw,top,lowest=obb(pts,table_z)
            if d.label in BIN_IDS:
                self.bins[d.label]={'pos_3d':np.r_[p[:2],table_z(p[:2]) if callable(table_z) else table_z],'size_3d':size,'yaw':yaw,'rim_z':top}; continue
            if not d.label.startswith('brick'): continue
            candidates.append({'pos_3d':p,'size_3d':size,'yaw':yaw,'top_z':top,'visible_low_z':lowest,'mask':d.mask,'source_id':d.source_id,'missed':0})
        previous=list(self.nodes); matched={}; used=set()
        if candidates and previous:
            cost=np.array([[0. if n.get('source_id') is not None and self.nodes[k].get('source_id')==n['source_id'] else (1e3 if n.get('source_id') is not None and self.nodes[k].get('source_id') is not None else np.linalg.norm(self.nodes[k]['pos_3d']-n['pos_3d'])) for n in candidates] for k in previous]); rows,cols=linear_sum_assignment(cost)
            for i,j in zip(rows,cols):
                if cost[i,j]<self.association: matched[j]=previous[i]; used.add(previous[i])
        for key in previous:
            if key not in used: self.nodes[key]['missed']+=1
            if self.nodes[key]['missed']>self.max_missed: del self.nodes[key]
        for j,n in enumerate(candidates):
            key=matched.get(j)
            if key is None: key=f'object_{self.next_id}'; self.next_id+=1
            old=self.nodes.get(key,{}); n.update(anomaly_status=old.get('anomaly_status','UNKNOWN'),anomaly_reason=old.get('anomaly_reason',''),views_seen=sorted(set(old.get('views_seen',[]))|{view})); self.nodes[key]=n
        self.edges=[]; active={k:n for k,n in self.nodes.items() if not n['missed']}; supported=set()
        for ka,a in active.items():
            for kb,b in active.items():
                if ka==kb: continue
                gap=xy_gap(a,b); dz=a['top_z']-b['top_z']
                if gap<.003 and .012<dz<.055:
                    self.edges.append((ka,'ON_TOP_OF',kb)); supported.add(ka)
                elif ka<kb and gap<.015 and abs(dz)<.018: self.edges.append((ka,'TOUCHING',kb))
        for key,n in active.items():
            if key in supported:
                support=max(active[b]['top_z'] for a,e,b in self.edges if a==key and e=='ON_TOP_OF'); h=max(n['top_z']-support,.001); n['size_3d'][2]=h; n['pos_3d'][2]=support+h/2
                if n['anomaly_reason']=='height outlier / possible occluded stack': n['anomaly_status']='UNKNOWN'; n['anomaly_reason']=''
            elif n['size_3d'][2]>self.threshold:
                n['anomaly_status']='REJECT'; n['anomaly_reason']='height outlier / possible occluded stack'
        for node in active.values():
            node['in_bin']=any(np.all(abs(node['pos_3d'][:2]-b['pos_3d'][:2])<np.maximum(b['size_3d'][:2]/2-.006,.015)) for b in self.bins.values())
        if self.affordances:
            from src.perception.grasp_affordances import relations
            self.edges.extend(relations(active))
        return self.as_dict()
    def as_dict(self): return {'nodes':self.nodes,'edges':self.edges,'bins':self.bins}
