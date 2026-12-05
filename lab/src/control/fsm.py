"""Scan-first orchestration; policy inference never runs in the watchdog thread."""
from enum import Enum
from dataclasses import dataclass
from src.common import TASKS,target_prompt
from src.perception.canonical_view import PolicyConditioning,CanonicalView
import numpy as np
class Phase(str,Enum):
    SCAN='SCAN'; SINGULATE='SINGULATE'; SORT='SORT'; INSPECT='INSPECT'; RECOVER='RECOVER'; DONE='DONE'
@dataclass
class Decision:
    phase: Phase
    prompt: str|None
    target: str|None
    destination: str|None
    @property
    def target_brick_id(self): return self.target
    @property
    def target_bin_id(self): return self.destination
class ScanFSM:
    def __init__(self,inspect_clean_top=False): self.scanned=False; self.phase=Phase.SCAN; self.attempts={}; self.inspect_clean_top=inspect_clean_top; self.order_mode='greedy';self.joint_route=None; self.known={}  # destinations already established by inspection (re-pick after a slip goes straight to SORT)
    def next(self,graph,fault=None,gripper_xyz=None):
        if fault: self.phase=Phase.RECOVER; return Decision(self.phase,None,None,None)
        if not self.scanned: self.phase=Phase.SCAN; return Decision(self.phase,TASKS[0],None,None)
        nodes={k:v for k,v in graph['nodes'].items() if not v.get('missed',0) and not v.get('in_bin',False) and self.attempts.get(k,0)<3}
        buried={b for a,e,b in graph['edges'] if e=='ON_TOP_OF' and a in nodes and b in nodes}; candidates={k:v for k,v in nodes.items() if k not in buried}
        if not candidates: self.phase=Phase.DONE; return Decision(self.phase,None,None,None)
        touching={k for a,e,b in graph['edges'] if e=='TOUCHING' and a in candidates and b in candidates for k in (a,b)}
        topmost={a for a,e,b in graph['edges'] if e=='ON_TOP_OF' and a in candidates and b in nodes}
        isolated=set(candidates)-touching; gripper=np.asarray(gripper_xyz if gripper_xyz is not None else graph.get('gripper_xyz',[0,0,0]))
        def nearest(keys):
            if self.order_mode=='energy_optimal' and self.joint_route and len(keys)>1:
                selected=self.joint_route(graph,keys,{k:sort(k)[2] for k in keys})
                if selected is not None:return selected
            return min(keys,key=lambda k:(np.linalg.norm(candidates[k]['pos_3d']-gripper),k))
        def structural(n): return 'height outlier' in n.get('anomaly_reason','')
        def sort(key):
            n=candidates[key]; status=n['anomaly_status']
            if key in self.known: return Phase.SORT,(2 if self.known[key]=='bin_good' else 3),self.known[key]
            if status=='REJECT': return Phase.SORT,3,'bin_structural' if structural(n) and 'bin_structural' in graph['bins'] else 'bin_reject'
            if status=='CLEAN_INSPECT' or (status=='CLEAN_TOP' and not self.inspect_clean_top): return Phase.SORT,2,'bin_good'
            return Phase.INSPECT,4,None
        rejects={k for k in isolated if candidates[k]['anomaly_status']=='REJECT'}
        if topmost: key=min(topmost,key=lambda k:(-candidates[k]['pos_3d'][2],np.linalg.norm(candidates[k]['pos_3d']-gripper),k)); phase,task,dest=sort(key)
        elif rejects: key=nearest(rejects); phase,task,dest=sort(key)
        elif isolated: key=nearest(isolated); phase,task,dest=sort(key)
        else:
            center=np.mean([v['pos_3d'][:2] for v in candidates.values()],axis=0); movable=[k for k in touching if not structural(candidates[k])]
            if not movable: key=nearest(touching); phase,task,dest=sort(key)
            else: key=max(movable,key=lambda k:(np.linalg.norm(candidates[k]['pos_3d'][:2]-center),k)); phase,task,dest=Phase.SINGULATE,1,None
        self.phase=phase; return Decision(phase,target_prompt(task,key,{k:v['pos_3d'] for k,v in candidates.items()}),key,dest)
    def condition(self,decision,graph,view=None):
        conditioning=PolicyConditioning(view); conditioning.select(graph,decision.target,decision.destination); return conditioning
    def completed(self,decision,success):
        if decision.phase==Phase.SCAN: self.scanned=success
        if decision.target and not success: self.attempts[decision.target]=self.attempts.get(decision.target,0)+1
        if decision.phase==Phase.SINGULATE: self.scanned=False

class ScanController:
    """Execute a closed-loop decision against a live graph and a safety-gated executor.

    The executor must return measured success (not just completion of a command).
    Capture returns (RGB, depth_m, K, world_from_optical, detections).
    """
    def __init__(self,capture,execute,graph,fusion,watchdog=None,gripper_xyz=None,table_z=0.,view=None):
        self.capture=capture; self.execute=execute; self.graph=graph; self.fusion=fusion; self.watchdog=watchdog; self.fsm=ScanFSM(); self.conditioning=PolicyConditioning(view); self.gripper_xyz=gripper_xyz; self.table_z=table_z
    def policy_observation(self,raw,decision,graph,carrying=False):
        if (self.conditioning.target_brick_id,self.conditioning.target_bin_id)!=(decision.target,decision.destination): self.conditioning.select(graph,decision.target,decision.destination)
        if self.conditioning.retrack(graph,carrying=carrying):
            if self.watchdog is not None: self.watchdog.cancel_pending()
        return self.conditioning.prepare(raw)
    def scan(self,frames=5):
        for _ in range(frames):
            rgb,depth,K,T,det=self.capture(); result=self.graph.update(det,depth,K,T,self.table_z)
            for key,node in result['nodes'].items():
                if not node['missed']: self.fusion.update(key,node,rgb,node['mask'])
        return self.graph.as_dict()
    def cycle(self):
        if self.watchdog is not None and self.watchdog.fault: return self.fsm.next(self.graph.as_dict(),self.watchdog.fault),False
        if not self.fsm.scanned:
            decision=self.fsm.next(self.graph.as_dict()); ok=self.execute(decision,self.graph.as_dict()); self.fsm.completed(decision,ok)
            if not ok: return decision,False
        graph=self.scan(); xyz=self.gripper_xyz() if self.gripper_xyz is not None else (self.watchdog.robot.get_observation().xyz if self.watchdog is not None and self.watchdog.robot is not None else graph.get('gripper_xyz'));  decision=self.fsm.next(graph,gripper_xyz=xyz)
        if decision.phase in (Phase.DONE,Phase.RECOVER): return decision,decision.phase==Phase.DONE
        if decision.destination is not None and decision.destination not in graph['bins']:
            return self.fsm.next(graph,'destination bin not observed'),False
        self.conditioning=self.fsm.condition(decision,graph,self.conditioning.view)
        ok=self.execute(decision,graph); self.fsm.completed(decision,ok)
        if ok and decision.phase in (Phase.INSPECT,Phase.SORT): self.graph.nodes.pop(decision.target,None)
        return decision,ok
