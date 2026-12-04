"""Closed-loop scan-first simulation, distinct from oracle-supervised teacher generation."""
import argparse,json,time
import numpy as np
from src.common import config,TASKS,destination_for
from src.perception.canonical_view import CanonicalView
from src.sim.geometry import clearance,drop_point,unsorted,safe_on_table
from src.control.fsm import ScanFSM,Phase
from src.perception.scene_graph import SceneGraph
from src.perception.anomaly import AnomalyFusion,MarkerBaseline,OVAnomaly
from src.perception.detector import GTDetector,RFDETRDetector,YOLODetector

class SimExecutor:
    def __init__(self,env,mode='classical_ik',runner=None,detector=None,fusion=None,inspect_clean_top=True,*,on_policy_tick=None,sort_limit=600):
        from src.sim.ik_teacher import Teacher,IK
        from src.control.robot_interface import SimRobot
        from src.control.safety_watchdog import Watchdog
        import mujoco as mj
        self.e=env; self.mode=mode; self.runner=runner; self.detector=detector or GTDetector(env.model); self.fusion=fusion or AnomalyFusion(MarkerBaseline()); self.graph=SceneGraph(env.cfg['brick']['height_reject']); self.fsm=ScanFSM(inspect_clean_top); self.teacher=Teacher(env); self.teacher.record=False; self.teacher.obs=env.observe(); self.ik=IK(env); robot=SimRobot(env); robot.connect(); self.robot=robot
        def fk(q):
            self.ik.d.qpos[:]=env.data.qpos; self.ik.d.qpos[env.qidx]=q; mj.mj_forward(env.model,self.ik.d); return self.ik.d.site_xpos[env.site].copy()
        self.guard=Watchdog(robot,env.limits,fk)
        self.guard.fk=fk; self.policy_latencies=[]
        self.on_policy_tick=on_policy_tick; self.sort_limit=sort_limit
    def detections(self,rgb,seg): return self.detector.detect(seg if isinstance(self.detector,GTDetector) else rgb)
    def scan(self):
        e=self.e; normal=e.rnd.table_rotation[:,2]
        # In hardware replace this with a calibrated plane or a robust plane fit.
        def table_z(xy): return -np.dot(normal[:2],xy)/normal[2]
        for i in range(5):
            if i: self.teacher.obs,*_=e.step(e.target)
            rgb,depth,seg,K,T=e.camera('top'); result=self.graph.update(self.detections(rgb,seg),depth,K,T,table_z)
            for k,n in result['nodes'].items():
                if not n['missed'] and not n.get('in_bin'): self.fusion.update(k,n,rgb,n['mask'])
        result=self.graph.as_dict(); result['gripper_xyz']=e.xyz; return result
    def physical_id(self,node):
        # Ground truth is solely used to score physical success; not fed to policy or geometric target selection.
        e=self.e; return min(e.rnd.bricks,key=lambda b:np.linalg.norm(e.brick_position(b.name)-node['pos_3d'])).name
    def policy_step(self,prompt,until,limit=300,on_frame=None):
        from src.control.safety_watchdog import SafetyFault
        e=self.e; self.runner.reset(); start=e.frame
        while e.frame-start<limit:
            obs=self.conditioning.prepare(e.observe()); start_inference=time.perf_counter(); chunk=self.runner.chunk(obs,prompt); self.policy_latencies.append(time.perf_counter()-start_inference)
            try:
                for target in chunk:
                    if e.frame-start>=limit: return False
                    cmd=self.guard.step(self.robot.get_observation(),target)
                    # The next policy chunk requests a fresh synchronized camera frame.
                    # Preserve camera noise sampling during domain-randomized rollouts.
                    self.teacher.obs,*_=e.step(cmd,observe=e.profile=='full_dr')
                    if self.on_policy_tick is not None: self.on_policy_tick()
                    if on_frame is not None and on_frame(): break
                    if until(): return True
            except SafetyFault as exc:
                self.guard.interrupt(str(exc)); return False
        return False
    def inspect(self,key,node,physical):
        # A wrist roll moves the brick, but side RGB (not grayscale wrist) is used for classification.
        e=self.e; t=self.teacher; q=e.q; initial=e.q[4]
        for direction in (1,-1):
            q[4]=np.clip(initial+direction*1.1,*e.limits[4]); t.hold(q,28)
            for _ in range(3):
                rgb,_,seg,_,_=e.camera('inspect'); det=self.detections(rgb,seg)
                if isinstance(self.detector,GTDetector): choices=[d for d in det if d.label==physical]
                else:
                    # Ambiguous side view must not become a positive clean result.
                    choices=[d for d in det if d.label.startswith('brick')]
                    if len(choices)!=1: continue
                if choices: self.fusion.update(key,node,rgb,choices[0].mask,'inspect')
            if node['anomaly_status']=='REJECT': break
        q[4]=initial; t.hold(q,28)
        if node['anomaly_status']=='REJECT': return 'bin_reject'
        if node['anomaly_status']=='CLEAN_INSPECT': return 'bin_good'
        return None
    def execute(self,decision,graph):
        e=self.e; t=self.teacher; c=e.cfg; opened=c['robot']['open']; closed=c['robot']['closed']; high=c['teacher']['transport_height']
        if decision.destination is not None and decision.destination not in graph['bins']:
            self.guard.interrupt('destination bin not observed'); return False
        self.conditioning=self.fsm.condition(decision,graph,CanonicalView(**c['canonical_view']))
        if decision.phase==Phase.SCAN:
            if self.mode=='smolvla_multitask':
                positions=[]
                def sweep_done():
                    positions.append(e.xyz.copy()); return all(any(np.linalg.norm(p-v)<.04 for p in positions) for v in c['teacher']['scan_waypoints'])
                return self.policy_step(decision.prompt,sweep_done)
            return all(t.move(point,None,opened) for point in c['teacher']['scan_waypoints'])
        node=graph['nodes'][decision.target]; p=node['pos_3d'].copy(); yaw=node['yaw']+(np.pi/2 if node['size_3d'][1]>node['size_3d'][0] else 0); physical=self.physical_id(node); before=e.brick_position(physical); target_bin=decision.destination
        if decision.phase==Phase.SINGULATE:
            neighbor=next((b if a==decision.target else a for a,relation,b in graph['edges'] if relation=='TOUCHING' and decision.target in (a,b)),None)
            if neighbor is None:return False
            other=graph['nodes'][neighbor]['pos_3d']; other_id=self.physical_id(graph['nodes'][neighbor]); delta=p[:2]-other[:2]; direction=delta/max(np.linalg.norm(delta),1e-8); brick=next(b for b in e.rnd.bricks if b.name==physical); others=[b for b in unsorted(e) if b.name!=physical]; done=lambda:clearance(e,brick,others)>=.02 and all(safe_on_table(e,b) for b in others+[brick])
            if self.mode=='smolvla_multitask': return self.policy_step(decision.prompt,done)
            for pos in [np.r_[p[:2]-direction*.023,.075],np.r_[p[:2]-direction*.023,.01],*[np.r_[p[:2]-direction*.023+direction*x,.01] for x in np.linspace(.004,.035,9)],np.r_[p[:2]+direction*.012,.075]]:
                if not t.move(pos,yaw,closed,tolerance=.005): return False
            return done()
        if self.mode=='smolvla_multitask':
            max_rotation=0.; inspection_origin=None; direction_counts={-1:0,1:0}
            def update_inspection():
                nonlocal target_bin, max_rotation, inspection_origin
                if decision.phase!=Phase.INSPECT or target_bin is not None: return False
                if len(t.contacts(physical))!=2 or e.brick_position(physical)[2]<before[2]+.04: return False
                if inspection_origin is None: inspection_origin=e.q[4]
                delta=e.q[4]-inspection_origin; max_rotation=max(max_rotation,abs(delta))
                if abs(delta)<.8: return False
                rgb,_,seg,_,_=e.camera('inspect'); choices=self.detections(rgb,seg)
                choices=[d for d in choices if d.label==physical] if isinstance(self.detector,GTDetector) else [d for d in choices if d.label.startswith('brick')]
                if len(choices)!=1: return False
                direction=1 if delta>0 else -1; direction_counts[direction]+=1
                self.fusion.update(decision.target,node,rgb,choices[0].mask,'inspect_'+str(direction))
                # Separate medians per face: a clean face cannot erase a reject face.
                status=node['anomaly_status']; clean_both=all(n>=3 for n in direction_counts.values()) and all(np.median(self.fusion.history[decision.target,'inspect_'+str(d)])<=self.fusion.clean for d in (-1,1)); dest='bin_reject' if status=='REJECT' else ('bin_good' if clean_both else None)
                if dest is None or dest not in graph['bins']: return False
                target_bin=dest; decision.destination=dest; self.conditioning.set_bin(graph,dest); return True
            def done():
                expected=destination_for(next(b for b in e.rnd.bricks if b.name==physical),e.rnd.bins)
                return target_bin==expected and e.settled_in_bin(physical,expected) and (decision.phase!=Phase.INSPECT or max_rotation>.8)
            return self.policy_step(decision.prompt,done,self.sort_limit,update_inspection)
        hover=p+[0,0,c['teacher']['approach_height']]
        if not t.move(hover,yaw,opened,vertical_weight=.025):
            if not t.move(hover,None,opened,vertical_weight=.025): return False
        if self.mode=='path4_ik_plus_local_act':
            if not self.policy_step(decision.prompt,lambda:e.brick_position(physical)[2]>before[2]+.045 and len(t.contacts(physical))==2,150): return False
        else:
            if not t.follow_line(p+[0,0,.005],yaw,opened,vertical_weight=.055):return False
            q=e.q; q[-1]=closed; t.hold(q,c['teacher']['settle_frames']);
            if len(t.contacts(physical))<2:return False
            if not t.follow_line(e.xyz+[0,0,.056],yaw,closed,vertical_weight=.035) or e.brick_position(physical)[2]<before[2]+.045:return False
        if decision.phase==Phase.INSPECT:
            target_bin=self.inspect(decision.target,node,physical)
            if target_bin is not None: decision.destination=target_bin
            if target_bin is None:
                # Explicit unknown: stop with object held, no fabricated classification.
                self.guard.interrupt('inspection inconclusive; operator recovery required'); return False
        if target_bin not in graph['bins']:
            self.guard.interrupt('destination bin not observed'); return False
        # Use measured bin position; the central drop is conservative when occupancy is unknown.
        b=graph['bins'][target_bin]['pos_3d'];
        release=graph['bins'][target_bin].get('rim_z',b[2]+.05)+node['size_3d'][2]/2+.012; high=max(high,release+.012)
        if not t.move([*b[:2],high],None,closed,vertical_weight=.008) or not t.move([*b[:2],release],None,closed,vertical_weight=.008):return False
        q=e.q; q[-1]=opened; t.hold(q,35); t.move([*b[:2],high],None,opened,vertical_weight=.008); t.hold(e.q,20)
        return e.settled_in_bin(physical,target_bin)
    def run(self,max_cycles=15):
        records=[]
        for _ in range(max_cycles):
            if self.guard.fault: break
            graph=self.scan() if self.fsm.scanned else self.graph.as_dict(); decision=self.fsm.next(graph)
            if decision.phase==Phase.DONE: break
            start=time.perf_counter(); ok=self.execute(decision,graph); self.fsm.completed(decision,ok); records.append({'phase':decision.phase.value,'target':decision.target,'destination':decision.destination,'success':bool(ok),'seconds':time.perf_counter()-start}); print(records[-1],flush=True)
            if not ok:
                # No blind motion recovery after a failed grasp: operator must clear scene/state.
                self.guard.interrupt('execution failed; inspect scene and reinitialize'); break
        e=self.e; sorted_bricks=[]
        for brick in e.rnd.bricks:
            expected=destination_for(brick,e.rnd.bins); actual=next((b for b in e.rnd.bins if e.in_bin(brick.name,b)),None); sorted_bricks.append({'name':brick.name,'expected':expected,'actual':actual,'correct':actual==expected})
        return {'decisions':records,'sorts':sorted_bricks,'fault':self.guard.fault}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seed',type=int,default=1000); p.add_argument('--mode',choices=config('ablations.yaml')['controller_mode'],default='classical_ik'); p.add_argument('--checkpoint'); p.add_argument('--ir'); p.add_argument('--ov-device',default='GPU'); p.add_argument('--anomaly-ir'); p.add_argument('--anomaly-device',default='NPU'); p.add_argument('--detector-ir'); p.add_argument('--detector-kind',choices=['rf-detr','yolo'],default='rf-detr'); p.add_argument('--detector-device',default='NPU'); p.add_argument('--trust-clean-top',action='store_true'); a=p.parse_args()
    from src.sim.env import SO101Env
    from src.control.policy import PolicyRunner
    if a.mode!='classical_ik' and not a.checkpoint:p.error('--checkpoint required')
    e=SO101Env(); e.reset(seed=a.seed,options={'task':0}); runner=PolicyRunner(a.checkpoint,ir=a.ir,ov_device=a.ov_device) if a.checkpoint else None
    detector=None
    if a.detector_ir: detector=RFDETRDetector(a.detector_ir,{0:'brick',1:'bin_good',2:'bin_reject',3:'bin_structural'},a.detector_device) if a.detector_kind=='rf-detr' else YOLODetector(a.detector_ir,a.detector_device)
    fusion=AnomalyFusion(OVAnomaly(a.anomaly_ir,a.anomaly_device)) if a.anomaly_ir else None
    try: print(json.dumps(SimExecutor(e,a.mode,runner,detector,fusion,not a.trust_clean_top).run(),indent=2))
    finally:e.close()
