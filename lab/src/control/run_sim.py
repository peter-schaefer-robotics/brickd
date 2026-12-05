"""Closed-loop scan-first simulation, distinct from oracle-supervised teacher generation."""
import argparse,json,time
from contextlib import nullcontext
import numpy as np
from src.common import config,TASKS,destination_for,PROMPT_PICK,PROMPT_PLACE,PROMPT_COMBINED
from src.perception.canonical_view import CanonicalView
from src.sim.geometry import clearance,drop_point,unsorted,safe_on_table
from src.control.fsm import ScanFSM,Phase
from src.perception.scene_graph import SceneGraph
from src.perception.anomaly import AnomalyFusion,MarkerBaseline,OVAnomaly
from src.perception.detector import GTDetector,RFDETRDetector,YOLODetector

class SimExecutor:
    def __init__(self,env,mode='classical_ik',runner=None,detector=None,fusion=None,inspect_clean_top=True,*,on_policy_tick=None,sort_limit=600,pick_limit=300, on_chunk=None, uncertainty_samples=1, uncertainty_threshold=.12, rtc=False, profiler=None,inference_horizon=10,adaptive_budget=False,semantic_monitor=False,order_mode='greedy',sim_delay_steps=0,on_delayed_state=None,causal=None,shadow_mpc=False,oracle_scene=False,on_policy_observation=None):
        from src.sim.ik_teacher import Teacher,IK
        from src.control.robot_interface import SimRobot
        from src.control.safety_watchdog import Watchdog
        import mujoco as mj
        self.e=env; self.mode=mode; self.runner=runner; self.detector=detector or GTDetector(env.model); self.fusion=fusion or AnomalyFusion(MarkerBaseline()); self.oracle_scene=oracle_scene; self.graph=SceneGraph(1e9 if oracle_scene else env.cfg['brick']['height_reject']); self.fsm=ScanFSM(inspect_clean_top); self.teacher=Teacher(env); self.teacher.record=False; self.teacher.obs=env.observe(); self.ik=IK(env); robot=SimRobot(env); robot.connect(); self.robot=robot
        def fk(q):
            self.ik.d.qpos[:]=env.data.qpos; self.ik.d.qpos[env.qidx]=q; mj.mj_forward(env.model,self.ik.d); return self.ik.d.site_xpos[env.site].copy()
        self.guard=Watchdog(robot,env.limits,fk)
        self.guard.fk=fk; self.teacher.watchdog=self.guard; self.policy_latencies=[]
        self.on_policy_observation = on_policy_observation
        self.on_policy_tick=on_policy_tick; self.sort_limit=sort_limit; self.pick_limit=pick_limit; self.recoverable=False; self.failure=None; self.on_chunk=on_chunk; self.uncertainty_samples=uncertainty_samples; self.uncertainty_threshold=uncertainty_threshold; self.rtc=rtc; self.profiler=profiler; self.inference_horizon=inference_horizon; self.adaptive_budget=adaptive_budget; self.sim_delay_steps=sim_delay_steps; self.on_delayed_state=on_delayed_state; self.causal=causal; self.shadow_mpc=shadow_mpc; self.vla_actions=0; self.fsm.order_mode=order_mode; self.fsm.joint_route=self.joint_route
        from src.control.semantic_monitor import SemanticMonitor
        self.semantic=SemanticMonitor() if semantic_monitor else None
        self.previous_tcp=None; self.semantic_event=None; self.previous_grip=None; self.carrying=False
        if not 0<=sim_delay_steps<=6 or (sim_delay_steps and rtc):raise ValueError('delay simulation requires 0..6 steps and no RTC')
    def joint_route(self,graph,keys,destinations):
        from src.control.target_order import optimal_order
        picks={};drops={}
        for k in keys:
            if destinations[k] is None: return None
            pos=graph['nodes'][k]['pos_3d'];dest=graph['bins'].get(destinations[k]);
            if dest is None:return None
            q,c=self.ik.solve(np.asarray(pos)+[0,0,.045]);b,d=self.ik.solve(np.asarray(dest['pos_3d'])+[0,0,.10],seed=q)
            if max(c,d)>.03:return None
            picks[k]=q[:5];drops[k]=b[:5]
        order,distance,greedy=optimal_order(self.e.q[:5],picks,drops,{k:0 for k in keys});self.fsm.order_savings={'joint_distance':distance,'greedy':greedy,'saved':greedy-distance};return order[0] if order else None
    def stage(self,name,device='CPU'):
        return self.profiler.stage(name,device) if self.profiler else nullcontext()
    def detections(self,rgb,seg):
        with self.stage('detector',getattr(self.detector,'device','CPU')):return self.detector.detect(seg if isinstance(self.detector,GTDetector) else rgb)
    def prepare_policy(self,obs):
        with self.stage('canonical_view'):
            prepared = self.causal.prepare(self.conditioning, obs) if self.causal is not None else self.conditioning.prepare(obs)
        if self.on_policy_observation is not None:
            self.on_policy_observation(prepared)
        return prepared
    def update_graph(self,det,depth,K,T,plane):
        with self.stage('scene_graph'):g=self.graph.update(det,depth,K,T,plane)
        if self.oracle_scene:
            # Sim-only VLA evaluation: isolate the policy from perception errors. Snap every tracked node to the
            # true pose of its nearest brick (crosshair, circle and state coords then carry the teacher's ground
            # truth), and the height-outlier "possible stack" REJECT is off (graph built with height_reject=inf).
            e=self.e; bricks=[b for b in e.rnd.bricks]
            for node in g['nodes'].values():
                if not bricks: break
                b=min(bricks,key=lambda b:np.linalg.norm(e.brick_position(b.name)-node['pos_3d']))
                if np.linalg.norm(e.brick_position(b.name)-node['pos_3d'])<.04:
                    R=e.data.body(b.name).xmat.reshape(3,3); node['pos_3d']=e.brick_position(b.name).copy(); node['yaw']=float(np.arctan2(R[1,0],R[0,0]))
        return g
    def score_anomaly(self,*args):
        with self.stage('anomalib',getattr(self.fusion.runner,'device','CPU')):return self.fusion.update(*args)
    def scan(self):
        e=self.e; normal=e.rnd.table_rotation[:,2]
        # In hardware replace this with a calibrated plane or a robust plane fit.
        def table_z(xy): return -np.dot(normal[:2],xy)/normal[2]
        # The scene does not advance during this scan. Keep all tracker updates
        # but share the nominal image, where there are no independent noise draws.
        capture=e.camera('top') if e.profile=='nominal' else None
        for i in range(5):
            rgb,depth,seg,K,T=e.camera('top') if capture is None else capture
            result=self.update_graph(self.detections(rgb,seg),depth,K,T,table_z)
            for k,n in result['nodes'].items():
                if not n['missed'] and not n.get('in_bin'): self.score_anomaly(k,n,rgb,n['mask'])
        result=self.graph.as_dict(); result['gripper_xyz']=e.xyz; return result
    def physical_id(self,node):
        # Ground truth is solely used to score physical success; not fed to policy or geometric target selection.
        e=self.e; return min(e.rnd.bricks,key=lambda b:np.linalg.norm(e.brick_position(b.name)-node['pos_3d'])).name
    def refresh_conditioning(self, top_capture=None):
        e=self.e
        rgb,depth,seg,K,T=e.camera('top') if top_capture is None else top_capture
        normal=e.rnd.table_rotation[:,2]
        graph=self.update_graph(self.detections(rgb,seg),depth,K,T,lambda xy:-np.dot(normal[:2],xy)/normal[2]); node=graph['nodes'].get(self.conditioning.target_brick_id)
        carrying=bool(node and np.linalg.norm(node['pos_3d']-e.xyz)<.035 and e.q[-1]<.3)
        self.carrying=carrying; changed=self.conditioning.retrack(graph,carrying=carrying)
        if self.semantic is not None and self.conditioning.target_brick_id is not None:
            tcp=e.xyz;descending=self.previous_tcp is not None and tcp[2]<self.previous_tcp[2]-.001;self.previous_tcp=tcp.copy()
            grip=float(e.q[-1]);closed=float(e.cfg['robot']['closed']); just_closed=self.previous_grip is not None and abs(grip-closed)<.10 and abs(self.previous_grip-closed)>=.10;self.previous_grip=grip
            failed=bool(just_closed and node and not node.get('missed') and not carrying and np.linalg.norm(node['pos_3d']-tcp)>.025)
            event=self.semantic.check(graph,tcp,descending=descending,grasp_failed=failed,singulating=self.fsm.phase==Phase.SINGULATE)
            if event:self.semantic_event=event;changed=True
        if changed:self.guard.cancel_pending()
        return changed
    def policy_step(self,prompt,until,limit=300,on_frame=None):
        from src.control.safety_watchdog import SafetyFault
        from src.control.async_runner import AsyncRunner
        e=self.e; self.runner.reset(); start=e.frame; async_runner=AsyncRunner(self.runner,self.guard) if self.rtc else None; prepared=None; pending_frame=None; prepared_budget=12; prior_tail=np.empty((0,6),np.float32)
        try:
            while e.frame-start<limit:
                # Nominal RGB-D matches both consumers. Randomized tracking and
                # policy observations retain their independent depth noise.
                top_capture=e.camera('top') if e.profile=='nominal' else None
                if self.refresh_conditioning(top_capture):prepared=None;prior_tail=np.empty((0,6),np.float32)
                if self.semantic_event is not None:return False
                if async_runner:async_runner.drain()
                raw=e.observe() if top_capture is None else e.observe(top_capture=top_capture)
                obs=self.prepare_policy(raw); start_inference=time.perf_counter()
                if self.on_chunk:self.on_chunk(e.frame,self.fsm.phase.value,None)
                budget=self.inference_horizon; flow=None
                if self.adaptive_budget:
                    from src.control.inference_budget import choose_budget
                    goal=self.conditioning.bin_node if self.carrying and self.conditioning.bin_node is not None else self.conditioning.target; distance=float(np.linalg.norm(e.xyz-goal['pos_3d'])) if goal is not None else .20
                    choice=choose_budget(distance,e.full_state[12:18],self.fsm.phase.value); budget=choice.horizon;flow=choice.flow_steps
                kwargs={'uncertainty_samples':self.uncertainty_samples,'full':self.rtc or self.adaptive_budget or bool(self.sim_delay_steps) or self.shadow_mpc}
                if flow is not None:kwargs['flow_steps']=flow
                if prepared is None:
                    with self.stage('smolvla',getattr(self.runner,'ov_device',getattr(self.runner,'device','CPU'))):chunk=self.runner.chunk(obs,prompt,**kwargs)
                else:chunk=prepared;prepared=None;budget=prepared_budget
                self.policy_latencies.append(time.perf_counter()-start_inference)
                if self.on_chunk:self.on_chunk(e.frame,self.fsm.phase.value,self.policy_latencies[-1])
                if self.sim_delay_steps:
                    executed=[]
                    for j in range(self.sim_delay_steps):
                        target=prior_tail[j] if j<len(prior_tail) else e.q
                        cmd=self.guard.step(self.robot.get_observation(),target);e.step(cmd,observe=False);executed.append(cmd.copy())
                        if j<len(prior_tail):self.vla_actions+=1
                        if until():return True
                        if e.frame-start>=limit:return False
                    if self.on_delayed_state:self.on_delayed_state(obs,np.asarray(executed),self.sim_delay_steps)
                    chunk=chunk[self.sim_delay_steps:]
                    if self.refresh_conditioning():continue
                if self.shadow_mpc and (flow in (5,10) or self.runner.last_uncertainty>self.uncertainty_threshold or (self.conditioning.target is not None and np.linalg.norm(e.xyz-self.conditioning.target['pos_3d'])<=.03)):
                    from src.control.shadow_mpc import screen
                    alternative=self.runner.chunk(obs,prompt,**kwargs)
                    choice=screen(e,[chunk,alternative],self.guard.cfg['workspace'],self.conditioning.target_bin_id)
                    if choice is None:self.guard.cancel_pending();return False
                    chunk=choice
                if self.runner.last_uncertainty>self.uncertainty_threshold:
                    # No unsafe execution: refresh observation once, then stop if still uncertain.
                    chunk=self.runner.chunk(self.prepare_policy(e.observe()),prompt,**kwargs)
                    if self.runner.last_uncertainty>self.uncertainty_threshold:self.guard.interrupt('policy uncertainty: operator recovery required');return False
                committed=min(budget,len(chunk)) if self.adaptive_budget else min(budget,len(chunk),self.inference_horizon); invalid=False;prior_tail=chunk[committed:committed+self.sim_delay_steps].copy()
                for i,target in enumerate(chunk[:committed]):
                    if e.frame-start>=limit:return False
                    cmd=self.guard.step(self.robot.get_observation(),target)
                    self.teacher.obs,*_=e.step(cmd,observe=e.profile=='full_dr');self.vla_actions+=1
                    if self.on_policy_tick is not None:self.on_policy_tick()
                    if on_frame is not None and on_frame():invalid=True;break
                    if until():return True
                    if self.rtc and i==min(5,committed-1):
                        pending_frame=e.frame; async_runner.submit(self.prepare_policy(e.observe()),prompt,uncertainty_samples=self.uncertainty_samples,full=True,**({'flow_steps':flow} if flow is not None else {}))
                if async_runner and async_runner.pending is not None:
                    if invalid or self.refresh_conditioning():async_runner.flush();continue
                    # Stop at the 12-action horizon if inference is not ready; never execute stale tail.
                    if self.on_chunk:self.on_chunk(e.frame,self.fsm.phase.value,None)
                    waited=time.perf_counter();async_runner.pending.result();elapsed=e.frame-pending_frame
                    prepared=async_runner.poll(chunk[committed:committed+4],elapsed);prepared_budget=max(1,min(budget,12)-elapsed)
                    self.policy_latencies.append(time.perf_counter()-waited)
                if invalid:prepared=None
            return False
        except SafetyFault as exc:
            self.guard.interrupt(str(exc));return False
        finally:
            if async_runner:
                async_runner.close()
    def _inspection_motion(self, goal, speed, held, *, settle_frames, xyz=None):
        """Keep commanding a closed jaw and stop after sustained loss of the grasp."""
        from src.sim.ik_teacher import min_jerk

        e, t = self.e, self.teacher
        cfg = e.cfg['teacher']
        if not held():
            return False
        missed = 0

        def tick(q):
            nonlocal missed
            q[-1] = goal[-1]
            t.tick(q)
            missed = 0 if held() else missed + 1
            return missed < cfg.get('inspection_contact_loss_frames', 3)

        for start, end in t.joint_route(t.command(), goal):
            delta = end - start
            distance = np.max(np.abs(delta[:5]))
            if distance > 0:
                frames = int(np.ceil(1.875 * distance / speed * e.fps))
                for fraction in min_jerk(frames):
                    if not tick(start + fraction * delta):
                        return False
        for _ in range(settle_frames):
            if not tick(goal.copy()):
                return False
        if xyz is not None:
            for _ in range(cfg['settle_cap_frames']):
                if np.linalg.norm(e.xyz - xyz) < cfg['position_tolerance']:
                    break
                if not tick(goal.copy()):
                    return False
            if np.linalg.norm(e.xyz - xyz) >= cfg['position_tolerance']:
                return False
        return held()

    def _move_to_inspection(self, point, closed, held):
        e, t = self.e, self.teacher
        cfg = e.cfg['teacher']
        speed = cfg.get('inspection_joint_speed', 1.6)
        settle = cfg.get('inspection_settle_frames', 4)
        # VLA steps bypass Teacher.tick, so its last command predates the pick.
        # Start from the current arm and squeeze from the first inspection frame.
        q = e.q
        q[-1] = closed
        t.last_command = q.copy()
        point = np.asarray(point, float)
        goal, _ = t.solve(point, None, vertical_weight=.008, lock_roll=True)
        goal[-1] = closed
        return self._inspection_motion(goal, speed, held, settle_frames=settle, xyz=point)

    def inspect(self,key,node,physical,*,held=None):
        # A wrist roll moves the brick, but side RGB (not grayscale wrist) is used for classification.
        # Hold the last commanded pose with the jaw squeezed (holding the sagged measured pose relaxed the grip).
        e=self.e; t=self.teacher; q=t.command(); q[-1]=e.cfg['robot']['closed']; initial=q[4]
        cfg = e.cfg['teacher']
        angle = cfg.get('inspection_roll_rad', .5) if held is not None else 1.1

        def rotate(roll):
            q[4] = np.clip(roll, *e.limits[4])
            if held is None:
                t.hold(q, 28)
                return True
            return self._inspection_motion(q, cfg.get('inspection_roll_speed', 1.65), held,
                                           settle_frames=cfg.get('inspection_settle_frames', 4))

        for direction in (1,-1):
            if not rotate(initial + direction * angle):
                return None
            for _ in range(3):
                rgb,_,seg,_,_=e.camera('inspect'); det=self.detections(rgb,seg)
                if isinstance(self.detector,GTDetector): choices=[d for d in det if d.label==physical]
                else:
                    # Ambiguous side view must not become a positive clean result.
                    choices=[d for d in det if d.label.startswith('brick')]
                    if len(choices)!=1: continue
                if choices: self.score_anomaly(key,node,rgb,choices[0].mask,'inspect_'+str(direction))
            if node['anomaly_status']=='REJECT': break
        if not rotate(initial):
            return None
        if node['anomaly_status']=='REJECT': return 'bin_reject'
        if self.fusion.coverage.decision(key)[0]=='CLEAN_INSPECT': return 'bin_good'
        return None
    def execute(self,decision,graph):
        from src.control.safety_watchdog import SafetyFault
        try:return self._execute(decision,graph)
        except SafetyFault as exc:
            if not self.guard.fault:self.guard.interrupt(str(exc))
            return False
    def _execute(self,decision,graph):
        self.fsm.phase=decision.phase
        e=self.e; t=self.teacher; c=e.cfg; opened=c['robot']['open']; closed=c['robot']['closed']; high=c['teacher']['transport_height']
        if decision.destination is not None and decision.destination not in graph['bins']:
            self.guard.interrupt('destination bin not observed'); return False
        self.conditioning=self.fsm.condition(decision,graph,CanonicalView(**c['canonical_view'])); self.semantic_event=None; self.previous_tcp=None; self.previous_grip=None; self.carrying=False
        if self.semantic is not None and decision.target:self.semantic.begin(graph,decision.target)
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
        if self.mode=='smolvla_phased':
            if np.max(abs(e.q[:5]-np.asarray(c['robot']['home'])[:5]))>.15: self.go_home()  # e.g. after the scripted scan sweep
            return self._execute_phased(decision,graph,node,physical,before)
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
                self.score_anomaly(decision.target,node,rgb,choices[0].mask,'inspect_'+str(direction))
                # Separate medians per face: a clean face cannot erase a reject face.
                status=node['anomaly_status']; clean_both=all(n>=3 for n in direction_counts.values()) and self.fusion.coverage.decision(decision.target)[0]=='CLEAN_INSPECT'; dest='bin_reject' if status=='REJECT' else ('bin_good' if clean_both else None)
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
    def _execute_phased(self,decision,graph,node,physical,before):
        """VLA skills with the 3 fixed prompts:
        SORT (bin already known)  -> COMBINED: crosshair + blue circle.
        INSPECT (bin unknown)     -> PICK (crosshair only, bin hidden) until bilateral jaw contact + lift >= 45 mm,
                                     then SCRIPTED inspection in front of the inspect camera (never the VLA),
                                     then PLACE (blue circle only, no crosshair).
        Success is the measured placement in the chosen bin; a slip leaves `self.recoverable` set for run()."""
        e=self.e; t=self.teacher; c=e.cfg; closed=c['robot']['closed']; self.recoverable=False; self.failure=None
        held=lambda lift=.045: len(t.contacts(physical))==2 and e.brick_position(physical)[2]>before[2]+lift
        def place(prompt,dest):
            ok=self.policy_step(prompt,lambda:e.settled_in_bin(physical,dest),self.sort_limit)
            if not ok: self.failure=f'{prompt!r} did not finish'; self.recoverable=not self.guard.fault
            else: self.retreat()
            return ok
        if decision.phase==Phase.SORT:
            return place(PROMPT_COMBINED,decision.destination)
        self.conditioning.set_bin(graph,None)  # bin unknown: hidden during the pick
        if not self.policy_step(PROMPT_PICK,held,self.pick_limit):
            self.failure='pick did not reach contact + lift'; self.recoverable=not self.guard.fault; return False
        point=np.asarray(c['teacher'].get('inspection_point',[.346,.025,.108]),float)
        transfer_clearance=c['teacher'].get('inspection_transfer_min_lift_m',.025)
        if not self._move_to_inspection(point,closed,lambda: held(transfer_clearance)):
            self.failure='inspection pose unreachable' if held(transfer_clearance) else 'brick lost during inspection transfer'
            self.recoverable=not self.guard.fault; return False
        dest=self.inspect(decision.target,node,physical,held=lambda: held(.04))
        if not held(.04):
            self.failure='brick lost during inspection'; self.recoverable=not self.guard.fault; return False
        if dest is None:
            self.guard.interrupt('inspection inconclusive; operator recovery required'); return False
        if dest not in graph['bins']:
            self.guard.interrupt('destination bin not observed'); return False
        decision.destination=dest; self.fsm.known[decision.target]=dest
        self.conditioning.set_bin(graph,dest); self.conditioning.clear_target()
        return place(PROMPT_PLACE,dest)
    def go_home(self):
        """Joint-space move to robot.home: every VLA skill in the training data starts there (or at a recovery pose)."""
        from src.sim.ik_teacher import min_jerk
        e=self.e; t=self.teacher; cfg=e.cfg['teacher']; goal=np.asarray(e.cfg['robot']['home'],float)
        for a,b in t.joint_route(t.command(),goal):
            d=b-a
            for s_k in min_jerk(max(1,int(np.ceil(max(cfg.get('min_move_s',.2),1.875*float(np.max(abs(d[:5])))/cfg.get('joint_speed',1.2))*e.fps)))): t.tick(a+s_k*d)
        t.hold(goal,10)
    def retreat(self):
        """After a release: open, lift clear of the bin, go home (the VLA's place episodes end above the bin)."""
        e=self.e; t=self.teacher; c=e.cfg; up=e.xyz.copy(); up[2]=max(up[2],c['teacher']['transport_height'])
        q=t.command(); q[-1]=c['robot']['open']; t.hold(q,8); t.move(up,None,c['robot']['open'],vertical_weight=.008); self.go_home()
    def recover(self):
        """After a slip/drop: open, lift clear and go home (clears the top camera, matches training start poses);
        run() then rescans and the FSM re-picks (COMBINED if the bin is already known)."""
        e=self.e; t=self.teacher; c=e.cfg; opened=c['robot']['open']
        q=e.q; q[-1]=opened; t.hold(q,15)
        up=e.xyz.copy(); up[2]=max(up[2],c['teacher']['transport_height'])
        t.move(up,None,opened,vertical_weight=.008); self.go_home(); return True
    def run(self,max_cycles=15):
        records=[]
        for _ in range(max_cycles):
            if self.guard.fault: break
            graph=self.scan() if self.fsm.scanned else self.graph.as_dict(); decision=self.fsm.next(graph)
            if decision.phase==Phase.DONE: break
            start=time.perf_counter(); ok=self.execute(decision,graph); self.fsm.completed(decision,ok); records.append({'phase':decision.phase.value,'target':decision.target,'destination':decision.destination,'success':bool(ok),'seconds':time.perf_counter()-start,'semantic_event':self.semantic_event}); print(records[-1],flush=True)
            if not ok and self.mode=='smolvla_phased' and getattr(self,'recoverable',False) and not self.guard.fault and self.fsm.attempts.get(decision.target,0)<3:
                records[-1]['failure']=self.failure; records[-1]['recovered']=self.recover(); self.fsm.scanned=True; continue
            if not ok and self.semantic_event and not self.guard.fault and self.fsm.attempts.get(decision.target,0)<3:
                self.guard.cancel_pending(); self.fsm.scanned=True; continue
            if not ok:
                # No blind motion recovery after a failed grasp: operator must clear scene/state.
                self.guard.interrupt('execution failed; inspect scene and reinitialize'); break
        e=self.e; sorted_bricks=[]
        for brick in e.rnd.bricks:
            expected=destination_for(brick,e.rnd.bins); actual=next((b for b in e.rnd.bins if e.settled_in_bin(brick.name,b)),None); sorted_bricks.append({'name':brick.name,'expected':expected,'actual':actual,'correct':actual==expected})
        return {'decisions':records,'sorts':sorted_bricks,'fault':self.guard.fault,'vla_actions':self.vla_actions,'total_actions':e.frame,'order_savings':getattr(self.fsm,'order_savings',None)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seed',type=int,default=1000); p.add_argument('--mode',choices=config('ablations.yaml')['controller_mode'],default='classical_ik'); p.add_argument('--checkpoint'); p.add_argument('--ir'); p.add_argument('--ov-device',default='GPU'); p.add_argument('--anomaly-ir'); p.add_argument('--dino-ir'); p.add_argument('--normal-crops'); p.add_argument('--contact-ir'); p.add_argument('--contact-device',default='CPU'); p.add_argument('--anomaly-device',default='NPU'); p.add_argument('--detector-ir'); p.add_argument('--detector-kind',choices=['rf-detr','yolo'],default='rf-detr'); p.add_argument('--detector-device',default='NPU'); p.add_argument('--trust-clean-top',action='store_true'); p.add_argument('--include-novel-objects',action='store_true'); p.add_argument('--anomaly-clean',type=float,default=.25); p.add_argument('--anomaly-reject',type=float,default=.65); p.add_argument('--rtc',action='store_true'); p.add_argument('--adaptive-budget',action='store_true'); p.add_argument('--semantic-monitor',action='store_true'); p.add_argument('--order-mode',choices=['greedy','energy_optimal'],default='greedy'); p.add_argument('--shadow-mpc',action='store_true'); p.add_argument('--device-map'); p.add_argument('--ir-variants'); p.add_argument('--wrist-color-mode',choices=['rgb','grayscale'],default='rgb'); p.add_argument('--quality-guard',action='store_true'); p.add_argument('--uncertainty-samples',type=int,default=1); p.add_argument('--uncertainty-threshold',type=float,default=.12); a=p.parse_args()
    from src.sim.env import SO101Env
    from src.control.policy import PolicyRunner
    if a.mode!='classical_ik' and not a.checkpoint:p.error('--checkpoint required')
    e=SO101Env(wrist_color_mode=a.wrist_color_mode); e.reset(seed=a.seed,options={'task':0,'include_novel_objects':a.include_novel_objects}); runner=PolicyRunner(a.checkpoint,ir=a.ir,ov_device=a.ov_device,device_map=a.device_map,ir_variants=a.ir_variants) if a.checkpoint else None
    detector=None
    if a.detector_ir: detector=RFDETRDetector(a.detector_ir,{0:'brick',1:'bin_good',2:'bin_reject',3:'bin_structural'},a.detector_device) if a.detector_kind=='rf-detr' else YOLODetector(a.detector_ir,a.detector_device)
    fusion=AnomalyFusion(OVAnomaly(a.anomaly_ir,a.anomaly_device),clean=a.anomaly_clean,reject=a.anomaly_reject) if a.anomaly_ir else None
    if a.dino_ir:
        from src.perception.inspection_planner import load_reference_bank
        if not a.normal_crops:p.error('--dino-ir requires --normal-crops')
        fusion=AnomalyFusion(load_reference_bank(a.dino_ir,a.normal_crops,a.anomaly_device),clean=a.anomaly_clean,reject=a.anomaly_reject)
    try:
        if a.quality_guard:
            fusion=fusion or AnomalyFusion(MarkerBaseline());fusion.quality_guard=True
        executor=SimExecutor(e,a.mode,runner,detector,fusion,not a.trust_clean_top,rtc=a.rtc,uncertainty_samples=a.uncertainty_samples,uncertainty_threshold=a.uncertainty_threshold,adaptive_budget=a.adaptive_budget,semantic_monitor=a.semantic_monitor,order_mode=a.order_mode,shadow_mpc=a.shadow_mpc)
        if a.contact_ir:
            from src.control.contact_net import OVContact,ContactWindow
            executor.guard.contact_net=ContactWindow(OVContact(a.contact_ir,a.contact_device))
        print(json.dumps(executor.run(),indent=2))
    finally:e.close()
