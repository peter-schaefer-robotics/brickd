"""Physical, contact-only teacher. Failed grasps are never silently attached or saved."""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from src.common import TASKS,target_prompt,destination_for,task_index
from src.perception.canonical_view import CanonicalView,PolicyConditioning
from src.control.fsm import ScanFSM
from src.sim.geometry import exposed,clearance,footprint,unsorted,safe_on_table,drop_point

@dataclass
class Rollout:
    task: str
    frames: list
    success: bool
    reason: str
    seed: int
    local_frames: list
    skill: int = -1
    target: str | None = None
    remaining: int = 0
    destination: str | None = None

class IK:
    def __init__(self,env): self.e=env; self.d=mj.MjData(env.model)
    def solve(self,xyz,yaw=None,seed=None,iterations=100,*,vertical_weight=.10):
        e=self.e; m=e.model; d=self.d; d.qpos[:]=e.data.qpos; d.qvel[:]=0; q=e.q.copy() if seed is None else np.array(seed).copy(); idx=e.vidx[:5]; target=np.asarray(xyz); jp=np.zeros((3,m.nv)); jr=jp.copy(); best=(np.inf,q.copy())
        # Site X is tool forward (-gripper local Z); site Z spans jaw opening.
        forward=np.array([0.,0.,-1.]); jaw=None if yaw is None else np.array([-np.sin(yaw),np.cos(yaw),0.])
        for _ in range(iterations):
            d.qpos[e.qidx]=q; mj.mj_forward(m,d); R=d.site_xmat[e.site].reshape(3,3); p=target-d.site_xpos[e.site]; mj.mj_jacSite(m,d,jp,jr,e.site)
            # Direction Jacobian: d(Ra)/dq = omega x Ra. Use direction residuals (5 DOF cannot enforce arbitrary 6D poses).
            f=R[:,0]; rows=[jp[:,idx],vertical_weight*np.cross(jr[:,idx].T,f).T]; errors=[p,vertical_weight*(forward-f)]
            if jaw is not None:
                z=R[:,2]; j=jaw if z@jaw>=0 else -jaw; rows.append(.055*np.cross(jr[:,idx].T,z).T); errors.append(.055*(j-z))
            J=np.vstack(rows); err=np.concatenate(errors); cost=np.linalg.norm(err)
            if cost<best[0]: best=cost,q.copy()
            if np.linalg.norm(p)<.003 and cost<.013: break
            dq=J.T@np.linalg.solve(J@J.T+.008**2*np.eye(len(err)),err); q[:5]=np.clip(q[:5]+np.clip(dq,-.14,.14),e.limits[:5,0],e.limits[:5,1])
        return best[1],best[0]

class Teacher:
    def __init__(self,env,*,on_step=None): self.e=env; self.ik=IK(env); self.frames=[]; self.local=[]; self.obs=None; self.record=True; self.encode=lambda row:row; self.prompt=TASKS[max(0,env.task)]; self.conditioning=PolicyConditioning(CanonicalView(**env.cfg['canonical_view'])); self.on_step=on_step
    def tick(self,q,local=False):
        e=self.e; q=e.q+np.clip(np.asarray(q)-e.q,-e.cfg['robot']['max_relative_target'],e.cfg['robot']['max_relative_target']); q=np.clip(q,*e.limits.T).astype(np.float32)
        if self.record:
            row=self.encode({**self.conditioning.prepare(self.obs),'action':q.copy(),'task':self.prompt}); self.frames.append(row)
            if local: self.local.append(row)
        self.obs,*_=e.step(q)
        if self.on_step is not None:
            self.on_step(self.obs)
    def hold(self,q,n,local=False):
        for _ in range(n): self.tick(q,local)
    def move(self,xyz,yaw=None,grip=None,local=False,tolerance=None,*,vertical_weight=.10):
        e=self.e; cfg=e.cfg['teacher']; q,cost=self.ik.solve(xyz,yaw,vertical_weight=vertical_weight)
        d=self.ik.d
        def position_error(joints):
            d.qpos[e.qidx]=joints
            mj.mj_forward(e.model,d)
            return np.linalg.norm(d.site_xpos[e.site]-xyz)
        if cost>.030 or position_error(q)>.008:
            # Retry IK from other actual feasible joint configurations, never teleport.
            for seed in ([0,-.8,1.2,.3,0,e.q[-1]],[0,.5,-1.2,.6,0,e.q[-1]],[0,0,0,0,1.5,e.q[-1]]):
                alt,c=self.ik.solve(xyz,yaw,seed,vertical_weight=vertical_weight)
                if c<cost: q,cost=alt,c
        if grip is not None: q[-1]=grip
        for _ in range(cfg['waypoint_timeout_frames']):
            self.tick(q,local)
            if np.linalg.norm(e.xyz-xyz)<(cfg['position_tolerance'] if tolerance is None else tolerance) and np.max(abs(e.q[:5]-q[:5]))<.13: return True
        return False
    def follow_line(self,xyz,yaw,grip,*,vertical_weight=.10):
        start=self.e.xyz
        steps=max(1,int(np.ceil(np.linalg.norm(xyz-start)/.018)))
        for fraction in np.linspace(0,1,steps+1)[1:]:
            if not self.move(start+fraction*(xyz-start),yaw,grip,local=True,
                             tolerance=.007,vertical_weight=vertical_weight):
                return False
        return True
    def contacts(self,brick):
        e=self.e; bid=e.model.body(brick).id; contacts=set()
        for c in e.data.contact[:e.data.ncon]:
            for a,b in [(c.geom1,c.geom2),(c.geom2,c.geom1)]:
                if e.model.geom_bodyid[a]==bid:
                    body=e.model.body(int(e.model.geom_bodyid[b])).name
                    if body in ('gripper','moving_jaw_so101_v1'): contacts.add(body)
        return contacts
    def target_graph(self):
        e=self.e; remaining=unsorted(e); visible=exposed(e,remaining); nodes={}
        for b in remaining:
            p=e.brick_position(b.name); R=e.data.body(b.name).xmat.reshape(3,3); nodes[b.name]={'pos_3d':p,'yaw':float(np.arctan2(R[1,0],R[0,0])),'size_3d':b.size,'anomaly_status':'REJECT' if b.fused or (b.defective and not b.side) else ('UNKNOWN' if b.side else 'CLEAN_TOP'),'anomaly_reason':'height outlier' if b.fused else ''}
        from src.perception.scene_graph import xy_gap
        edges=[]
        for a in remaining:
            for b in remaining:
                if a.name==b.name: continue
                na,nb=nodes[a.name],nodes[b.name]; gap=xy_gap(na,nb); dz=na['pos_3d'][2]-nb['pos_3d'][2]
                if gap<.003 and dz>.012: edges.append((a.name,'ON_TOP_OF',b.name))
                elif a.name<b.name and gap<.015 and abs(dz)<.012: edges.append((a.name,'TOUCHING',b.name))
        return {'nodes':nodes,'edges':edges,'bins':{k:{'pos_3d':e.bin_position(k)} for k in e.rnd.bins},'gripper_xyz':e.xyz}
    def choose(self,task,remaining=None):
        e=self.e; remaining=unsorted(e) if remaining is None else remaining; visible=exposed(e,remaining)
        if task==1:
            touching=[b for b in visible if clearance(e,b,visible)<.015 and not b.fused]
            # Select an outermost candidate, then push away from cluster centroid.
            if not touching:return None
            center=np.mean([e.brick_position(b.name)[:2] for b in visible],axis=0)
            return max(touching,key=lambda b:np.linalg.norm(e.brick_position(b.name)[:2]-center))
        if task==2: visible=[b for b in visible if not b.defective]
        if task==3: visible=[b for b in visible if b.defective and (b.fused or not b.side)]
        if task==4: visible=[b for b in visible if not b.fused]
        return min(visible,key=lambda b:np.linalg.norm(e.xyz-e.brick_position(b.name)),default=None)
    def run(self,obs=None,record=True,task=None,brick=None):
        e=self.e; self.frames=[]; self.local=[]; self.record=record; self.obs=e.observe() if obs is None else obs; task=max(0,e.task) if task is None else task
        remaining=unsorted(e); visible=exposed(e,remaining); brick=brick or (self.choose(task,remaining) if task else None); self.prompt=target_prompt(task,brick.name,{b.name:e.brick_position(b.name) for b in visible}) if brick else TASKS[task]
        self.conditioning=PolicyConditioning(self.conditioning.view); graph=self.target_graph(); dest_hint=destination_for(brick,e.rnd.bins) if brick and task in (2,3) else None
        rob=e.cfg['robot']; opened=rob['open']; closed=rob['closed']; cfg=e.cfg['teacher']; high=cfg['transport_height']
        def move(x,y=None,g=None,local=False,**kwargs): return self.move(np.asarray(x),y,g,local,**kwargs)
        def finish(success,reason): return Rollout(self.prompt,self.frames,success,reason,e.seed_value,self.local,task,brick.name if brick else None,len(remaining),self.conditioning.target_bin_id)
        if record and task and brick is not None and e.renderer is not None:
            # Match the runtime's depth-derived OBB features, not perfect object transforms.
            from src.perception.detector import GTDetector
            from src.perception.scene_graph import SceneGraph
            _,_,seg,_,_=e.camera('top',noise=False); normal=e.rnd.table_rotation[:,2]
            measured=SceneGraph(e.cfg['brick']['height_reject']).update(GTDetector(e.model).detect(seg),self.obs['top_depth'],self.obs['top_K'],self.obs['top_T'],lambda xy:-np.dot(normal[:2],xy)/normal[2])
            measured_nodes={n['source_id']:n for n in measured['nodes'].values()}
            if brick.name not in measured_nodes: return finish(False,'selected target not observed by overhead RGB-D')
            if task>=2 and destination_for(brick,e.rnd.bins) not in measured['bins']: return finish(False,'destination receptacle not observed by overhead RGB-D')
            graph={'nodes':measured_nodes,'bins':measured['bins']}
        self.conditioning.select(graph,brick.name if brick and task else None,dest_hint)
        if task==0:
            seen=set()
            if e.renderer is not None:
                from src.perception.detector import GTDetector
                detector=GTDetector(e.model)
                def observe_bricks():
                    for camera in ('top','wrist'):
                        _,_,seg,_,_=e.camera(camera)
                        seen.update(d.label for d in detector.detect(seg))
                observe_bricks()
            for waypoint in cfg['scan_waypoints']:
                if not move(waypoint,None,opened): return finish(False,'sweep waypoint unreachable')
                if e.renderer is not None:
                    observe_bricks()
            visible_ok=all(b.name in seen for b in visible)
            return finish(visible_ok,'sweep completed and exposed bricks observed' if visible_ok else 'no verified camera observation of all exposed bricks')
        if brick is None:return finish(False,'no eligible exposed target')
        p=e.brick_position(brick.name); yaw=footprint(e,brick)['yaw']
        if task==1:
            others=[b for b in visible if b.name!=brick.name]; initial=clearance(e,brick,others)
            if not others or initial>=.015 or brick.fused:return finish(False,'not a singulatable cluster target')
            center=np.mean([e.brick_position(b.name)[:2] for b in others],axis=0); delta=p[:2]-center; direction=delta/max(np.linalg.norm(delta),1e-8)
            if np.linalg.norm(direction)<.5:return finish(False,'ambiguous outward direction')
            # A 35 mm push using incremental 4 mm waypoints, not a ballistic strike.
            # Tool starts behind the selected brick; depth is relative to tilted table.
            R=e.rnd.table_rotation; normal=R[:,2]; local_p=R.T@p; start=p.copy(); start[:2]-=direction*(min(brick.size[:2])/2+.007); start-=normal*local_p[2]; start+=normal*cfg['singulation_height']; end=start+np.r_[direction*cfg['singulation_push'],0.]
            if not move(start+normal*.065,yaw,closed) or not move(start,yaw,closed):return finish(False,'poke approach failed')
            for fraction in np.linspace(0,1,int(np.ceil(cfg['singulation_push']/cfg['singulation_step']))+1)[1:]:
                if not self.move(start+(end-start)*fraction,yaw,closed,tolerance=.005):return finish(False,'poke waypoint failed')
            if not move(end+normal*.065,yaw,closed):return finish(False,'poke retreat failed')
            self.hold(e.q,20); final=clearance(e,brick,others)
            ok=final>=cfg['singulation_clearance'] and final>initial+.005 and all(safe_on_table(e,b) for b in remaining)
            return finish(ok,f'singulation edge clearance {final:.4f} m (initial {initial:.4f} m)')
        dest=destination_for(brick,e.rnd.bins); binpos,level=drop_point(e,brick,dest)
        hover=p+[0,0,cfg['approach_height']]
        if not move(hover,yaw,opened,vertical_weight=.025):
            if not move(hover,None,opened,vertical_weight=.025): return finish(False,'approach unreachable')
        # Align at the hover pose, then lower in short Cartesian segments.
        # A direct joint-space move can sweep the fixed jaw through the brick.
        p=e.brick_position(brick.name)
        yaw=footprint(e,brick)['yaw']
        if not self.follow_line(p+[0,0,.005],yaw,opened,vertical_weight=.055): return finish(False,'grasp approach failed')
        q=e.q; q[-1]=closed; self.hold(q,cfg['settle_frames'],True)
        if len(self.contacts(brick.name))<2: return finish(False,'no bilateral jaw contact')
        before=e.brick_position(brick.name)[2]
        lift=e.xyz+[0,0,.056]
        if not self.follow_line(lift,yaw,closed,vertical_weight=.035): return finish(False,'lift failed')
        if e.brick_position(brick.name)[2]<before+.045: return finish(False,'brick not lifted')
        if task==4:
            # Physically obtain two side views; oracle labels are used only for supervision.
            q=e.q; initial=q[4]; q[-1]=closed; seen=[]
            for sign in (1,-1):
                q[4]=np.clip(initial+sign*1.3,*e.limits[4]); self.hold(q,35)
                if e.renderer is not None:
                    from src.perception.detector import GTDetector
                    _,_,seg,_,_=e.camera('inspect'); seen.append(any(d.label==brick.name for d in GTDetector(e.model).detect(seg)))
            q[4]=initial; self.hold(q,35)
            if len(seen)!=2 or not all(seen):return finish(False,'inspection target not observed in both side views')
            if e.brick_position(brick.name)[2]<before+.04: return finish(False,'brick lost during inspection')
            self.conditioning.set_bin(graph,dest)
        rim=e.rnd.bin_specs[dest]['rim']; release=max(binpos[2]+rim+brick.size[2]/2+.010,level+brick.size[2]/2+.018); height=max(high,release+.012)
        if not move([*binpos[:2],height],None,closed,vertical_weight=.008): return finish(False,'transport failed')
        if not move([*binpos[:2],release],None,closed,vertical_weight=.008): return finish(False,'bin approach failed')
        q=e.q; q[-1]=opened; self.hold(q,35)
        if not move([*binpos[:2],height],None,opened,vertical_weight=.008): return finish(False,'retreat failed')
        self.hold(e.q,25); ok=e.in_bin(brick.name,dest) and all(safe_on_table(e,b) or any(e.in_bin(b.name,d) for d in e.rnd.bins) for b in remaining) and all(not any(e.in_bin(b.name,d) for d in e.rnd.bins if d!=destination_for(b,e.rnd.bins)) for b in e.rnd.bricks)
        return finish(ok,'physical bin containment' if ok else 'brick outside bin or displaced off table')
    def clear(self,obs=None,record=True,max_skills=28):
        """One reset, many verified skill segments, no object teleportation."""
        e=self.e; results=[self.run(obs,record,task=0)]; sorted_before={}
        if not results[-1].success:return results
        for _ in range(max_skills-1):
            remaining=unsorted(e)
            if not remaining:break
            visible=exposed(e,remaining)
            if not visible:break
            fsm=ScanFSM(); fsm.scanned=True; decision=fsm.next(self.target_graph());
            if decision.target is None: break
            task=task_index(decision.prompt); brick=next(b for b in remaining if b.name==decision.target)
            result=self.run(self.obs,record,task=task,brick=brick); results.append(result)
            if not result.success:break
            if task>=2: sorted_before[brick.name]=destination_for(brick,e.rnd.bins)
            if any(not e.in_bin(name,d) for name,d in sorted_before.items()):
                result.success=False; result.reason='previously sorted brick displaced'; break
        return results
