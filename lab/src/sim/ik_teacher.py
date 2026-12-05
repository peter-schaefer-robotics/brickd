"""Physical, contact-only teacher. Failed grasps are never silently attached or saved."""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from src.common import TASKS,target_prompt,destination_for,task_index,PROMPT_PICK,PROMPT_PLACE,PROMPT_COMBINED
from src.perception.canonical_view import CanonicalView,PolicyConditioning
from src.control.fsm import ScanFSM
from src.sim.geometry import exposed,clearance,footprint,unsorted,safe_on_table,drop_point
from src.perception.canonical_view import target_yaw
from src.sim.duplo import grasp_dz
from src.sim.geometry import brick_symmetry
from src.perception.scene_graph import canonical_yaw,yaw_symmetry


def blended_polyline(points, radius: float=.02, step: float=.002) -> np.ndarray:
    """Dense polyline with each interior corner replaced by a quadratic Bezier of the given radius."""
    points=[np.asarray(p,float) for p in points]
    out=[points[0]]
    for i in range(1,len(points)-1):
        a,b,c=points[i-1],points[i],points[i+1]
        r=min(radius,np.linalg.norm(b-a)/2,np.linalg.norm(c-b)/2)
        p0=b+(a-b)*r/max(np.linalg.norm(a-b),1e-9); p2=b+(c-b)*r/max(np.linalg.norm(c-b),1e-9)
        out.append(p0)
        for t in np.linspace(0,1,8)[1:-1]:
            out.append((1-t)**2*p0+2*(1-t)*t*b+t**2*p2)
        out.append(p2)
    out.append(points[-1])
    dense=[out[0]]
    for a,b in zip(out,out[1:]):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)))
        dense.extend(a+(b-a)*k/n for k in range(1,n+1))
    return np.asarray(dense)


LIMIT_MARGIN=.03  # rad: IK targets stay inside joint limits so servos never press on a hard stop


def min_jerk(n: int) -> np.ndarray:
    """Normalized min-jerk progress s(k/n) for k = 1..n (s(1) = 1)."""
    t=np.arange(1,n+1)/n
    return 10*t**3-15*t**4+6*t**5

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
    disturbance: str | None = None
    scatter_slot: int | None = None
    target_xy: list[float] | None = None
    counterfactual: bool = False
    disturbance_metrics: dict | None = None
    localization_error_mm: float | None = None
    grasp_yaw: float | None = None
    state_yaw: float | None = None
    yaw_flip: bool = False
    quality: dict | None = None
    pick_frames: list | None = None   # phase_mode='vla' task 4: recorded PICK segment preceding these PLACE frames

class IK:
    def __init__(self,env): self.e=env; self.d=mj.MjData(env.model)
    def solve(self,xyz,yaw=None,seed=None,iterations=100,*,vertical_weight=.10,lock_roll=False):
        """Damped least squares; lock_roll keeps wrist_roll at the seed (free-yaw lines don't unwind it)."""
        e=self.e; m=e.model; d=self.d; d.qpos[:]=e.data.qpos; d.qvel[:]=0; q=e.q.copy() if seed is None else np.array(seed).copy(); n=4 if lock_roll else 5; idx=e.vidx[:n]; target=np.asarray(xyz); jp=np.zeros((3,m.nv)); jr=jp.copy(); best=(np.inf,q.copy())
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
            dq=J.T@np.linalg.solve(J@J.T+.008**2*np.eye(len(err)),err); q[:n]=np.clip(q[:n]+np.clip(dq,-.14,.14),e.limits[:n,0]+LIMIT_MARGIN,e.limits[:n,1]-LIMIT_MARGIN)
        return best[1],best[0]

class Teacher:
    def __init__(self,env,*,on_step=None,disturbance_prob: float=0.,corrective_approach_prob: float=0.,grasp_affordances: bool=False,modality_augmentation: bool=False,disturbance_kinds: tuple[str,...]=('nudge','slip','bin_shift'),max_localization_error_m: float|None=0.015,phase_mode: str='legacy',recovery_start_prob: float=0.): self.phase_mode=phase_mode; self.recovery_start_prob=recovery_start_prob; self.compensate_actuation=True; self.disturbance_kinds=disturbance_kinds; self.modality_augmentation=modality_augmentation; self.corrective_approach_prob=corrective_approach_prob; self.grasp_affordances=grasp_affordances; self.disturbance_prob=disturbance_prob; self.max_localization_error_m=max_localization_error_m; self.e=env; self.ik=IK(env); self.frames=[]; self.local=[]; self.obs=None; self.record=True; self.encode=lambda row:row; self.prompt=TASKS[max(0,env.task)]; self.conditioning=PolicyConditioning(CanonicalView(**env.cfg['canonical_view'])); self.on_step=on_step; self.watchdog=None; self.fault=None; self.contact_recorder=None; self.tracer=None; self.external_tracer=None; self.last_command=None; self.collect_quality=True; self.yaw_flip=False
    def tick(self,q,local=False):
        e=self.e; q=e.q+np.clip(np.asarray(q)-e.q,-e.cfg['robot']['max_relative_target'],e.cfg['robot']['max_relative_target']); q=np.clip(q,*e.limits.T).astype(np.float32)
        if self.watchdog is not None:
            from src.control.safety_watchdog import SafetyFault
            try:q=self.watchdog.step(self.watchdog.robot.get_observation(),q)
            except SafetyFault as exc:
                self.watchdog.interrupt(str(exc)); self.fault=str(exc); raise
        # Oracle actuation compensation (full_dr): the sim's per-episode servo zero offset (up to +-1.5 deg)
        # and backlash dead band (0.5-1.5 deg) summed to 1-2 cm TCP error and made the open-loop teacher
        # fail ~100% of full_dr grasps. Send the command a calibrated operator would send so the joint lands
        # on the IK target; plans/settling keep using the desired q. The policy sees the residual via the
        # tracking_error part of the state.
        desired=q
        off=getattr(e,'offset',None); dz=getattr(e,'deadzone',None); applied=getattr(e,'applied',None)
        if self.compensate_actuation and off is not None and dz is not None and applied is not None:
            d=desired-applied; direction=np.where(np.abs(d)>1e-5,np.sign(d),0.)
            q=np.clip(desired-off+direction*dz,*e.limits.T).astype(np.float32)
        if self.record:
            row=self.encode({**self.conditioning.prepare(self.obs),'action':q.copy(),'task':self.prompt}); self.frames.append(row)
            if local: self.local.append(row)
        # IK reads simulator state directly. Render each tick only for consumers
        # of the camera frames; explicit RGB-D re-tracking still renders on demand.
        self.last_command=desired.copy()
        self.obs,*_=e.step(q,observe=self.record or self.on_step is not None)
        if self.tracer is not None:
            self.tracer.capture(q,recorded=self.record or self.tracer is self.external_tracer)
        if self.contact_recorder is not None and getattr(self,'active_brick',None):
            self.contact_recorder.capture(e,self,self.active_brick,q[-1]<.0)
        if self.on_step is not None:
            self.on_step(self.obs)
    def hold(self,q,n,local=False):
        for _ in range(n): self.tick(q,local)
    def command(self):
        """Last commanded joints (continuous action labels); measured joints before the first tick."""
        return (self.last_command if self.last_command is not None else self.e.q).astype(np.float64).copy()
    def settle(self,q,xyz,tolerance,local=False,cap=None):
        """Hold the final target until the TCP converges (bounded); True when within tolerance."""
        e=self.e; cfg=e.cfg['teacher']; cap=cfg.get('settle_cap_frames',45) if cap is None else cap
        for _ in range(cap+1):
            if np.linalg.norm(e.xyz-xyz)<tolerance and np.max(abs(e.q[:5]-q[:5]))<.13: return True
            self.tick(q,local)
        return bool(np.linalg.norm(e.xyz-xyz)<tolerance and np.max(abs(e.q[:5]-q[:5]))<.13)
    def joint_route(self,start,goal,samples=12):
        """Joint-space segments from start to goal that avoid self-collision.

        Straight interpolation first; if any sample self-collides (e.g. the wrist camera mount
        sweeping into the shoulder), move the distal joints (lift/elbow/wrist) first, or pan first.
        """
        start=np.asarray(start,float); goal=np.asarray(goal,float)
        def clear(segments):
            return not any(self.self_collides(a+t*(b-a)) for a,b in segments for t in np.linspace(0,1,samples)[1:])
        distal_first=start.copy(); distal_first[1:]=goal[1:]
        pan_first=start.copy(); pan_first[0]=goal[0]; pan_first[4:]=goal[4:]
        for route in ([(start,goal)],[(start,distal_first),(distal_first,goal)],[(start,pan_first),(pan_first,goal)]):
            if clear(route): return route
        return [(start,goal)]
    def self_collides(self,joints,margin=0.):
        """True if the arm touches itself at these joints (kinematic check on the IK scratch data)."""
        e=self.e; d=self.ik.d; d.qpos[:]=e.data.qpos; d.qpos[e.qidx]=joints; mj.mj_forward(e.model,d)
        robot=e.model.body('base').id
        for c in d.contact[:d.ncon]:
            roots=e.model.body_rootid[e.model.geom_bodyid[[c.geom1,c.geom2]]]
            if np.all(roots==robot) and c.dist<-margin: return True
        return False
    def position_error(self,joints,xyz):
        e=self.e; d=self.ik.d
        d.qpos[e.qidx]=joints
        mj.mj_forward(e.model,d)
        return float(np.linalg.norm(d.site_xpos[e.site]-xyz))
    def solve(self,xyz,yaw=None,*,vertical_weight=.10,seed=None,iterations=100,max_error=.008,lock_roll=False):
        """IK with fallback seeds; never teleports."""
        e=self.e; seed=self.command() if seed is None and lock_roll else seed
        q,cost=self.ik.solve(xyz,yaw,seed=seed,iterations=iterations,vertical_weight=vertical_weight,lock_roll=lock_roll)
        colliding=iterations>=100 and self.self_collides(q)
        if cost>.030 or self.position_error(q,xyz)>max_error or colliding:
            # Retry IK from other actual feasible joint configurations, never teleport;
            # prefer solutions where the arm does not touch itself (camera mount vs shoulder).
            roll=float(q[4])
            for alt_seed in (e.q,[0,-.8,1.2,.3,roll if lock_roll else 0,e.q[-1]],[0,.5,-1.2,.6,roll if lock_roll else 0,e.q[-1]],[0,0,0,0,roll if lock_roll else 1.5,e.q[-1]]):
                alt_seed=np.array(alt_seed,float)
                if lock_roll: alt_seed[4]=roll
                alt,c=self.ik.solve(xyz,yaw,alt_seed,vertical_weight=vertical_weight,lock_roll=lock_roll)
                alt_colliding=self.self_collides(alt)
                if (colliding and not alt_colliding and c<.03) or (alt_colliding==colliding and c<cost):
                    q,cost,colliding=alt,c,alt_colliding
        return q,cost
    def move(self,xyz,yaw=None,grip=None,local=False,tolerance=None,*,vertical_weight=.10):
        """Joint-space min-jerk move to the IK solution, then bounded convergence."""
        e=self.e; cfg=e.cfg['teacher']; xyz=np.asarray(xyz,float); q,cost=self.solve(xyz,yaw,vertical_weight=vertical_weight,lock_roll=yaw is None and self.last_command is not None)
        if grip is not None: q[-1]=grip
        for a,b in self.joint_route(self.command(),q):
            delta=b-a
            duration=max(cfg.get('min_move_s',.2),1.875*float(np.max(abs(delta[:5])))/cfg.get('joint_speed',1.2))
            for s_k in min_jerk(max(1,int(np.ceil(duration*e.fps)))):
                self.tick(a+s_k*delta,local)
        tol=cfg['position_tolerance'] if tolerance is None else tolerance
        return self.settle(q,xyz,tol,local,cap=cfg['waypoint_timeout_frames'] if cost>.03 else None)
    def follow_line(self,xyz,yaw,grip,*,vertical_weight=.10,speed=None,tolerance=.007):
        """Cartesian straight line with a min-jerk time law; IK warm-started frame to frame."""
        e=self.e; cfg=e.cfg['teacher']; xyz=np.asarray(xyz,float); start=e.xyz; distance=float(np.linalg.norm(xyz-start))
        speed=cfg.get('cartesian_speed',.22) if speed is None else speed
        duration=max(cfg.get('min_move_s',.2),1.875*distance/speed)
        q=self.command(); grip_start=float(q[-1])
        steps=min_jerk(max(1,int(np.ceil(duration*e.fps))))
        for s_k in steps:
            q=self.solve(start+s_k*(xyz-start),yaw,seed=q,iterations=30,vertical_weight=vertical_weight,max_error=.004,lock_roll=yaw is None)[0]
            q[-1]=grip_start+s_k*(grip-grip_start)
            self.tick(q,True)
        return self.settle(q,xyz,tolerance,True)
    def follow_path(self,waypoints,yaw,grip,*,vertical_weight=.10,speed=None,tolerance=.007,blend=.02):
        """One min-jerk time law along a corner-blended polyline (no stop at intermediate waypoints)."""
        e=self.e; cfg=e.cfg['teacher']; speed=cfg.get('cartesian_speed',.22) if speed is None else speed
        points=blended_polyline([e.xyz,*map(np.asarray,waypoints)],blend)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]; length=float(arc[-1])
        duration=max(cfg.get('min_move_s',.2),1.875*length/speed)
        q=self.command(); grip_start=float(q[-1]); goal=points[-1]
        for s_k in min_jerk(max(1,int(np.ceil(duration*e.fps)))):
            target=np.array([np.interp(s_k*length,arc,points[:,i]) for i in range(3)])
            q=self.solve(target,yaw,seed=q,iterations=30,vertical_weight=vertical_weight,max_error=.004,lock_roll=yaw is None)[0]
            q[-1]=grip_start+s_k*(grip-grip_start)
            self.tick(q,True)
        return self.settle(q,goal,tolerance,True)
    def close_on(self,brick,closed):
        """Close until bilateral contact with a stalled jaw holds for a few frames (capped)."""
        e=self.e; cfg=e.cfg['teacher']; q=self.command(); q[-1]=closed; stable=0; gid=e.vidx[-1]
        for _ in range(cfg['settle_frames']):
            self.tick(q,True)
            # Commands are rate-clipped against the measured jaw, so a stalled jaw never reaches
            # `closed`: squeezed = the servo has caught up with the (clipped) command and stopped.
            squeezed=abs(e.applied[-1]-self.last_command[-1])<1e-3 and abs(e.data.qvel[gid])<cfg.get('grasp_gripper_speed',.3)
            stable=stable+1 if squeezed and len(self.contacts(brick.name))==2 else 0
            if stable>=cfg.get('grasp_stable_frames',3): break
    def release(self,brick,opened):
        """Open until the jaws have lost the brick for a few frames (capped)."""
        e=self.e; cfg=e.cfg['teacher']; q=self.command(); q[-1]=opened; clear=0
        for _ in range(cfg.get('release_cap_frames',20)):
            self.tick(q)
            clear=clear+1 if not self.contacts(brick.name) else 0
            if clear>=cfg.get('release_clear_frames',3): break
    def grasp_target_yaw(self,brick):
        """Canonical yaw the policy is conditioned on: the measured node when available, else ground truth."""
        node=self.conditioning.target if self.conditioning.target_brick_id==brick.name and self.conditioning.target is not None else footprint(self.e,brick)
        yaw=target_yaw(node)
        if brick_symmetry(brick)==2 and yaw_symmetry(brick.size)==4:
            # Square footprint with one grasp axis (slope / curved 2x2): the node yaw is wrapped 4-fold, so it
            # can be pi/2 off and close the jaws on the sloped faces. Use the 2-fold representative of the true
            # axis nearest the conditioned yaw (ground truth is permitted for teacher supervision).
            true=canonical_yaw(footprint(self.e,brick)['yaw'],2)
            yaw=min((true+k*np.pi for k in (-1,0,1)),key=lambda a:abs(a-yaw))
        return yaw
    def grasp_yaw(self, brick, position, yaw, opened, approach_height):
        """Keep the conditioned yaw; flip a square's grasp by pi/2 only when that approach is infeasible."""
        self.yaw_flip = False
        if brick_symmetry(brick) != 4:
            return yaw
        e = self.e
        robot = e.model.body('base').id
        # Neighbouring bricks and receptacles; the table and the target itself are allowed.
        obstacles = {e.model.body(b.name).id for b in e.rnd.bricks if b.name != brick.name}
        obstacles |= {e.model.body(name).id for name in e.rnd.bins}
        closed = e.cfg['robot']['closed']
        d = self.ik.d

        def penetration(sample):
            d.qpos[e.qidx] = sample
            mj.mj_forward(e.model, d)
            depth = 0.
            for contact in d.contact[:d.ncon]:
                bodies = e.model.geom_bodyid[[contact.geom1, contact.geom2]]
                roots = e.model.body_rootid[bodies]
                # Robot self-contact, or the open / closing jaws sweeping through an obstacle.
                if np.all(roots == robot) or (np.any(roots == robot) and any(int(b) in obstacles for b in bodies)):
                    depth += max(0., -contact.dist)
            return depth

        def score(angle):
            q = e.q
            collision = 0.
            error = 0.
            for z, weight in ((approach_height, .025), (.024, .055), (grasp_dz(brick.kind), .055)):
                goal = position + [0, 0, z]
                goal_q, cost = self.ik.solve(goal, angle, seed=q, vertical_weight=weight)
                goal_q[-1] = opened
                collision += sum(penetration(sample) for sample in np.linspace(q, goal_q, 9)[1:])
                error += cost
                q = goal_q
            for grip in np.linspace(opened, closed, 5)[1:]:
                sample = q.copy(); sample[-1] = grip
                collision += penetration(sample)
            return error, collision

        error, collision = score(yaw)
        if collision <= 1e-4 and error <= .06:
            return yaw
        alt_error, alt_collision = score(yaw + np.pi / 2)
        if alt_error + 20 * alt_collision < error + 20 * collision:
            self.yaw_flip = True
            return yaw + np.pi / 2
        return yaw
    def contacts(self,brick):
        e=self.e; bid=e.model.body(brick).id; contacts=set()
        for c in e.data.contact[:e.data.ncon]:
            for a,b in [(c.geom1,c.geom2),(c.geom2,c.geom1)]:
                if e.model.geom_bodyid[a]==bid:
                    jaw=e.jaw_bodies.get(int(e.model.geom_bodyid[b]))
                    if jaw is not None: contacts.add(jaw)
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
        if e.rnd.scenario=='scattered':
            # Focused rollouts also cycle spatial slots; dataset counterfactual mode
            # explicitly selects each slot independent of this default.
            ordered=sorted(visible,key=lambda b:e.rnd.scatter_slots.get(b.name,99))
            return ordered[e.seed_value%len(ordered)] if ordered else None
        return min(visible,key=lambda b:np.linalg.norm(e.xyz-e.brick_position(b.name)),default=None)
    def run(self,obs=None,record=True,task=None,brick=None):
        e=self.e; self.frames=[]; self.local=[]; self.record=record; self.obs=e.observe() if obs is None else obs; task=max(0,e.task) if task is None else task
        remaining=unsorted(e); visible=exposed(e,remaining); brick=brick or (self.choose(task,remaining) if task else None); self.prompt=target_prompt(task,brick.name,{b.name:e.brick_position(b.name) for b in visible}) if brick else TASKS[task]
        self.active_brick=brick.name if brick else None
        # Ground-truth target as presented at the start of the skill, not after transport into a bin.
        start_xy=e.brick_position(brick.name)[:2].tolist() if brick else None
        if self.contact_recorder:self.contact_recorder.reset_episode()
        rng=np.random.default_rng(np.random.SeedSequence([e.seed_value,e.frame,300]))
        disturbance=str(rng.choice(self.disturbance_kinds)) if task>=2 and rng.random()<self.disturbance_prob else None
        disturbance_metrics={}
        self.conditioning=PolicyConditioning(self.conditioning.view, np.random.default_rng(e.seed_value+e.frame) if e.profile=='full_dr' or self.modality_augmentation else None, self.modality_augmentation,e.wrist_color_mode); graph=self.target_graph(); dest_hint=destination_for(brick,e.rnd.bins) if brick and task in (2,3) else None
        rob=e.cfg['robot']; opened=rob['open']; closed=rob['closed']; cfg=e.cfg['teacher']; high=cfg['transport_height']
        def move(x,y=None,g=None,local=False,**kwargs): return self.move(np.asarray(x),y,g,local,**kwargs)
        localization_error_mm=None; meta={'grasp_yaw':None}; self.yaw_flip=False
        own_tracer=False
        if self.external_tracer is not None:
            self.tracer=self.external_tracer        # e.g. evaluation: the caller judges the trace
        elif self.collect_quality and record and brick is not None and task in (2,3,4):
            from src.data.quality import SimTraceRecorder
            self.tracer=SimTraceRecorder(e,brick.name,destination_for(brick,e.rnd.bins)); own_tracer=True
        else:
            self.tracer=None
        def finish(success,reason):
            quality=None
            if self.tracer is not None and not own_tracer:
                self.tracer=None
            if self.tracer is not None:
                from src.data.quality import judge,config_from
                quality=judge(self.tracer.trace(),config_from(e.cfg.get('quality')),success=success)
                self.tracer=None
            state_yaw=target_yaw(self.conditioning.target) if self.conditioning.target is not None else None
            return Rollout(self.prompt,self.frames,success,reason,e.seed_value,self.local,task,brick.name if brick else None,len(remaining),self.conditioning.target_bin_id,disturbance,e.rnd.scatter_slots.get(brick.name) if brick else None,start_xy,disturbance_metrics=disturbance_metrics,localization_error_mm=localization_error_mm,grasp_yaw=meta['grasp_yaw'],state_yaw=state_yaw,yaw_flip=self.yaw_flip,quality=quality,pick_frames=meta.get('pick_frames'))
        if record and task and brick is not None and e.renderer is not None:
            # Match the runtime's depth-derived OBB features, not perfect object transforms.
            from src.perception.detector import GTDetector
            from src.perception.scene_graph import SceneGraph
            _,_,seg,_,_=e.camera('top',noise=False); normal=e.rnd.table_rotation[:,2]
            measured=SceneGraph(e.cfg['brick']['height_reject']).update(GTDetector(e.model).detect(seg),self.obs['top_depth'],self.obs['top_K'],self.obs['top_T'],lambda xy:-np.dot(normal[:2],xy)/normal[2])
            measured_nodes={n['source_id']:n for n in measured['nodes'].values()}
            if brick.name not in measured_nodes: return finish(False,'selected target not observed by overhead RGB-D')
            if task>=2 and destination_for(brick,e.rnd.bins) not in measured['bins']: return finish(False,'destination receptacle not observed by overhead RGB-D')
            loc_err_m=float(np.linalg.norm(e.brick_position(brick.name)[:2]-np.asarray(measured_nodes[brick.name]['pos_3d'][:2])))
            localization_error_mm=loc_err_m*1000.0
            if self.max_localization_error_m is not None and loc_err_m>self.max_localization_error_m:
                return finish(False,f'RGB-D target localization error {localization_error_mm:.1f}mm exceeds {self.max_localization_error_m*1000:.1f}mm gate')
            graph={'nodes':measured_nodes,'bins':measured['bins']}
        if task and brick is not None:
            candidates={b.name:graph['nodes'][b.name]['pos_3d'] for b in visible if b.name in graph['nodes']}
            if brick.name not in candidates:return finish(False,'target not in observed exposed set')
            self.prompt=target_prompt(task,brick.name,candidates)
            # Keep task semantics; drop only spatial rank once per episode.
            if self.modality_augmentation and rng.random()<.05:self.prompt=TASKS[task]
            if self.phase_mode=='vla' and task in (2,3,4): self.prompt=PROMPT_PICK if task==4 else PROMPT_COMBINED
        self.conditioning.select(graph,brick.name if brick and task else None,dest_hint)
        def refresh_target(carrying=False):
            # Ground truth masks are permitted in synthetic supervision; geometry is measured.
            if e.renderer is None: updated=self.target_graph()
            else:
                from src.perception.detector import GTDetector
                from src.perception.scene_graph import SceneGraph
                rgb,depth,seg,K,T=e.camera('top'); normal=e.rnd.table_rotation[:,2]
                measured=SceneGraph(e.cfg['brick']['height_reject']).update(GTDetector(e.model).detect(seg),depth,K,T,lambda xy:-np.dot(normal[:2],xy)/normal[2])
                updated={'nodes':{n['source_id']:n for n in measured['nodes'].values()},'bins':measured['bins']}
            self.conditioning.retrack(updated,threshold=.002,carrying=carrying)
            return updated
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
        if self.phase_mode=='vla' and task in (2,3,4) and rng.random()<self.recovery_start_prob:
            # Recovery coverage: start the recorded skill from a mid-air pose (e.g. where a brick slipped
            # during inspection) instead of home. The repositioning itself is not recorded.
            recording=self.record; self.record=False
            try:
                insp=np.asarray(cfg.get('inspection_point',[.346,.025,.108]),float)
                start=insp+rng.uniform(-1,1,3)*[.03,.04,.01] if rng.random()<.5 else np.r_[rng.uniform(.19,.26),rng.uniform(-.08,.08),rng.uniform(.09,.12)]
                q_grip=opened if rng.random()<.6 else float(rng.uniform(closed,opened))
                if not self.move(start,None,q_grip,vertical_weight=.008):return finish(False,'recovery start pose unreachable')
            finally:self.record=recording
            if self.record and e.renderer is not None:self.obs=e.observe()
            disturbance_metrics['recovery_start']=True
        p=e.brick_position(brick.name); yaw=self.grasp_target_yaw(brick)
        if task==1:
            others=[b for b in visible if b.name!=brick.name]; initial=clearance(e,brick,others)
            if not others or initial>=.015 or brick.fused:return finish(False,'not a singulatable cluster target')
            center=np.mean([e.brick_position(b.name)[:2] for b in others],axis=0); delta=p[:2]-center; direction=delta/max(np.linalg.norm(delta),1e-8)
            if self.grasp_affordances:
                from src.perception.grasp_affordances import push_direction
                direction=push_direction(brick.name,self.target_graph()['nodes'])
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
        if self.grasp_affordances:
            from src.perception.grasp_affordances import candidates
            def ik_score(pos,angle):
                q,cost=self.ik.solve(pos+[0,0,.005],angle); self.ik.d.qpos[e.qidx]=q; mj.mj_forward(e.model,self.ik.d)
                if cost>.03 or np.linalg.norm(self.ik.d.site_xpos[e.site]-pos-[0,0,.005])>.008:return None
                jac=np.zeros((3,e.model.nv));rot=jac.copy();mj.mj_jacSite(e.model,self.ik.d,jac,rot,e.site)
                margin=np.min(np.minimum(q[:5]-e.limits[:5,0],e.limits[:5,1]-q[:5]));sing=np.linalg.svd(jac[:,e.vidx[:5]],compute_uv=False)[-1]
                lift=max(high,float(level)+float(brick.size[2])/2+.015)
                q_lift,c_lift=self.ik.solve(pos+[0,0,.056],angle,seed=q,vertical_weight=.035)
                q_bin,c_bin=self.ik.solve([*binpos[:2],lift],None,seed=q_lift,vertical_weight=.008)
                if max(c_lift,c_bin)>.04:return None
                margin=min(margin,float(np.min(np.minimum(q_bin[:5]-e.limits[:5,0],e.limits[:5,1]-q_bin[:5]))))
                return .02*margin+.1*sing-.02*(c_lift+c_bin)
            grasps=candidates(brick.name,self.target_graph()['nodes'],ik_score)
            if grasps:yaw=grasps[0].yaw
        # Pre-shape the jaws (a fully open SO-101 jaw spans ~87 mm and clips neighbours).
        grasp_open=float(cfg.get('grasp_open',opened))
        if not self.grasp_affordances:
            yaw=self.grasp_yaw(brick,p,yaw,grasp_open,cfg['approach_height'])
        selected_yaw=yaw
        # Approach high above the target first: a joint-space move from the parked pose can sweep
        # the wrist low through neighbouring bricks.
        hover=p+[0,0,cfg['approach_height']]
        for height in (cfg.get('approach_clearance',cfg['approach_height']),.08):
            if height<=cfg['approach_height']: break
            above=p+[0,0,height]; q_above,cost=self.solve(above,yaw,vertical_weight=.025)
            if cost<.03 and self.position_error(q_above,above)<.006 and not self.self_collides(q_above):
                hover=above; break
        if not move(hover,yaw,grasp_open,vertical_weight=.025):
            if not move(hover,None,grasp_open,vertical_weight=.025): return finish(False,'approach unreachable')
        from src.sim.hand import HAND_KINDS, HandActor
        if disturbance in HAND_KINDS:
            actor=HandActor(e,brick.name,disturbance,int(rng.integers(2**31)))
            try:
                for _ in range(2 if disturbance=='hand_repeat' else 1):
                    if not actor.start():return finish(False,'no safe hand interference corridor')
                    # Wait visibly while the hand occupies the workspace; these are
                    # oracle actions recorded for the VLA, not a runtime bypass.
                    hold=e.q.copy()
                    while actor.active:
                        actor.tick(); self.tick(hold)
                    disturbance_metrics.update(actor.report())
                    if actor.robot_contacts:return finish(False,'hand contacted robot')
                    if not all(safe_on_table(e,b) or any(e.in_bin(b.name,d) for d in e.rnd.bins) for b in remaining):return finish(False,'hand moved object outside safe table')
                    self.hold(e.q,8);refresh_target()
                    p=e.brick_position(brick.name);yaw=self.grasp_yaw(brick,p,self.grasp_target_yaw(brick),opened,cfg['approach_height']);selected_yaw=yaw
                    if not move(p+[0,0,cfg['approach_height']],yaw,opened,vertical_weight=.025):return finish(False,'hand recovery hover failed')
                if disturbance!='hand_occlude' and (not actor.contacts or (actor.rotation<.15 if disturbance=='hand_rotate' else actor.shift<.025)):
                    return finish(False,'hand disturbance did not physically change scene')
            finally:
                actor.close();disturbance_metrics.update(actor.report())
        if disturbance=='sensor_dropout':
            duration=int(rng.integers(5,13));e.sensor_dropout_until=e.frame+duration;self.obs=e.observe();self.hold(e.q,duration+1);disturbance_metrics['dropout_frames']=duration
            refresh_target()
        if disturbance=='gripper_offset':
            wrong=float(np.clip(opened-rng.uniform(.25,.55),*e.limits[-1]));q=e.q;q[-1]=wrong;self.hold(q,8,True);q=e.q;q[-1]=opened;self.hold(q,8,True);disturbance_metrics['initial_gripper_offset_rad']=opened-wrong
        if disturbance=='nudge':
            # A bounded horizontal force on the free body; no qpos teleportation.
            bid=e.model.body(brick.name).id; origin=e.brick_position(brick.name); direction=np.array([0.,-1. if origin[1]>0 else 1.,0.]); mass=e.model.body_mass[bid]
            desired=float(rng.uniform(.03,.08)); force=mass*7.0
            try:
                for _ in range(20):
                    e.data.xfrc_applied[bid,:3]=force*direction; self.tick(e.q)
                    if np.linalg.norm(e.brick_position(brick.name)[:2]-origin[:2])>=desired:break
            finally:e.data.xfrc_applied[bid]=0
            self.hold(e.q,12); shifted=np.linalg.norm(e.brick_position(brick.name)[:2]-origin[:2]); refresh_target()
            if not .025<=shifted<=.09 or not safe_on_table(e,brick):return finish(False,'nudge outside recoverable displacement')
            p=e.brick_position(brick.name); yaw=self.grasp_yaw(brick,p,self.grasp_target_yaw(brick),opened,cfg['approach_height']); selected_yaw=yaw
            if not move(p+[0,0,cfg['approach_height']],yaw,opened,vertical_weight=.025):return finish(False,'nudge recovery hover failed')
        if self.corrective_approach_prob and rng.random()<self.corrective_approach_prob:
            angle=rng.uniform(0,2*np.pi); offset=rng.uniform(.010,.025)*np.array([np.cos(angle),np.sin(angle),0]); wrong_yaw=yaw+rng.uniform(-np.pi/12,np.pi/12)
            if not move(p+[0,0,.045]+offset,wrong_yaw,opened,local=True,vertical_weight=.025):return finish(False,'corrective approach unreachable')
            # Wrist RGB-D segmentation is oracle perception for teacher supervision only.
            from src.perception.detector import GTDetector
            from src.perception.scene_graph import unproject
            _,depth,seg,K,T=e.camera('wrist'); masks=[d.mask for d in GTDetector(e.model).detect(seg) if d.source_id==brick.name]
            if not masks:return finish(False,'corrective target not visible in wrist')
            points=unproject(masks[0],depth,K,T)
            if len(points)<12:return finish(False,'insufficient wrist depth for correction')
            measured=np.median(points[:,:2],axis=0); correction=measured-p[:2]
            if np.linalg.norm(correction)>.025:return finish(False,'wrist correction outside tolerance')
            if not move(np.r_[measured,p[2]+.045],selected_yaw,opened,local=True,vertical_weight=.035):return finish(False,'visual realignment failed')
        # Align at the hover pose, then lower in short Cartesian segments.
        # A direct joint-space move can sweep the fixed jaw through the brick.
        p=e.brick_position(brick.name)
        yaw=selected_yaw
        meta['grasp_yaw']=float(yaw)
        if not self.follow_line(p+[0,0,grasp_dz(brick.kind)],yaw,grasp_open,vertical_weight=.055,speed=cfg.get('descent_speed')): return finish(False,'grasp approach failed')
        self.close_on(brick,closed)
        if len(self.contacts(brick.name))<2: return finish(False,'no bilateral jaw contact')
        before=e.brick_position(brick.name)[2]
        lift=e.xyz+[0,0,.056]
        # Lift on position only with the grasp roll locked: a light vertical weight lets far-reach
        # lifts tilt slightly instead of saturating wrist_flex.
        if not self.follow_line(lift,None,closed,vertical_weight=.012): return finish(False,'lift failed')
        if e.brick_position(brick.name)[2]<before+.045: return finish(False,'brick not lifted')
        if disturbance in ('slip','external_slip'):
            # Lower to a modest drop height; open jaws and re-observe before retrying.
            if not self.follow_line(e.xyz-[0,0,.025],yaw,closed,vertical_weight=.035):return finish(False,'slip setup failed')
            if disturbance=='external_slip':
                bid=e.model.body(brick.name).id; origin=e.brick_position(brick.name);q=e.q.copy();q[-1]=closed
                direction=np.array([0.,-1. if origin[1]>0 else 1.,-.35]); lost=False
                try:
                    for i in range(18):
                        e.data.xfrc_applied[bid,:3]=e.model.body_mass[bid]*(18.+i*2)*direction
                        self.tick(q,True)
                        if len(self.contacts(brick.name))<2 and e.brick_position(brick.name)[2]<origin[2]-.012:lost=True;break
                finally:e.data.xfrc_applied[bid]=0.
                disturbance_metrics['external_slip_verified']=lost
                if not lost:return finish(False,'external force did not cause verified slip')
            q=e.q; q[-1]=opened; self.hold(q,22); p=e.brick_position(brick.name)
            if not safe_on_table(e,brick) or len(self.contacts(brick.name))>=2:return finish(False,'slip not recoverable')
            refresh_target(); yaw=self.grasp_target_yaw(brick)
            if not move(p+[0,0,cfg['approach_height']],yaw,opened,vertical_weight=.025) or not self.follow_line(p+[0,0,grasp_dz(brick.kind)],yaw,opened,vertical_weight=.055,speed=cfg.get('descent_speed')):return finish(False,'slip recovery approach failed')
            self.close_on(brick,closed); before=e.brick_position(brick.name)[2]
            if len(self.contacts(brick.name))<2 or not self.follow_line(e.xyz+[0,0,.056],yaw,closed,vertical_weight=.035) or e.brick_position(brick.name)[2]<before+.045:return finish(False,'slip regrasp failed')
        if task==4 and self.phase_mode=='vla':
            # PICK ends here: hold the lifted pose briefly so chunks don't run past the FSM handoff.
            q=e.q.copy(); q[-1]=closed; self.hold(q,int(cfg.get('pick_boundary_hold_frames',10)))
            meta['pick_frames']=self.frames; self.frames=[]
            # Scripted, UNRECORDED inspection: move in front of the inspect camera, sweep wrist_roll.
            recording=self.record; self.record=False
            try:
                insp=np.asarray(cfg.get('inspection_point',[.346,.025,.108]),float)+rng.uniform(-1,1,3)*cfg.get('inspection_jitter_m',[.02,.02,.008])
                if not self.move(insp,None,closed,vertical_weight=.008):return finish(False,'inspection pose unreachable')
                q=e.q.copy(); initial=q[4]; q[-1]=closed; seen=[]
                for sign in (1,-1):
                    q[4]=np.clip(initial+sign*1.3,*e.limits[4]); self.hold(q,35)
                    if e.renderer is not None:
                        from src.perception.detector import GTDetector
                        _,_,seg,_,_=e.camera('inspect'); seen.append(any(d.label==brick.name for d in GTDetector(e.model).detect(seg)))
                # Resume PLACE from a varied in-hand pose (wrist roll not reset exactly).
                q[4]=np.clip(initial+rng.uniform(-.6,.6),*e.limits[4]); self.hold(q,35)
            finally:self.record=recording
            if e.renderer is not None and not all(seen):return finish(False,'inspection target not observed in both side views')
            if len(self.contacts(brick.name))<2 or e.brick_position(brick.name)[2]<before+.04:return finish(False,'brick lost during inspection')
            if self.record and e.renderer is not None:self.obs=e.observe()
            self.conditioning.set_bin(refresh_target(carrying=True),dest); self.conditioning.clear_target(); self.prompt=PROMPT_PLACE
        elif task==4:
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
            self.conditioning.set_bin(refresh_target(carrying=True),dest)
        if disturbance=='bin_shift':
            bid=e.model.body(dest).id; mocap=int(e.model.body_mocapid[bid]); initial=e.data.mocap_pos[mocap].copy(); direction=e.rnd.table_rotation@np.array([1. if initial[0]<.23 else -1.,0.,0.]); shift=float(rng.uniform(.04,.06))
            for frac in np.linspace(0,1,16)[1:]:
                e.data.mocap_pos[mocap]=initial+frac*shift*direction; self.tick(e.q)
            refresh_target(carrying=True); binpos,level=drop_point(e,brick,dest)
        rim=e.rnd.bin_specs[dest]['rim']; release=max(binpos[2]+rim+brick.size[2]/2+.010,level+brick.size[2]/2+.018); height=max(high,release+.012)
        # Clearance, climb, transport and bin descent as one blended path (no intermediate stops).
        # Climb first, then move horizontally: low horizontal moves clip bowl rims near the base.
        path=[[*e.xyz[:2],height],[.225,e.xyz[1],height],[*binpos[:2],height],[*binpos[:2],release]]
        if not self.follow_path(path,None,closed,vertical_weight=.008): return finish(False,'transport failed')
        self.release(brick,opened)
        if not move([*binpos[:2],height],None,opened,vertical_weight=.008): return finish(False,'retreat failed')
        self.hold(self.command(),cfg.get('final_hold_frames',4))
        recording=self.record; self.record=False
        try:
            # Verify settling with unrecorded physics frames: no dead hold in the demonstration.
            for _ in range(cfg.get('verify_frames',30)):
                if e.settled_in_bin(brick.name,dest): break
                self.tick(self.command())
        finally:
            self.record=recording
        if recording and e.renderer is not None: self.obs=e.observe()
        ok=e.settled_in_bin(brick.name,dest) and all(safe_on_table(e,b) or any(e.in_bin(b.name,d) for d in e.rnd.bins) for b in remaining) and all(not any(e.in_bin(b.name,d) for d in e.rnd.bins if d!=destination_for(b,e.rnd.bins)) for b in e.rnd.bricks)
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
            if any(not e.settled_in_bin(name,d) for name,d in sorted_before.items()):
                result.success=False; result.reason='previously sorted brick displaced'; break
        return results
