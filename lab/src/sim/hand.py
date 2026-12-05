"""Visible simulated human interference. The contact fingertip moves bricks via MuJoCo.

This is a kinematic, stylized hand, not a biomechanical human or a safety model.
No free-body brick positions are assigned by this module.
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

HAND_NAME = 'interfering_hand'
PARK = np.array([1.5, 0., 1.5])
HAND_KINDS = ('hand_steal', 'hand_rotate', 'hand_occlude', 'hand_repeat', 'neighbor_move')
DISTURBANCE_KINDS = ('nudge', 'slip', 'bin_shift', *HAND_KINDS, 'external_slip', 'sensor_dropout', 'gripper_offset')
EVAL_KINDS = tuple(k for k in DISTURBANCE_KINDS if k != 'gripper_offset')


def _fmt(v: np.ndarray | list[float]) -> str:
    return ' '.join(f'{float(x):.8g}' for x in v)


def add_hand(world: ET.Element, seed: int) -> ET.Element:
    """Add a parked mocap actor; independent RNG does not change any original scenes."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 48017]))
    skin = np.array([[.80,.55,.39],[.63,.37,.24],[.39,.23,.17],[.91,.73,.60],[.22,.31,.44]])[rng.integers(5)]
    sleeve = rng.choice([[.12,.17,.22],[.30,.32,.34],[.16,.27,.39],[.43,.16,.17]], axis=0)
    body = ET.SubElement(world, 'body', name=HAND_NAME, mocap='true', pos=_fmt(PARK))
    def geom(name: str, kind: str, color: np.ndarray, *, collide: bool=False, **attrs: str) -> None:
        ET.SubElement(body, 'geom', name='human_'+name, type=kind, rgba=_fmt([*color,1]),
                      contype='1' if collide else '0', conaffinity='1' if collide else '0',
                      condim='4', friction='.7 .005 .0001', solref='.015 1', group='2', **attrs)
    # +X points along the fingers. Palm is behind and above the contact fingertip.
    geom('palm','ellipsoid',skin,pos='-.052 0 .025',size='.037 .032 .014')
    for i,y in enumerate((-.024,-.008,.008,.024)):
        tip_x=-.005 if i==1 else (-.016 if i==2 else -.028)
        geom(f'finger_{i}','capsule',skin,fromto=_fmt([-.042,y,.025,tip_x,y,.012]),size='.008')
    # One rounded visible finger pad is the actual contact geometry. Other parts
    # are visual only so the large palm/forearm cannot inject huge mocap forces.
    geom('contact_tip','capsule',skin,collide=True,fromto='-.011 -.008 .006 0 -.008 0',size='.007')
    geom('thumb','capsule',skin,fromto='-.062 .021 .024 -.033 .043 .007',size='.011')
    geom('wrist','capsule',skin,fromto='-.082 0 .026 -.124 0 .038',size='.023')
    geom('sleeve','capsule',sleeve,fromto='-.118 0 .038 -.245 0 .065',size='.031')
    return body


@dataclass(frozen=True)
class HandPlan:
    points: np.ndarray  # table-frame fingertip positions
    direction: np.ndarray
    requested_shift: float


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    v=b-a; t=np.clip(np.dot(p-a,v)/max(np.dot(v,v),1e-12),0.,1.)
    return float(np.linalg.norm(p-a-t*v))


def plan_hand(center: np.ndarray, size: np.ndarray, yaw: float,
              obstacles: list[tuple[np.ndarray,float]], rng: np.random.Generator,
              kind: str='hand_steal', preferred: np.ndarray | None=None,
              avoid: np.ndarray | None=None, avoid_clearance: float=.05, inscribed: bool=False) -> HandPlan | None:
    """Find a conservative lateral push corridor inside the training workspace.

    Obstacles are table-frame centers and conservative bounding-circle radii.
    This checks the moving fingertip and target footprint, not full robot reachability.
    """
    center=np.asarray(center,float); size=np.asarray(size,float)
    if kind=='hand_occlude':
        for sign in ((-1.,1.) if center[1]>0 else (1.,-1.)):
            d=np.array([0.,sign]); p=center.copy(); p[2]+=.10
            pts=np.array([p-np.r_[d*.12,0],p,p,p-np.r_[d*.12,0]])
            if avoid is None or not len(avoid) or np.min(np.linalg.norm(interpolate_path(pts,30)[:,None,:]-np.asarray(avoid)[None,:,:],axis=-1))>=avoid_clearance:
                return HandPlan(pts,d,0.)
        return None
    angles=rng.permutation(np.arange(16)*2*np.pi/16)
    choices=[]
    for angle in angles:
        d=np.array([np.cos(angle),np.sin(angle)]); n=np.array([-d[1],d[0]])
        # neighbor_move: roughly toward the target (was >=.65, which with conservative bounding circles left
        # no corridor in 25/25 scenes); any non-backward push still changes the target's surroundings.
        if preferred is not None and np.dot(d,preferred)<.0:continue
        ux=np.array([np.cos(yaw),np.sin(yaw)]); uy=np.array([-ux[1],ux[0]])
        extent=(abs(d@ux)*size[0]+abs(d@uy)*size[1])/2
        lateral=(abs(n@ux)*size[0]+abs(n@uy)*size[1])/2
        off=n*(.60*lateral if kind=='hand_rotate' else 0.)+n*.008 # align pad (local y=-8mm)
        sampled=float(rng.uniform(.035,.065)) if kind!='hand_rotate' else .032
        extra=(.02,) if kind=='neighbor_move' else ()
        # Try the sampled push first, then shorter ones: in cluttered scenes a fixed 3.5-6.5 cm push hit a
        # neighbour in every direction.
        found=None
        for shift in [sampled]+[x for x in (.045,.035,.025,*extra) if x<sampled and kind!='hand_rotate']:
            start=center[:2]-d*(extent+.017)+off
            end=start+d*(shift+.012)
            new=center[:2]+d*shift
            if not (.115<new[0]<.335 and abs(new[1])<.10):continue
            if not (.07<start[0]<.43 and abs(start[1])<.18):continue
            # neighbor_move deliberately brings the pushed brick close to the target: use its inscribed half-width.
            radius=float(min(size[:2])/2 if inscribed else np.linalg.norm(size[:2])/2)
            gaps=[]
            for p,r in obstacles:
                gaps.append(_segment_distance(np.asarray(p)[:2],center[:2],new)-r-radius)
                gaps.append(_segment_distance(np.asarray(p)[:2],start,end)-r-.009)
            gap=min(gaps,default=.15)
            if gap>=.003:found=(gap,shift,start,end);break
        if found is None:continue
        gap,shift,start,end=found
        z=max(.010,center[2]-.003)
        pre=np.r_[start,z]; post=np.r_[end,z]
        # Start high above the outside of the target, lower, contact, lift, depart.
        points=np.array([pre-np.r_[d*.11,-.11],pre+[0,0,.065],pre,post,post+[0,0,.065],post-np.r_[d*.11,-.11]])
        if avoid is not None and len(avoid):
            # Keep the whole hand path (palm sits behind/above the fingertip keyframes) clear of the arm.
            path=interpolate_path(points,30)
            clear=float(np.min(np.linalg.norm(path[:,None,:]-np.asarray(avoid)[None,:,:],axis=-1)))
            if clear<avoid_clearance:continue
            gap=min(gap,clear)
        choices.append((gap,HandPlan(points,d,shift)))
    return max(choices,key=lambda p:p[0])[1] if choices else None


def interpolate_path(points: np.ndarray, fps: int, speed: float=.15) -> np.ndarray:
    """Bound the actor speed between keyframes (including smooth segment ends)."""
    frames=[points[0]]
    for a,b in zip(points[:-1],points[1:]):
        n=max(1,int(np.ceil(1.5*np.linalg.norm(b-a)*fps/speed)))
        if np.allclose(a,b):n=max(n,int(fps*.4))
        for t in np.linspace(0,1,n+1)[1:]:frames.append(a+(b-a)*(t*t*(3-2*t)))
    return np.asarray(frames)


class HandActor:
    """Time-stepped, physically contacting simulated hand actor."""
    def __init__(self, env, target: str, kind: str, seed: int):
        self.e=env;self.target=target;self.kind=kind;self.rng=np.random.default_rng(seed)
        self.mocap=int(env.model.body_mocapid[env.model.body(HAND_NAME).id]);self.plan=None
        self.frames=np.empty((0,3));self.index=0;self.origin=None;self.yaw0=0.;self.contacts=0;self.robot_contacts=0;self.active=False;self.finished=False;self.repetitions=0
        self.moved=target;self.shift=0.;self.rotation=0.;self.contact_frames=0

    def start(self) -> bool:
        from src.sim.geometry import footprint
        e=self.e; target=next(b for b in e.rnd.bricks if b.name==self.target); brick=target; preferred=None
        if self.kind=='neighbor_move':
            tz=footprint(e,target)['pos_3d']
            # Not the brick the target is stacked on (pushing it collapses the stack) nor one stacked on it.
            others=[b for b in e.rnd.bricks if b.name!=target.name and not any(e.in_bin(b.name,d) for d in e.rnd.bins)
                    and abs(footprint(e,b)['pos_3d'][2]-tz[2])<.010]
            if not others:return False
            brick=min(others,key=lambda b:np.linalg.norm(e.brick_position(b.name)-e.brick_position(target.name)))
            v=footprint(e,target)['pos_3d'][:2]-footprint(e,brick)['pos_3d'][:2];preferred=v/max(np.linalg.norm(v),1e-8)
        self.moved=brick.name; fp=footprint(e,brick); obstacles=[]
        for b in e.rnd.bricks:
            if b.name!=brick.name and not any(e.in_bin(b.name,d) for d in e.rnd.bins):
                ob=footprint(e,b)
                # A brick the moved one is stacked ON is below the finger/brick push plane: not an obstacle
                # (it blocked every direction in stack scenes).
                if ob['pos_3d'][2]<fp['pos_3d'][2]-.010 and np.linalg.norm(ob['pos_3d'][:2]-fp['pos_3d'][:2])<float(np.linalg.norm(b.size[:2])/2+np.linalg.norm(brick.size[:2])/2):continue
                obstacles.append((ob['pos_3d'],float(np.linalg.norm(b.size[:2])/2)))
        for name in e.rnd.bins:
            obstacles.append((e.rnd.table_rotation.T@e.bin_position(name),max(e.rnd.bin_specs[name]['radius'],.078)))
        # Arm geometry in the table frame (after the teacher has yielded): sampled along every robot body.
        robot=[i for i in range(e.model.nbody) if (n:=e.model.body(i).name) and n!=HAND_NAME and not n.startswith(('brick_','bin_','table','world','inspect','novel'))]
        R=e.rnd.table_rotation.T; pts=[R@e.data.xpos[i] for i in robot]+[R@e.xyz]
        avoid=np.array(pts+[(a+b)/2 for a,b in zip(pts,pts[1:])])  # body origins + link midpoints
        if self.kind=='neighbor_move':
            # The target is the brick we push toward: inscribed clearance (bounding circles left no corridor).
            obstacles=[(p,(float(min(target.size[:2])/2) if np.allclose(p,footprint(e,target)['pos_3d']) else r)) for p,r in obstacles]
        plan=plan_hand(fp['pos_3d'],brick.size,fp['yaw'],obstacles,self.rng,self.kind,preferred,avoid=avoid,inscribed=self.kind=='neighbor_move')
        if plan is None:return False
        self.plan=plan;self.origin=e.brick_position(brick.name);self.yaw0=fp['yaw'];self.frames=interpolate_path(plan.points,e.fps);self.index=0;self.active=True;self.finished=False;self.repetitions+=1
        R=e.rnd.table_rotation@Rotation.from_euler('z',np.arctan2(plan.direction[1],plan.direction[0])).as_matrix()
        e.data.mocap_quat[self.mocap]=np.roll(Rotation.from_matrix(R).as_quat(),1)
        # The actor enters from a raised approach pose; only the hand is positioned.
        e.data.mocap_pos[self.mocap]=e.rnd.table_rotation@self.frames[0];e.hand_goal=e.data.mocap_pos[self.mocap].copy()
        return True

    def tick(self) -> None:
        if not self.active:return
        e=self.e; hand=e.model.body(HAND_NAME).id; target=e.model.body(self.moved).id
        for contact in e.data.contact[:e.data.ncon]:
            ids={int(e.model.geom_bodyid[g]) for g in (contact.geom1,contact.geom2)}
            if hand not in ids:continue
            if target in ids:self.contacts+=1
            other=next(iter(ids-{hand}),None)
            if other is not None:
                name=e.model.body(other).name
                if not (name.startswith(('brick_','bin_')) or name in ('table_frame','world')):self.robot_contacts+=1
        if self.robot_contacts:
            self.close();return
        self.contact_frames+=1
        if self.index<len(self.frames):
            e.hand_goal=e.rnd.table_rotation@self.frames[self.index];self.index+=1;return
        self.close();self.finished=True

    def close(self) -> None:
        from src.sim.geometry import footprint
        if self.origin is not None:
            self.shift+=float(np.linalg.norm(self.e.brick_position(self.moved)[:2]-self.origin[:2])); brick=next(b for b in self.e.rnd.bricks if b.name==self.moved)
            self.rotation+=abs(float((footprint(self.e,brick)['yaw']-self.yaw0+np.pi)%(2*np.pi)-np.pi));self.origin=None
        self.active=False;self.e.hand_goal=None;self.e.data.mocap_pos[self.mocap]=PARK

    def report(self) -> dict:
        return {'hand_contacts':self.contacts,'hand_robot_contacts':self.robot_contacts,'hand_shift_m':self.shift,'hand_rotation_rad':self.rotation,'hand_repetitions':self.repetitions,'hand_active_frames':self.contact_frames,'hand_moved_brick':self.moved}
