"""Build episode-specific MJCF around the unchanged upstream SO-101 link geometry."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from src.common import JOINTS

MAX_BRICKS = 8
SCATTER_CAPACITY = 6

def s(a): return ' '.join(f'{float(v):.8g}' for v in a)
def quat(r): return s(np.roll(r.as_quat(),1))
def add(parent, tag, **kw): return ET.SubElement(parent,tag,{k:str(v) for k,v in kw.items()})
@dataclass
class Brick:
    name: str
    size: np.ndarray
    pos: np.ndarray
    defective: bool
    side: bool
    yaw: float
    fused: bool = False
    kind: str = "duplo"

class Randomizer:
    def __init__(self,cfg,seed,profile='full_dr',held_out=False):
        self.seed=seed; self.c=cfg; self.r=np.random.default_rng(seed); self.physics_rng=np.random.default_rng(np.random.SeedSequence([seed,2026])); self.dr=profile=='full_dr'; self.held=held_out
    def u(self, bounds): return self.physics_rng.uniform(*bounds) if self.dr else sum(bounds)/2
    def jitter(self, scale, n): return self.physics_rng.uniform(-scale,scale,n) if self.dr else np.zeros(n)
    def scatter_kinds(self, n: int) -> list[str]:
        """Shape per scattered brick: weighted draw from brick.kinds (src/sim/duplo.py catalogue).

        With only the two box bricks and balanced_sizes, 2x2 / 2x4 alternate (shuffled) as before.
        """
        from src.sim.duplo import SHAPES
        b=self.c['brick']; r=self.r
        kinds=b.get('kinds') or {'brick_2x2':1.,'brick_2x4':1.}
        unknown=set(kinds)-set(SHAPES)
        if unknown: raise ValueError(f'unknown brick kinds {sorted(unknown)}')
        names=sorted(kinds)
        if b.get('balanced_sizes',True) and set(names)=={'brick_2x2','brick_2x4'}:
            out=np.array([('brick_2x2','brick_2x4')[i%2] for i in range(n)]); r.shuffle(out); return [str(k) for k in out]
        p=np.array([kinds[k] for k in names],float); p/=p.sum()
        return [str(k) for k in r.choice(names,size=n,p=p)]

    def scatter_layout(self, n: int, slots: np.ndarray) -> list[tuple[str, np.ndarray, float]]:
        """Sizes, jittered slot positions and yaws for scattered bricks, rejection-sampled for jaw clearance.

        Sizes are balanced (2x2 / 2x4 alternate, shuffled) unless brick.balanced_sizes is false.
        Each brick keeps its slot identity; jitter and yaw are resampled until every footprint pair
        keeps brick.min_clearance (room for the open jaws). The whole scene is retried with shrinking
        jitter; the final fallback is the legacy layout (no jitter, 2x4 near pi/2), which always fits.
        """
        from src.perception.scene_graph import xy_gap
        b=self.c['brick']; r=self.r
        jitter=float(b['scatter_jitter']); clearance=float(b.get('min_clearance',.018))
        full_yaw=b.get('scatter_yaw','full')=='full'
        from src.sim.duplo import SHAPES
        kinds=self.scatter_kinds(n); sizes=[SHAPES[k].size for k in kinds]
        idxs=[1 if size[0]>1.3*size[1] else 0 for size in sizes]

        def legacy_yaw(idx):
            return float(r.uniform(-.22,.22)+np.pi/2) if idx==1 else float(r.uniform(-np.pi,np.pi))

        for scale in (1.,1.,.75,.75,.5,.5,.25,0.):
            placed=[]
            for i in range(n):
                size=sizes[i]
                for _ in range(25):
                    xy=slots[i]+r.uniform(-1,1,2)*jitter*scale
                    xy[0]=np.clip(xy[0],*b.get('scatter_x_range',(-np.inf,np.inf)))
                    yaw=float(r.uniform(-np.pi,np.pi)) if full_yaw else legacy_yaw(idxs[i])
                    node={'pos_3d':np.r_[xy,0.],'size_3d':size,'yaw':yaw}
                    if all(xy_gap(node,other)>=clearance for other in placed):
                        placed.append(node); break
                else:
                    break
            if len(placed)==n:
                return [(kinds[i],placed[i]['pos_3d'][:2].copy(),placed[i]['yaw']) for i in range(n)]
        return [(kinds[i],np.asarray(slots[i],float).copy(),legacy_yaw(idxs[i])) for i in range(n)]

    def build(self, path, task, *, brick_count=None, include_novel_objects: bool=False, include_hand: bool=False, scenario: str|None=None):
        c=self.c; r=self.r; b=c['brick']; rob=c['robot']; dr=c['randomization']; root=ET.parse(path).getroot()
        root.find('compiler').set('meshdir',str(path.parent/'assets'))
        opt=root.find('option'); opt.set('timestep',str(c['physics_dt'])); opt.set('gravity',s([0,0,-9.81*(1+self.jitter(dr['gravity_fraction'],1)[0])]))
        flag=opt.find('flag')
        if flag is None: flag=add(opt,'flag')
        flag.set('multiccd','enable')
        # MuJoCo 3.3 native CCD misses mesh-vs-thin-box contact: hull bricks (slopes/curves) dropped into
        # a box bin's 4 mm base sink through it and wedge on the table. libccd resolves it; box bricks are
        # unaffected (analytic box colliders).
        flag.set('nativeccd','disable')
        world=root.find('worldbody'); top=c['cameras']['top']; side=c['cameras']['inspect']
        # Randomize table tilt while retaining the arm base in the world frame.
        tilt=Rotation.from_euler('xy',self.jitter(dr['table_tilt_deg'],2),degrees=True)
        self.table_rotation=tilt.as_matrix()
        table=add(world,'body',name='table_frame',quat=quat(tilt))
        contact=dict(condim='4', friction=s([(b['table_friction'][0] if self.held and self.dr else self.u(b['table_friction'])),.005,.0001]),solref=s([self.u(b['solref_time']),1]),solimp=s([.9,.95,self.u(b['solimp_width'])]))
        add(table,'geom',priority='1',name='table',type='box',pos='0.25 0 -0.018',size='.30 .29 .018',rgba='.63 .65 .67 1',**contact)
        for p in ([0.1,-.2,.65],[.42,.25,.5]):
            v=self.u(dr['light_scale']); add(world,'light',pos=s(p),diffuse=s([v]*3),dir='0 0 -1',directional='false')
        camera_tilt=Rotation.from_euler('xy',self.jitter(c['cameras'].get('top_tilt_deg',0),2),degrees=True); axes=camera_tilt.apply(np.array(top['xyaxes']).reshape(2,3)).ravel()
        add(world,'camera',name='top',pos=s(np.array(top['pos'])+self.jitter(c['cameras']['jitter_m'],3)),xyaxes=s(axes),fovy=top['fovy'])
        if 'xyaxes' in side:
            # Fixed measured orientation (real kit calibration), with the same small pose randomization as top.
            side_tilt=Rotation.from_euler('xy',self.jitter(c['cameras'].get('top_tilt_deg',0),2),degrees=True); side_axes=side_tilt.apply(np.array(side['xyaxes']).reshape(2,3)).ravel()
            add(world,'camera',name='inspect',pos=s(np.array(side['pos'])+self.jitter(c['cameras']['jitter_m'],3)),xyaxes=s(side_axes),fovy=side['fovy'])
        else:
            target=add(world,'body',name='inspect_target',pos=s(side['target']))
            add(world,'camera',name='inspect',mode='targetbody',target=target.get('name'),pos=s(np.array(side['pos'])+self.jitter(c['cameras']['jitter_m'],3)),fovy=side['fovy'])
        wrist=root.find(".//camera[@name='wrist_cam']"); wrist.set('name','wrist'); wcfg=c['cameras'].get('wrist',{})
        wpos=np.array(wcfg['pos'],float) if 'pos' in wcfg else np.fromstring(wrist.get('pos'),sep=' ')
        wrist.set('pos',s(wpos+self.jitter(c['cameras']['jitter_m'],3)))
        if 'quat' in wcfg: wrist.set('quat',s(wcfg['quat']))
        if 'fovy' in wcfg: wrist.set('fovy',str(wcfg['fovy']))
        for inertial in world.findall('.//inertial'):
            scale=1+self.jitter(dr['link_mass_fraction'],1)[0]; inertial.set('mass',str(float(inertial.get('mass'))*scale))
            for k in ('fullinertia','diaginertia'):
                if k in inertial.attrib: inertial.set(k,s(np.fromstring(inertial.get(k),sep=' ')*scale))
        for joint in world.findall('.//joint'):
            if joint.get('name') in JOINTS:
                for k in ('damping','armature','frictionloss'): joint.set(k,str(self.u(rob[k])))
        for a in root.find('actuator'):
            if a.get('name') in JOINTS:
                f=self.u(rob['jaw_torque' if a.get('name')=='gripper' else 'arm_torque']); a.set('forcerange',s([-f,f])); a.set('forcelimited','true'); a.set('kp',str(self.u(rob['kp']))); a.set('kv',str(self.u(rob['kv'])))
        for g in world.findall('.//geom'):
            if g.get('class') in ('collision_gripper','collision_gripper_mesh'):
                g.set('condim','4'); g.set('priority','2'); g.set('friction',s([(b['jaw_friction'][0] if self.held and self.dr else self.u(b['jaw_friction'])),.005,.0001])); g.set('solref',contact['solref']); g.set('solimp',contact['solimp'])
        gripper=c.get('gripper',{})
        if gripper.get('model','rigid')=='flex':
            from src.sim.gripper import add_flex_pads
            add_flex_pads(root,gripper['flex'],self.u)
        elif gripper.get('model','rigid')!='rigid':
            raise ValueError(f"unknown gripper model {gripper.get('model')!r}")
        brick_contact={**contact,'friction':s([self.u(b['brick_friction']),.005,.0001])}
        self.bins={}; self.bin_specs={}; half=np.array(c['bins']['inner_half']); t=.004
        labels=[('good',[.08,.68,.22]),('reject',[.75,.10,.12])]
        if c['bins'].get('structural_bin'): labels.append(('structural',[.88,.55,.08]))
        if c['bins'].get('random_colors'):
            # Bins are identified by the overlay circle only (never by their own color): draw each bin's
            # color independently per episode so good/reject never correlates with a hue.
            import colorsys
            cr=np.random.default_rng(np.random.SeedSequence([int(self.seed),77]))  # separate stream: scene layouts stay seed-identical
            labels=[(label,list(colorsys.hsv_to_rgb(cr.uniform(0,1),cr.uniform(.15,.9),cr.uniform(.3,.9)))) for label,_ in labels]
        swap=r.random()<c['bins'].get('swap_probability',0.0)
        for label,col in labels:
            name='bin_'+label; xy=np.array(c['bins'][label+'_center'])+r.uniform(-c['bins']['jitter'],c['bins']['jitter'],2)
            if label!='structural':
                xy[0]=r.uniform(*c['bins']['perimeter_x']); xy[1]*=-1 if swap else 1
            if self.held and label!='structural': xy[0]+=.015
            self.bins[name]=xy; binbody=add(world,'body',name=name,mocap='true',pos=s(tilt.apply([*xy,0])),quat=quat(tilt))
            bowl=bool(r.random()<c['bins']['bowl_probability']) or label=='structural'; wall=c['bins']['bowl_rim_height'] if bowl else c['bins']['wall_height']; radius=c['bins']['bowl_radius']; self.bin_specs[name]={'kind':'bowl' if bowl else 'box','radius':radius,'rim':wall+.004}
            if bowl:
                # Flat-bottomed, circular receptacle with a 16-facet collision rim.
                add(binbody,'geom',name=name+'_base',priority='1',type='cylinder',pos='0 0 .002',size=s([radius+t,.002]),rgba=s([*col,1]),**contact)
                for j in range(16):
                    angle=2*np.pi*j/16; rad=radius+t/2; pos=[rad*np.cos(angle),rad*np.sin(angle),wall/2+.004]; tangent=(radius+t)*np.tan(np.pi/16)
                    add(binbody,'geom',name=f'{name}_wall{j}',priority='1',type='box',pos=s(pos),size=s([t/2,tangent,wall/2]),quat=quat(Rotation.from_euler('z',angle)),rgba=s([*col,1]),**contact)
            else:
                add(binbody,'geom',name=name+'_base',priority='1',type='box',pos='0 0 .002',size=s([*(half+t),.002]),rgba=s([*col,1]),**contact)
                for axis in (0,1):
                    for sign in (-1,1):
                        p=np.zeros(3); p[axis]=sign*(half[axis]+t/2); p[2]=wall/2+.004; size=np.r_[half+t,wall/2]; size[axis]=t/2
                        add(binbody,'geom',name=f'{name}_wall{axis}_{sign}',priority='1',type='box',pos=s(p),size=s(size),rgba=s([*col,1]),**contact)
        # Task-specific scenes remain available for focused benchmark episodes.
        if scenario is None:
            scenario=str(r.choice(['single','edge','scattered','stack','cluster','double'],p=[.12,.08,.28,.18,.27,.07])) if task in (0,-1) else ('cluster' if task==1 else ('double' if task==3 and r.random()<.35 else str(r.choice(['single','edge','scattered','stack']))))
        elif scenario not in ('single','edge','scattered','stack','cluster','double'):
            raise ValueError(f'unknown scenario {scenario!r}')
        self.scenario=scenario; self.bricks=[]
        n={'single':1,'edge':1,'double':1,'stack':int(r.integers(2,4)),'scattered':int(r.integers(3,7)),'cluster':int(r.integers(4,MAX_BRICKS+1))}[scenario]
        if brick_count is not None:
            if type(brick_count) is not int or not 1 <= brick_count <= SCATTER_CAPACITY:
                raise ValueError(f'expected 1 to {SCATTER_CAPACITY} scattered bricks')
            self.scenario=scenario='scattered'
            n=brick_count
        center=np.array([r.uniform(.225,.245),r.uniform(-.012,.012)]) if scenario!='edge' else np.array([r.uniform(.30,.32),r.uniform(-.035,.035)])
        if c['bins'].get('structural_bin') and scenario=='edge': center[0]=min(center[0],.285)
        # Piles use a near-contact grid with an outward-accessible perimeter. Scatter cells
        # fit even a 2x4 brick at arbitrary yaw without initial interpenetration.
        grid=np.array([[x,y] for x in range(3) for y in range(3)],float)-1
        r.shuffle(grid)
        scatter=np.array([[x,y] for x in b['scatter_x'] for y in b['scatter_y']])
        self.scatter_slots={}
        if c['bins'].get('structural_bin'): scatter[:,0]=np.minimum(scatter[:,0],.29)
        r.shuffle(scatter)
        fused_index=0 if scenario=='double' else (int(r.integers(n)) if scenario=='cluster' and r.random()<.30 else -1)
        layout=self.scatter_layout(n,scatter) if scenario=='scattered' else None
        last_top=0.
        for i in range(MAX_BRICKS):
            active=i<n
            from src.sim.duplo import SHAPES
            shape=SHAPES[layout[i][0]] if layout is not None and active else None
            idx=0 if scenario in ('stack','cluster') else ((1 if shape.size[0]>1.3*shape.size[1] else 0) if shape is not None else int(r.integers(2))); size=np.array(b['sizes'][idx]) if shape is None else shape.size.copy(); double=active and i==fused_index; size[2]=b['double_height'] if double else size[2]
            kind=('cap' if i%2==0 else 'l_bracket') if include_novel_objects and active and scenario in ('single','scattered','edge') and i<2 and not double else (shape.name if shape is not None else 'duplo')
            if kind in ('cap','l_bracket'): shape=None
            if kind=='cap': size=np.array([.032,.032,.022])
            elif kind=='l_bracket': size=np.array([.035,.035,.021])
            xy=center.copy()
            if scenario=='cluster' and active: xy+=grid[i]*.0355
            elif scenario=='scattered' and active:
                self.scatter_slots[f'brick_{i}']=int(np.argmin(np.linalg.norm(np.array([[x,y] for x in b['scatter_x'] for y in b['scatter_y']])-scatter[i],axis=1)))
                xy=layout[i][1].copy()
            if scenario=='scattered' and active:
                yaw=layout[i][2]
            else:
                yaw=0. if scenario in ('cluster','stack') else r.uniform(-np.pi,np.pi)
            z=(last_top if scenario=='stack' else 0)+size[2]/2+.0008; last_top=z+size[2]/2
            defect=double or (task==3 and i==(n-1 if scenario=='stack' else 0)) or (task in (-1,0,4) and r.random()<.40); side_defect=(task==4 and i==(n-1 if scenario=='stack' else 0)) or (task!=3 and bool(r.integers(2)))
            name=f'brick_{i}'; pos=tilt.apply([*xy,z]) if active else np.array([0.,i*.12,-1.])
            # Marks are drawn for box bricks only (novel objects, slopes and curves stay clean).
            if kind not in ('duplo','brick_2x2','brick_2x4'): defect=False;side_defect=False
            if active: self.bricks.append(Brick(name,size,pos,defect,side_defect,yaw,double,kind))
            body=add(world,'body',name=name,pos=s(pos),quat=quat(tilt*Rotation.from_euler('z',yaw)),gravcomp='0' if active else '1'); add(body,'freejoint',name=name+'_free')
            mass=(b['mass_ranges'][idx][1] if self.held and not double else self.u(b['double_mass'] if double else b['mass_ranges'][idx])) if self.dr else (0.03 if double else b['masses'][idx]); color=r.choice(b['colors']) if not self.held else r.choice([[.48,.13,.67],[.13,.72,.72]])
            # Base height excludes 4.7mm studs. Rigid fused double uses one body.
            h=size[2]-.0047
            if shape is not None and shape.profile is not None or kind=='plate_2x4':
                from src.sim.duplo import add_shape
                add_shape(root,body,name,shape,shape.mass*(self.u([.8,1.2]) if self.dr else 1.),color,brick_contact)
            elif kind=='cap':
                add(body,'geom',name=name+'_cap',type='cylinder',size=s([size[0]/2,size[2]/2]),mass=str(mass),rgba=s([*color,1]),**brick_contact)
            elif kind=='l_bracket':
                w=.013; L=size[0]; z=size[2]/2
                add(body,'geom',name=name+'_leg_a',type='box',pos=s([0,-(L-w)/2,0]),size=s([L/2,w/2,z]),mass=str(mass*L/(2*L-w)),rgba=s([*color,1]),**brick_contact)
                add(body,'geom',name=name+'_leg_b',type='box',pos=s([-(L-w)/2,w/2,0]),size=s([w/2,(L-w)/2,z]),mass=str(mass*(L-w)/(2*L-w)),rgba=s([*color,1]),**brick_contact)
            else:
                if double:
                    lower=.019; upper=h-lower
                    for suffix,height,z,shade in [('lower',lower,-size[2]/2+lower/2,1.),('upper',upper,-size[2]/2+lower+upper/2,.83)]:
                        add(body,'geom',name=name+'_shell_'+suffix,type='box',size=s([size[0]/2,size[1]/2,height/2]),pos=s([0,0,z]),mass=str(mass*.96*height/h),rgba=s([*(np.array(color)*shade),1]),**brick_contact)
                else: add(body,'geom',name=name+'_shell',type='box',size=s([size[0]/2,size[1]/2,h/2]),pos=s([0,0,-.00235]),mass=str(mass*.96),rgba=s([*color,1]),**brick_contact)
                count=4 if idx==0 else 8
                for j in range(count):
                    x=(j//2-(count//2-1)/2)*.0159; y=(j%2-.5)*.0159
                    add(body,'geom',name=f'{name}_stud{j}',type='cylinder',size='.005 .00235',pos=s([x,y,size[2]/2-.00235]),mass=str(mass*.04/count),rgba=s([*color,1]),**brick_contact)
            if defect and not double:
                # Non-contact dark capsules, either on visible top or on one side.
                pattern=r.choice(['cross','circle','scratch']); segments=[]
                if pattern=='cross': segments=[((- .009,-.009),(.009,.009)),((-.009,.009),(.009,-.009))]
                elif pattern=='circle':
                    pts=[(.009*np.cos(a),.009*np.sin(a)) for a in np.linspace(0,2*np.pi,13)]; segments=list(zip(pts[:-1],pts[1:]))
                else: segments=[((-.011,-.006),(.008,.003)),((-.006,.007),(.006,-.003))]
                def point(v): return [v[0],size[1]/2+.0002,v[1]*.65-.002] if side_defect else [v[0],v[1],h/2-.00235+.0002]
                for j,(a,d) in enumerate(segments): add(body,'geom',name=f'{name}_mark{j}',type='capsule',fromto=s([*point(a),*point(d)]),size='.00075',mass='0',contype='0',conaffinity='0',rgba='.015 .015 .015 1')
            if not active:
                for g in body.findall('geom'):
                    g.set('contype','0'); g.set('conaffinity','0'); g.set('rgba','0 0 0 0'); g.set('group','5')
        if include_hand:
            from src.sim.hand import add_hand
            add_hand(world,self.seed)
        return ET.tostring(root,encoding='unicode')
