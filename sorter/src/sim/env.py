"""Gymnasium environment with genuine Menagerie rigid-body contact dynamics."""
import os
os.environ.setdefault('MUJOCO_GL','egl' if os.path.exists('/dev/dri/renderD128') else 'osmesa')
import copy
from collections import deque
from pathlib import Path
import gymnasium as gym
import mujoco as mj
import numpy as np
import cv2
from src.common import ROOT,JOINTS,CAMERAS,STATE_DIMS,config,vec
from src.sim.randomizer import Randomizer
from src.sim.telemetry import Telemetry

JAWS=('gripper','moving_jaw_so101_v1')


def jaw_body_map(model) -> dict[int,str]:
    """Body id -> jaw name, including optional compliant pad bodies (src.sim.gripper)."""
    from src.sim.gripper import PAD_BODIES
    out={model.body(name).id:name for name in JAWS}
    for pad,jaw in PAD_BODIES.items():
        try: out[model.body(pad).id]=jaw
        except KeyError: pass
    return out


def bowl_contains(p,R,size,radius):
    """Every footprint corner of the oriented brick lies inside the bowl radius (bin frame).

    The axis-aligned bound norm(|p|+|R|@size/2) is only exact for box bins; for a long brick rotated in a
    bowl it rejects bricks that are physically inside.
    """
    corners=np.array([[sx,sy,sz] for sx in (-.5,.5) for sy in (-.5,.5) for sz in (-.5,.5)])*size
    xy=p[:2]+(corners@np.asarray(R).T)[:,:2]
    return bool(np.max(np.linalg.norm(xy,axis=1))<radius)

class SO101Env(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':30}
    def __init__(self,cfg=None,assets=None,dr_profile='full_dr',telemetry_mode='full_smoothed_force',wrist_color_mode='grayscale',held_out=False,render=True,*,gripper_model=None,cameras=CAMERAS):
        self.cfg=copy.deepcopy(cfg or config())
        if gripper_model is not None: self.cfg.setdefault('gripper',{})['model']=gripper_model
        servo=os.environ.get('SO101_SERVO_DR')   # v2: servo error size; default = full_dr config (+-1.5 deg)
        if servo=='calibrated': self.cfg['robot'].update(zero_offset_deg=.4,backlash_deg=[.15,.4]); self.cfg['randomization']['telemetry_drift']=.003
        elif servo=='uncal1': self.cfg['robot'].update(zero_offset_deg=1.,backlash_deg=[.3,.8]); self.cfg['randomization']['telemetry_drift']=.006
        # 'real' (2026-12-05): per-joint command-vs-reached error left on the real follower after a pose-dependent sag model
        # (68 Build episodes, static frames: residual std 0.40/0.66/0.53/0.57 deg pan/lift/elbow/wrist_flex -> uniform +-sqrt(3)*std).
        elif servo=='real': self.cfg['robot'].update(zero_offset_deg=[.7,1.15,.9,1.,.8,1.],backlash_deg=[[.1,.4]]*6)
        self.cameras=tuple(cameras); self.assets=Path(assets or ROOT/'assets/so101/menagerie/so101.xml'); self.profile=dr_profile; self.telemetry_mode=telemetry_mode; self.wrist_color_mode=wrist_color_mode; self.held_out=held_out; self.render_enabled=render
        if not self.assets.is_file(): raise FileNotFoundError(f'{self.assets}; run python assets/so101/fetch.py')
        self.renderer=None; self.model=None; self.model_key=None; self.fps=self.cfg['fps']; self.h=self.cfg['height']; self.w=self.cfg['width']; self.task=0
        self.observation_space=gym.spaces.Dict({'observation.state':gym.spaces.Box(-np.inf,np.inf,(STATE_DIMS[telemetry_mode],),np.float32),**({'observation.images.'+k:gym.spaces.Box(0,255,(self.h,self.w,3),np.uint8) for k in CAMERAS} if render else {}),**({'top_depth':gym.spaces.Box(0,np.inf,(self.h,self.w),np.float32), 'top_K':gym.spaces.Box(-np.inf,np.inf,(3,3),np.float64), 'top_T':gym.spaces.Box(-np.inf,np.inf,(4,4),np.float64)} if render else {})})
        self.action_space=gym.spaces.Box(np.array([-1.91986,-1.74533,-1.69,-1.65806,-2.74385,-.17453],np.float32),np.array([1.91986,1.74533,1.69,1.65806,2.84121,1.74533],np.float32))
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed); self.close(); self.task=(options or {}).get('task',0); self.seed_value=int(seed if seed is not None else self.np_random.integers(2**31)); self.rnd=Randomizer(self.cfg,self.seed_value,self.profile,self.held_out)
        xml=self.rnd.build(self.assets,self.task,brick_count=(options or {}).get('brick_count'),include_novel_objects=(options or {}).get('include_novel_objects',False),include_hand=(options or {}).get('include_hand',False),scenario=(options or {}).get('scenario'),brick_xy=(options or {}).get('brick_xy')); key=(self.seed_value,self.task,self.profile,self.held_out,xml)
        # Repeated identical seeds reuse the compiled model. New geometry/inertial
        # randomization is compiled to preserve MuJoCo collision BVH correctness.
        if self.model_key!=key:
            self.model=mj.MjModel.from_xml_string(xml); self.model_key=key
            # Disable offscreen MSAA so NVIDIA EGL never blends 24-bit integer
            # segmentation IDs across silhouette edges.
            self.model.vis.quality.offsamples=0
        self.data=mj.MjData(self.model); self.gravity_data=mj.MjData(self.model)
        m=self.model; self.jaw_bodies=jaw_body_map(m); self.jids=np.array([m.joint(n).id for n in JOINTS]); self.qidx=m.jnt_qposadr[self.jids]; self.vidx=m.jnt_dofadr[self.jids]; self.aidx=np.array([m.actuator(n).id for n in JOINTS]); self.limits=m.actuator_ctrlrange[self.aidx].copy(); self.site=m.site('gripperframe').id
        self.data.qpos[self.qidx]=np.clip(self.cfg['robot']['home'],*self.limits.T); self.target=self.q.copy(); self.applied=self.q.copy(); self.data.ctrl[self.aidx]=self.applied
        r=self.rnd.r; rob=self.cfg['robot']; dr=self.cfg['randomization']; randomized=self.profile=='full_dr'; zero=np.asarray(rob['zero_offset_deg'],float); self.deadzone=np.deg2rad(r.uniform(*np.asarray(rob['backlash_deg'],float).T,6)) if randomized else np.zeros(6); self.offset=np.deg2rad(r.uniform(-zero,zero,6)) if randomized else np.zeros(6);  delay=int(r.integers(rob['latency_frames'][0],rob['latency_frames'][1]+1)) if randomized else 0; self.commands=deque([self.target.copy()]*(delay+1),maxlen=delay+1)
        self.telemetry=Telemetry(delay=dr['telemetry_delay'] if randomized else 0,noise=dr['telemetry_noise'] if randomized else 0,drift=dr['telemetry_drift'] if randomized else 0,rng=r)
        mj.mj_forward(m,self.data)
        for _ in range(round(.35/m.opt.timestep)): mj.mj_step(m,self.data)
        self.hand_goal=None; self.sensor_dropout_until=-1; self.start_time=self.data.time; self.frame=0; self.update_state()
        if self.render_enabled: self.renderer=mj.Renderer(m,height=self.h,width=self.w)
        return self.observe(),{'seed':self.seed_value,'scenario':self.rnd.scenario}
    @property
    def q(self): return self.data.qpos[self.qidx].copy()
    @property
    def xyz(self): return self.data.site_xpos[self.site].copy()
    def update_state(self):
        gd=self.gravity_data; gd.qpos[:]=self.data.qpos; gd.qvel[:]=0; mj.mj_forward(self.model,gd)
        self.raw_torque=self.data.qfrc_actuator[self.vidx].copy(); self.gravity=gd.qfrc_bias[self.vidx].copy(); self.full_state=self.telemetry.update(self.q,self.target,self.raw_torque,self.gravity); self.state=self.full_state[:STATE_DIMS[self.telemetry_mode]]
    def step(self,action,*,observe=True):
        action=vec(action); self.target=np.clip(action,*self.limits.T); self.commands.append(self.target.copy()); requested=self.commands[0]+self.offset
        delta=requested-self.applied; delta=np.sign(delta)*np.maximum(abs(delta)-self.deadzone,0); speed=self.cfg['robot']['max_velocity_rad_s']/self.fps; self.applied=np.clip(self.applied+np.clip(delta,-speed,speed),*self.limits.T); self.data.ctrl[self.aidx]=self.applied
        self.frame+=1; end=self.start_time+self.frame/self.fps
        hand_mocap=None; initial=None
        if self.hand_goal is not None:
            from src.sim.hand import HAND_NAME
            hand_mocap=int(self.model.body_mocapid[self.model.body(HAND_NAME).id]);initial=self.data.mocap_pos[hand_mocap].copy();t0=self.data.time
        while self.data.time+self.model.opt.timestep/2<end:
            if hand_mocap is not None:
                frac=np.clip((self.data.time+self.model.opt.timestep-t0)/max(end-t0,1e-9),0.,1.)
                self.data.mocap_pos[hand_mocap]=initial+(self.hand_goal-initial)*frac
            mj.mj_step(self.model,self.data)
        self.update_state()
        observation=self.observe() if observe else {'observation.state':self.state.copy()}
        return observation,0.,False,False,{'time':self.frame/self.fps,'raw_torque':self.raw_torque.copy(),'xyz':self.xyz}
    def observe(self, *, top_capture=None):
        obs={'observation.state':self.state.copy()}
        if self.renderer is not None:
            for k in self.cameras:
                if k=='top' and top_capture is not None:
                    continue
                self.renderer.update_scene(self.data,camera=k); im=self.renderer.render().copy()
                if k=='wrist' and self.wrist_color_mode=='grayscale': im=np.repeat(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)[...,None],3,axis=-1)
                obs['observation.images.'+k]=im
            if top_capture is None:
                self.renderer.update_scene(self.data,camera='top'); self.renderer.enable_depth_rendering()
                try: obs['top_depth']=self.renderer.render().copy()
                finally: self.renderer.disable_depth_rendering()
                obs['top_K'],obs['top_T']=self.camera_calibration('top')
            else:
                rgb,depth,_,K,T=top_capture
                obs.update({'observation.images.top':rgb,'top_depth':depth,'top_K':K,'top_T':T})
            if self.profile=='full_dr':
                d=obs['top_depth']; c=self.cfg['cameras']; r=self.rnd.r; d[:]=np.maximum(0,d+r.normal(0,c['depth_noise_m'],d.shape)); d[r.random(d.shape)<c['depth_dropout']]=0
        if self.frame<self.sensor_dropout_until and 'observation.images.wrist' in obs:
            # Sensor-only corruption, never modify watchdog telemetry or physics.
            obs['observation.images.wrist']=np.zeros_like(obs['observation.images.wrist'])
        return obs
    def camera(self,name='top',noise=True):
        if self.renderer is None: raise RuntimeError('rendering disabled')
        self.renderer.update_scene(self.data,camera=name); rgb=self.renderer.render().copy(); self.renderer.enable_depth_rendering()
        try: depth=self.renderer.render().copy()
        finally: self.renderer.disable_depth_rendering()
        self.renderer.enable_segmentation_rendering()
        try: seg=self.renderer.render().copy()
        finally: self.renderer.disable_segmentation_rendering()
        if noise and self.profile=='full_dr':
            c=self.cfg['cameras']; r=self.rnd.r; depth+=r.normal(0,c['depth_noise_m'],depth.shape).astype(depth.dtype); depth[r.random(depth.shape)<c['depth_dropout']]=0
        K,T=self.camera_calibration(name)
        return rgb,depth,seg,K,T
    def camera_calibration(self,name='top'):
        cam=self.model.camera(name).id; f=self.h/(2*np.tan(np.deg2rad(self.model.cam_fovy[cam])/2)); K=np.array([[f,0,(self.w-1)/2],[0,f,(self.h-1)/2],[0,0,1]])
        T=np.eye(4); T[:3,:3]=self.data.cam_xmat[cam].reshape(3,3)@np.diag([1,-1,-1]); T[:3,3]=self.data.cam_xpos[cam]
        return K,T
    def brick_position(self,name): return self.data.body(name).xpos.copy()
    def bin_position(self,name): return self.data.body(name).xpos.copy()
    def in_bin(self,name,destination):
        center=self.brick_position(name); p=self.rnd.table_rotation.T@(center-self.bin_position(destination)); half=np.array(self.cfg['bins']['inner_half']); brick=next(b for b in self.rnd.bricks if b.name==name); R=self.rnd.table_rotation.T@self.data.body(name).xmat.reshape(3,3); extent=abs(R)@(brick.size/2); bottom=p[2]-extent[2]; bid=self.model.body(name).id; speed=np.linalg.norm(self.data.cvel[bid]); spec=self.rnd.bin_specs[destination]; inside=(bowl_contains(p,R,brick.size,spec['radius']+.001) if spec['kind']=='bowl' else np.all(abs(p[:2])+extent[:2]<half+.001)); return bool(inside and -.004<bottom<spec['rim']+.065 and speed<.12)
    def settled_in_bin(self,name,destination):
        """Require a released brick and a contact path to the receptacle."""
        if not self.in_bin(name,destination):
            return False
        brick_id=self.model.body(name).id
        bin_id=self.model.body(destination).id
        jaws=set(self.jaw_bodies)
        containing={self.model.body(brick.name).id for brick in self.rnd.bricks
                    if self.in_bin(brick.name,destination)}
        # Invisible drop spot (only the blue circle): no receptacle geometry, the brick rests on the table itself.
        support={self.model.geom_bodyid[self.model.geom('table').id]} if self.rnd.bin_specs.get(destination,{}).get('invisible') else {bin_id}
        contacts=[tuple(int(self.model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                  for c in self.data.contact[:self.data.ncon] if c.dist<=0.0005]
        if any(brick_id in pair and not jaws.isdisjoint(pair) for pair in contacts):
            return False
        while True:
            reachable={b for a,b in contacts if a in support and b in containing}
            reachable.update(a for a,b in contacts if b in support and a in containing)
            if brick_id in reachable:
                return True
            if reachable<=support:
                return False
            support.update(reachable)
    def close(self):
        if self.renderer is not None: self.renderer.close(); self.renderer=None
    def render(self): return self.camera('top',noise=False)[0]
