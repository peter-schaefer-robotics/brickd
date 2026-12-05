"""Shared RGB-D orthographic raster and target conditioning, in robot-base metres."""
import os
from dataclasses import dataclass
import cv2
import numpy as np

TARGET_NAMES=('target_brick_x','target_brick_y','target_brick_z','target_brick_yaw','target_bin_x','target_bin_y','target_bin_z')


def annotate_visible_target(image, mask):
    """Draw a callout at a visible instance mask's center for inspection replay."""
    if mask is None or not np.any(mask):
        return image
    out = image.copy()
    ys, xs = np.nonzero(mask)
    nearest = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
    center = (int(xs[nearest]), int(ys[nearest]))
    h, w = out.shape[:2]
    label = (int(np.clip(center[0] + 22, 8, w - 80)), int(np.clip(center[1] - 22, 21, h - 5)))
    for color, width in (((0, 0, 0), 4), ((30, 255, 65), 2)):
        cv2.line(out, center, (label[0], label[1] + 3), color, width, cv2.LINE_AA)
        cv2.drawMarker(out, center, color, cv2.MARKER_CROSS, 16, width, cv2.LINE_AA)
        cv2.putText(out, 'TARGET', label, cv2.FONT_HERSHEY_SIMPLEX, .53, color, width, cv2.LINE_AA)
    return out
def target_yaw(node) -> float:
    """State yaw of a brick node: 4-fold wrap [-pi/4, pi/4) for squares, 2-fold [-pi/2, pi/2) otherwise."""
    from src.perception.scene_graph import canonical_yaw, yaw_symmetry
    # Detector nodes without a measured footprint fall back to 2-fold (box-brick) symmetry instead of crashing.
    symmetry=node.get('symmetry') or (yaw_symmetry(node['size_3d']) if node.get('size_3d') is not None else 2)
    return canonical_yaw(float(node['yaw']),symmetry)


# Every target bin gets the same blue circle: the VLA follows the marker, never the bin's own color
# or a good/reject label.
TARGET_BIN_COLOR=(35,120,255)
BIN_COLORS={'bin_good':TARGET_BIN_COLOR,'bin_reject':TARGET_BIN_COLOR,'bin_structural':TARGET_BIN_COLOR}
MARKER_JITTER_M=.002  # per-episode overlay + state-coordinate offset (±2 mm; was 4, before that 8)

def hide_disk(image, center, radius, keep=None):
    """Fill a disk with the median colour of the ring just outside it (removes a brick from the top view).
    `keep` (bool mask) protects pixels inside the disk, e.g. the arm above table height."""
    h, w = image.shape[:2]; yy, xx = np.mgrid[:h, :w]; d = np.hypot(xx - center[0], yy - center[1])
    ring = (d > radius) & (d <= radius + 6) & (True if keep is None else ~keep)
    if not ring.any(): return image
    paint = d <= radius
    if keep is not None: paint &= ~keep
    out = image.copy(); out[paint] = np.median(image[ring], axis=0).astype(image.dtype); return out


@dataclass(frozen=True)
class CanonicalView:
    # Base-frame aligned; offset forward to cover the actual SO-101 work surface.
    center: tuple[float,float]=(.24,0.)
    span: float=.4
    pixels: int=256
    def pixel(self,xy):
        xy=np.asarray(xy); return (xy-np.asarray(self.center))*[self.pixels/self.span,-self.pixels/self.span]+(self.pixels-1)/2
    def render(self,rgb,depth,K,T,return_heights=False):
        """2x2 splatting with highest world-Z wins; fill only small empty holes."""
        rgb=np.asarray(rgb); depth=np.asarray(depth); K=np.asarray(K); T=np.asarray(T)
        if rgb.shape!=(*depth.shape,3) or rgb.dtype!=np.uint8 or K.shape!=(3,3) or T.shape!=(4,4): raise ValueError('invalid aligned RGB-D/calibration')
        if depth.shape==(480,640):
            rgb=rgb[::2,::2]; depth=depth[::2,::2]; K=K.copy(); K[:2,:]*=.5
        v,u=np.nonzero(np.isfinite(depth)&(depth>0)); z=depth[v,u].astype(np.float32)
        # Pinhole rays, including nonzero skew; avoid an expensive point-cloud sort.
        A=(T[:3,:3]@np.linalg.inv(K)).astype(np.float32); translation=T[:3,3].astype(np.float32)
        px=(A[0,0]*u.astype(np.float32)+A[0,1]*v.astype(np.float32)+A[0,2])*z+translation[0]
        py=(A[1,0]*u.astype(np.float32)+A[1,1]*v.astype(np.float32)+A[1,2])*z+translation[1]
        pz=(A[2,0]*u.astype(np.float32)+A[2,1]*v.astype(np.float32)+A[2,2])*z+translation[2]
        pix=np.floor(self.pixel(np.c_[px,py])).astype(np.int32); n=self.pixels
        image=np.zeros((n*n,3),np.uint8); heights=np.full(n*n,-np.inf,np.float32); winner=np.full(n*n,-1,np.int32); splats=[]
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            x=pix[:,0]+dx; y=pix[:,1]+dy; valid=(x>=0)&(x<n)&(y>=0)&(y<n); ids=y[valid]*n+x[valid]; idx=np.flatnonzero(valid).astype(np.int32); zz=pz[idx]; np.maximum.at(heights,ids,zz); splats.append((ids,idx,zz))
        for ids,idx,zz in splats:
            keep=zz==heights[ids]; np.maximum.at(winner,ids[keep],idx[keep])
        hit=winner>=0; src=winner[hit]; image[hit]=rgb[v[src],u[src]]
        image=image.reshape(n,n,3); valid=hit.reshape(n,n).astype(np.uint8)
        closed=cv2.morphologyEx(valid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); holes=(closed>0)&(valid==0)
        if holes.any():
            count=cv2.boxFilter(valid.astype(np.float32),-1,(3,3),normalize=False)
            summed=cv2.boxFilter(image.astype(np.float32),-1,(3,3),normalize=False)
            image[holes]=np.rint(summed[holes]/np.maximum(count[holes,None],1)).clip(0,255).astype(np.uint8)
        return (image,heights.reshape(n,n)) if return_heights else image
    def annotate(self,image,target=None,bin_node=None,bin_id=None):
        out=image.copy(); n=self.pixels
        def point(node): return tuple(np.rint(self.pixel(node['pos_3d'][:2])).astype(int))
        if target is not None:
            x,y=point(target); cv2.drawMarker(out,(x,y),(0,0,0),cv2.MARKER_CROSS,19,3,cv2.LINE_8); cv2.drawMarker(out,(x,y),(30,255,65),cv2.MARKER_CROSS,19,1,cv2.LINE_8)
        if bin_node is not None:
            p=point(bin_node); cv2.circle(out,p,10,(0,0,0),4,cv2.LINE_8); cv2.circle(out,p,10,TARGET_BIN_COLOR,2,cv2.LINE_8)
        return out

class PolicyConditioning:
    """Freeze selected pose per skill (even during occlusion); reveal bin after inspection."""
    def __init__(self,view=None, rng=None, modality_augmentation=False, wrist_color_mode="rgb"): self.wrist_color_mode=wrist_color_mode; self.modality_augmentation=modality_augmentation; self.rng=rng; self.view=view or CanonicalView(); self.target=None; self.bin_node=None; self.target_bin_id=None; self.target_brick_id=None; self._marker_state={}; self._coord_offset=None; self._wrist_params=None
    def select(self,graph,target_brick_id=None,target_bin_id=None):
        if target_brick_id is not None and target_brick_id in graph.get('nodes',{}):
            # Nearest other brick: caps the large coordinate error so the marker stays closer to the target.
            me=np.asarray(graph['nodes'][target_brick_id]['pos_3d'])[:2]
            others=[np.linalg.norm(np.asarray(n['pos_3d'])[:2]-me) for k,n in graph['nodes'].items() if k!=target_brick_id]
            self._nearest_other=min(others,default=np.inf)
        self.target_brick_id=target_brick_id; self.target=None if target_brick_id is None else {**graph['nodes'][target_brick_id],'pos_3d':np.asarray(graph['nodes'][target_brick_id]['pos_3d']).copy()}; self.set_bin(graph,target_bin_id)
    def clear_target(self):
        """Drop the brick marker + coords (PLACE phase: the brick is in hand, no stale crosshair)."""
        self.target=None; self.target_brick_id=None
    def set_bin(self,graph,target_bin_id):
        self.target_bin_id=target_bin_id; self.bin_node=None if target_bin_id is None else {**graph['bins'][target_bin_id],'pos_3d':np.asarray(graph['bins'][target_bin_id]['pos_3d']).copy()}
    def retrack(self, graph: dict, threshold: float=.02, carrying: bool=False) -> bool:
        changed=False
        for attr,key,group in (("target",self.target_brick_id,"nodes"),("bin_node",self.target_bin_id,"bins")):
            if attr=="target" and carrying: continue
            old=getattr(self,attr); new=graph.get(group,{}).get(key)
            if old is None or new is None or new.get('missed',0): continue
            if np.linalg.norm(np.asarray(new['pos_3d'])-old['pos_3d'])>threshold:
                setattr(self,attr,{**new,'pos_3d':np.asarray(new['pos_3d']).copy()}); changed=True
        return changed
    def _noisy_marker(self,key,node):
        """Detector-like overlay noise, temporally correlated (was independent per-frame flicker):
        a fixed per-episode offset (calibration error, +-MARKER_JITTER_M) + slow drift (<=1 mm) +
        occasional dropout bursts of 3-10 frames (occlusion / missed detections)."""
        if node is None or self.rng is None: return node
        st=self._marker(key)
        st['drift']=np.clip(.9*st['drift']+self.rng.normal(0,.0003,2),-.001,.001)
        if st['drop']>0: st['drop']-=1; return None
        if self.rng.random()<.02: st['drop']=int(self.rng.integers(2,10)); return None
        p=np.array(node['pos_3d'],copy=True); p[:2]+=st['offset']+st['drift']; return {**node,'pos_3d':p}
    def _marker(self,key):
        st=self._marker_state.get(key)
        if st is None:
            if '_jitter' not in self._marker_state:
                # v2: a fraction of episodes gets a large target/bin coordinate error (SO101_MARKER_BIG_FRAC,
                # SO101_MARKER_BIG_M) while the teacher still grasps the real brick -> the policy must land from the
                # wrist view (the correction a sagging/miscalibrated real servo needs). Default: +-MARKER_JITTER_M always.
                frac=float(os.environ.get('SO101_MARKER_BIG_FRAC',0)); big=float(os.environ.get('SO101_MARKER_BIG_M',.010))
                self._marker_state['_jitter']=big if frac>0 and self.rng.random()<frac else MARKER_JITTER_M
            j=self._marker_state['_jitter']
            if j>MARKER_JITTER_M:
                # (the policy ignores the wrist camera): a large error is a random DIRECTION with a
                # magnitude in [SO101_MARKER_BIG_MIN_M, SO101_MARKER_BIG_M], beyond what the open jaws tolerate, so
                # following the coordinates blindly misses. For the target it is capped at 45% of the distance to the
                # nearest other brick, so the marker never points closer to a distractor than to the target.
                lo=float(os.environ.get('SO101_MARKER_BIG_MIN_M',0.)); hi=j
                if key=='target': hi=min(hi,.45*getattr(self,'_nearest_other',np.inf)); lo=min(lo,hi)
                angle=self.rng.uniform(0,2*np.pi); mag=self.rng.uniform(lo,hi)
                offset=mag*np.array([np.cos(angle),np.sin(angle)])
            else:
                offset=self.rng.uniform(-j,j,2)
            st=self._marker_state[key]={'offset':offset,'drift':np.zeros(2),'drop':0}
        return st
    def prepare(self,obs):
        out={k:v for k,v in obs.items() if k.startswith('observation.')}; target=np.zeros(7,np.float32)
        if self.target is not None:
            target[:4]=[*self.target['pos_3d'],target_yaw(self.target)]
        if self.bin_node is not None: target[4:]=self.bin_node['pos_3d']
        if self.modality_augmentation and self.rng is not None:
            from src.data.augmentation import episode_wrist_params,apply_wrist_params
            if self._coord_offset is None:
                # One per-episode estimate error, SHARED with the overlay's per-episode offset in xy (one detector
                # error drives both the crosshair/circle and the state coords; independent draws disagreed by up to
                # ~10 mm), plus a <=1 mm residual; z/yaw get their own small error.
                tb,bb=self._marker('target')['offset'],self._marker('bin')['offset']; res=lambda n:self.rng.uniform(-.001,.001,n)
                self._coord_offset=np.r_[tb+res(2),self.rng.uniform(-.002,.002),self.rng.uniform(-.03,.03),bb+res(2),self.rng.uniform(-.002,.002)].astype(np.float32)
            # Mask by presence, not by value (a yaw of exactly 0 is valid for stacks/clusters).
            mask=np.r_[np.full(4,self.target is not None),np.full(3,self.bin_node is not None)]
            target=target+np.where(mask,self._coord_offset,0).astype(np.float32)
            if 'observation.images.wrist' in out:
                if self._wrist_params is None: self._wrist_params=episode_wrist_params(self.rng,1. if self.wrist_color_mode=='grayscale' else .15)
                out['observation.images.wrist']=apply_wrist_params(out['observation.images.wrist'],self._wrist_params)
        out['observation.state']=np.concatenate([np.asarray(obs['observation.state'],np.float32),target])
        if 'observation.images.top' in out:
            hide=self.target is not None and self.rng is not None and self._marker_state.get('_jitter',0)>MARKER_JITTER_M and os.environ.get('SO101_HIDE_TARGET_TOP','0')=='1'
            image=self.view.render(out['observation.images.top'],obs['top_depth'],obs['top_K'],obs['top_T'],return_heights=hide)
            if hide:
                # Large-error episodes also hide the true brick in the top view: the disk is centred on the (wrong)
                # MARKER, not the brick, with radius |error| + 40 mm, so it covers the brick without revealing where it
                # is; only pixels at table/brick height are painted (the arm stays visible). Only the wrist camera
                # then shows the true position.
                image,heights=image
                off=np.linalg.norm(self._marker('target')['offset']); centre=np.asarray(self.target['pos_3d'])[:2]+self._marker('target')['offset']
                image=hide_disk(image,self.view.pixel(centre),(off+.040)*self.view.pixels/self.view.span,keep=heights>.08)   # 80 mm: only the arm; noisy brick depth reached >45 mm
            out['observation.images.top']=self.view.annotate(image,self._noisy_marker('target',self.target),self._noisy_marker('bin',self.bin_node),self.target_bin_id)
        return out
