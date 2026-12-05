"""Tight masked crops, optional classical marker baseline, and calibrated OV scores."""
from collections import defaultdict,deque
import cv2
import numpy as np

def crop_roi(rgb,mask,size=256):
    y,x=np.nonzero(mask)
    if not len(x): raise ValueError('empty instance')
    im=rgb[y.min():y.max()+1,x.min():x.max()+1].copy(); m=mask[y.min():y.max()+1,x.min():x.max()+1]; im[~m]=0
    return cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA)

class MarkerBaseline:
    """Heuristic, not Anomalib: dark interior pixels relative to brick luminance."""
    def score(self,crop):
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY); valid=np.any(crop!=0,axis=-1).astype(np.uint8); valid=cv2.erode(valid,np.ones((7,7),np.uint8)).astype(bool)
        if valid.sum()<100: return .5,np.zeros(gray.shape,np.float32)
        med=np.median(gray[valid]); dark=(gray<max(8,med*.40))&valid; score=float(np.clip(dark.sum()/valid.sum()*18,0,1)); return score,dark.astype(np.float32)

class OVAnomaly:
    def __init__(self,path,device='NPU',score_output='pred_score',map_output='anomaly_map',mean=(0,0,0),std=(1,1,1)):
        import openvino as ov
        self.device=device; self.model=ov.Core().compile_model(str(path),device); self.score_port=self.model.output(score_output); self.map_port=self.model.output(map_output); self.mean=np.array(mean,np.float32)[:,None,None]; self.std=np.array(std,np.float32)[:,None,None]
        if tuple(self.model.input().shape)!=(1,3,256,256): raise ValueError('expected static 1x3x256x256 model')
    def score(self,crop):
        x=(crop.transpose(2,0,1).astype(np.float32)/255-self.mean)/self.std; result=self.model([x[None]]); return float(np.asarray(result[self.score_port]).ravel()[0]),np.asarray(result[self.map_port]).squeeze()

class AnomalyFusion:
    def __init__(self,runner,frames=5,clean=.25,reject=.65,quality_guard=False):
        if not 3<=frames<=5 or not clean<reject: raise ValueError('invalid calibration')
        self.quality_guard=quality_guard; self.runner=runner; self.frames=frames; self.clean=clean; self.reject=reject; self.history=defaultdict(lambda:deque(maxlen=frames))
        from src.perception.inspection_planner import CoverageTracker
        self.coverage=CoverageTracker(clean,reject)
    def update(self,key,node,rgb,mask,view='top'):
        crop=crop_roi(rgb,mask)
        if self.quality_guard:
            from src.perception.preprocess import frame_quality
            quality=frame_quality(crop)
            if not quality['accepted']:return .5,np.zeros(crop.shape[:2],np.float32)
        score,heat=self.runner.score(crop)
        from src.perception.preprocess import glare_mask
        glare=glare_mask(crop); valid=np.any(crop,axis=-1)&~glare
        if glare.any():
            heat=cv2.resize(np.asarray(heat,np.float32),(256,256)); heat[~valid]=0
            # Do not silently classify a glare-dominated frame as clean.
            if valid.sum()<.5*np.any(crop,axis=-1).sum(): return .5,heat
            if isinstance(self.runner,MarkerBaseline):
                clean_crop=crop.copy(); clean_crop[glare]=0; score,heat=self.runner.score(clean_crop)
            else:
                # Preserve the calibrated image-score scale. A concentrated glare
                # peak can make a frame inconclusive, never confidently clean.
                masked_score=float(np.quantile(heat[valid],.99))
                if score>=self.reject and masked_score<self.reject:score=(self.clean+self.reject)/2
                else:score=masked_score
        face={'top':'top','inspect_1':'side_a','inspect_-1':'side_b'}.get(view)
        if face is not None:
            quality=self.coverage.observe(key,face,crop,score)
            if not quality and view!='top':return .5,heat
        h=self.history[key,view]; h.append(score); median=float(np.median(h)); status='UNKNOWN'
        if len(h)>=3:
            if median>=self.reject: status='REJECT'
            elif median<=self.clean: status='CLEAN_TOP' if view=='top' else self.coverage.decision(key)[0]
        if node['anomaly_status']!='REJECT': node['anomaly_status']=status; node['anomaly_reason']=f'{view} median score {median:.3f} ({len(h)} frames)'
        node['views_seen']=sorted(set(node.get('views_seen',[]))|{view}); return median,heat

class OracleFusion:
    """Sim-only ground-truth defect labels with the AnomalyFusion interface, for VLA evaluation.

    The sim's MarkerBaseline reads dark pixels as defect marks and, under the oblique top camera's
    shadows, rejects nearly every brick, which would make the evaluation measure the heuristic, not the
    VLA. Top view: a top-face defect -> REJECT (bin known from afar -> COMBINED); a clean brick or a side
    defect -> CLEAN_TOP (-> scripted inspection). Inspect views: REJECT if defective, else CLEAN_INSPECT
    once both sides were seen. Never use this for hardware."""
    runner=None
    def __init__(self,env):
        self.e=env; outer=self
        class Coverage:
            def decision(self,key,required=None):
                faces=outer.faces.get(key,set()); brick=outer.bricks.get(key)
                if brick is not None and brick.defective and faces: return 'REJECT',None
                missing=[f for f in ('side_a','side_b') if f not in faces]
                return ('UNKNOWN',missing[0]) if missing else ('CLEAN_INSPECT',None)
        self.coverage=Coverage(); self.faces={}; self.bricks={}
    def brick(self,node):
        e=self.e; return min(e.rnd.bricks,key=lambda b:np.linalg.norm(e.brick_position(b.name)-node['pos_3d']))
    def update(self,key,node,rgb,mask,view='top'):
        b=self.bricks[key]=self.brick(node)
        if view=='top':
            status='REJECT' if b.defective and not b.side else 'CLEAN_TOP'
        else:
            self.faces.setdefault(key,set()).add({'inspect_1':'side_a','inspect_-1':'side_b'}.get(view,view))
            status=self.coverage.decision(key)[0]
        if node.get('anomaly_status')!='REJECT': node['anomaly_status']=status; node['anomaly_reason']=f'oracle {view}'
        node['views_seen']=sorted(set(node.get('views_seen',[]))|{view}); return (1. if status=='REJECT' else 0.),np.zeros(mask.shape[:2],np.float32)
