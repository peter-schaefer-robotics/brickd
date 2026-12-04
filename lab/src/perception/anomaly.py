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
        self.model=ov.Core().compile_model(str(path),device); self.score_port=self.model.output(score_output); self.map_port=self.model.output(map_output); self.mean=np.array(mean,np.float32)[:,None,None]; self.std=np.array(std,np.float32)[:,None,None]
        if tuple(self.model.input().shape)!=(1,3,256,256): raise ValueError('expected static 1x3x256x256 model')
    def score(self,crop):
        x=(crop.transpose(2,0,1).astype(np.float32)/255-self.mean)/self.std; result=self.model([x[None]]); return float(np.asarray(result[self.score_port]).ravel()[0]),np.asarray(result[self.map_port]).squeeze()

class AnomalyFusion:
    def __init__(self,runner,frames=5,clean=.25,reject=.65):
        if not 3<=frames<=5 or not clean<reject: raise ValueError('invalid calibration')
        self.runner=runner; self.frames=frames; self.clean=clean; self.reject=reject; self.history=defaultdict(lambda:deque(maxlen=frames))
    def update(self,key,node,rgb,mask,view='top'):
        score,heat=self.runner.score(crop_roi(rgb,mask)); h=self.history[key,view]; h.append(score); median=float(np.median(h)); status='UNKNOWN'
        if len(h)>=3:
            if median>=self.reject: status='REJECT'
            elif median<=self.clean: status='CLEAN_TOP' if view=='top' else 'CLEAN_INSPECT'
        if node['anomaly_status']!='REJECT': node['anomaly_status']=status; node['anomaly_reason']=f'{view} median score {median:.3f} ({len(h)} frames)'
        node['views_seen']=sorted(set(node.get('views_seen',[]))|{view}); return median,heat
