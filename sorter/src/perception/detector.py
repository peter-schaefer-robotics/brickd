"""Instance mask backends. OpenVINO accepts an explicit, postprocessed export contract."""
from dataclasses import dataclass
import numpy as np
import cv2
@dataclass
class Detection:
    label: str
    mask: np.ndarray
    score: float=1.
    source_id: str|None=None

class GTDetector:
    def __init__(self,model): self.model=model
    def detect(self,seg):
        import mujoco as mj
        masks={}
        for gid in np.unique(seg[...,0][seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM)]):
            if gid<0: continue
            name=self.model.geom(int(gid)).name
            label=None
            if name.startswith('brick_'): label='_'.join(name.split('_')[:2])
            elif name.startswith('bin_good'): label='bin_good'
            elif name.startswith('bin_reject'): label='bin_reject'
            elif name.startswith('bin_structural'): label='bin_structural'
            if label:
                mask=(seg[...,0]==gid)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM)); masks[label]=masks.get(label,np.zeros(seg.shape[:2],bool))|mask
        return [Detection(k,v,1.,k) for k,v in masks.items() if v.sum()>=12]

class OVDetector:
    """Use static RGB NCHW float [0,1] and masks/scores/labels outputs after NMS.

    For raw YOLO/RF-DETR use the respective native adapter or export a wrapper.
    """
    def __init__(self,model,device='NPU',labels=('brick','bin_good','bin_reject','bin_structural'),threshold=.4):
        import openvino as ov
        self.device=device; self.compiled=ov.Core().compile_model(str(model),device); self.labels=labels; self.threshold=threshold
        self.h,self.w=map(int,self.compiled.input().shape[-2:]); self.outputs={name:self.compiled.output(name) for name in ('masks','scores','labels')}
    def detect(self,rgb):
        x=cv2.resize(rgb,(self.w,self.h)).transpose(2,0,1)[None].astype(np.float32)/255; r=self.compiled([x]); masks=np.asarray(r[self.outputs['masks']]); scores=np.asarray(r[self.outputs['scores']]); labels=np.asarray(r[self.outputs['labels']]); out=[]
        for m,s,l in zip(masks.reshape(-1,*masks.shape[-2:]),scores.ravel(),labels.ravel()):
            if s>=self.threshold and 0<=int(l)<len(self.labels):
                mask=cv2.resize(m.astype(np.float32),(rgb.shape[1],rgb.shape[0]))>.5
                if mask.any(): out.append(Detection(self.labels[int(l)],mask,float(s)))
        return out

class YOLODetector:
    """Ultralytics segmentation export, including OpenVINO model directories."""
    def __init__(self,model,device='intel:npu',threshold=.4):
        from ultralytics import YOLO
        self.model=YOLO(str(model),task='segment'); self.device=device; self.threshold=threshold
    def detect(self,rgb):
        r=self.model.predict(rgb[...,::-1].copy(),device=self.device,conf=self.threshold,retina_masks=True,verbose=False)[0]
        if r.masks is None: return []
        return [Detection(r.names[int(c)],cv2.resize(m.astype(np.float32),(rgb.shape[1],rgb.shape[0]))>.5,float(s)) for m,c,s in zip(r.masks.data.cpu().numpy(),r.boxes.cls.cpu().numpy(),r.boxes.conf.cpu().numpy())]

class RFDETRDetector:
    """Raw RF-DETR segmentation IR (batch=1), decode sigmoid logits on CPU.

    Class IDs must match the training/export metadata (including any background ID).
    """
    def __init__(self,path,labels,device='NPU',threshold=.45,background_ids=(),max_instances=30):
        import openvino as ov
        self.device=device; self.model=ov.Core().compile_model(str(path),device); self.h,self.w=map(int,self.model.input().shape[-2:]); self.labels=dict(labels); self.threshold=threshold; self.background_ids=set(background_ids); self.max_instances=max_instances
    def detect(self,rgb):
        from scipy.special import expit
        x=cv2.resize(rgb,(self.w,self.h)).astype(np.float32)/255; x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32); outputs=self.model([x.transpose(2,0,1)[None]])
        def port(*names):
            for p in self.model.outputs:
                if set(p.get_names())&set(names): return np.asarray(outputs[p])
            raise ValueError(f'RF-DETR output not found: {names}')
        logits=port('labels','pred_logits')[0]; masks=port('masks','pred_masks')[0]; scores=expit(logits); out=[]
        for c in self.background_ids:
            if c<scores.shape[1]: scores[:,c]=0
        classes=scores.argmax(-1); confidence=scores.max(-1)
        for i in np.argsort(confidence)[::-1][:self.max_instances]:
            c=int(classes[i]); score=float(confidence[i]);
            if score<self.threshold or c not in self.labels: continue
            mask=cv2.resize(masks[i].squeeze().astype(np.float32),(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)>0
            if mask.sum()<12: continue
            if any(d.label==self.labels[c] and np.count_nonzero(d.mask&mask)/max(1,np.count_nonzero(d.mask|mask))>.75 for d in out): continue
            out.append(Detection(self.labels[c],mask,score))
        return out
