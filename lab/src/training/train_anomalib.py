"""Generate real rendered normal/defect crops and train Anomalib inspection models."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from src.common import config

def collect(root,n,seed):
    from src.sim.env import SO101Env
    from src.perception.detector import GTDetector
    from src.perception.anomaly import crop_roi
    root=Path(root)
    for name in ('normal','abnormal'): (root/name).mkdir(parents=True,exist_ok=True)
    e=SO101Env(); counts={'normal':0,'abnormal':0}
    try:
        for i in range(n):
            e.reset(seed=seed+i,options={'task':-1}); labels={b.name:b for b in e.rnd.bricks}
            for cam in ('top','inspect'):
                rgb,_,seg,_,_=e.camera(cam); detections=GTDetector(e.model).detect(seg)
                for d in detections:
                    if d.label not in labels: continue
                    b=labels[d.label]; kind='abnormal' if b.defective else 'normal'
                    # Use exact marker visibility rather than marking an invisible side scratch positive.
                    if b.defective and not b.fused:
                        import mujoco as mj
                        marker_ids=[g for g in range(e.model.ngeom) if e.model.geom(g).name.startswith(d.label+'_mark')]
                        if np.count_nonzero(np.isin(seg[...,0],marker_ids)&(seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM)))<8: continue
                    im=crop_roi(rgb,d.mask); path=root/kind/f'{seed+i}_{cam}_{d.label}.png';
                    if not cv2.imwrite(str(path),im[...,::-1]): raise OSError(path)
                    counts[kind]+=1
    finally: e.close()
    print(counts)

def train(root,output,kind,device,coreset=None):
    from anomalib.data import Folder
    from anomalib.models import EfficientAd,Patchcore
    from anomalib.engine import Engine
    from anomalib.deploy import ExportType
    cfg=config('anomalib_efficientad.yaml')[kind]; transform=None
    if coreset is not None: cfg['coreset_sampling_ratio']=coreset  # CPU: coreset selection time scales with the ratio
    # Crops already 256x256; model preprocessor uses its own normalization.
    data=Folder(name='duplo',root=Path(root),normal_dir='normal',abnormal_dir='abnormal',train_batch_size=cfg['train_batch_size'],eval_batch_size=cfg['eval_batch_size'],num_workers=0)
    model=EfficientAd() if kind=='EfficientAd' else Patchcore(coreset_sampling_ratio=cfg['coreset_sampling_ratio']); engine=Engine(default_root_dir=output,max_epochs=cfg['max_epochs'],accelerator='gpu' if device=='cuda' else 'cpu',devices=1)
    engine.fit(model=model,datamodule=data)
    # Export first (anomalib 2.7 writes no 'best' checkpoint; a failed test must not lose the fitted model).
    path=engine.export(model=model,export_type=ExportType.OPENVINO,export_root=output,input_size=(256,256)); print(path)
    engine.test(model=model,datamodule=data);
if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True); a=sub.add_parser('collect'); a.add_argument('--root',required=True); a.add_argument('--episodes',type=int,default=200); a.add_argument('--seed',type=int,default=7000); a=sub.add_parser('train'); a.add_argument('--root',required=True); a.add_argument('--output',required=True); a.add_argument('--model',choices=['EfficientAd','Patchcore'],default='EfficientAd'); a.add_argument('--device',choices=['cpu','cuda'],default='cpu'); a.add_argument('--coreset',type=float); a=p.parse_args(); collect(a.root,a.episodes,a.seed) if a.cmd=='collect' else train(a.root,a.output,a.model,a.device,a.coreset)
