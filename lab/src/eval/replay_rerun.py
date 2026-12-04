"""Live simulation Rerun recording: synchronize camera, OBB, heatmap and telemetry."""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from src.common import CAMERAS,JOINTS

def replay(seed,task,output,inspect_target=False,profile='full_dr'):
    import rerun as rr
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    from src.perception.scene_graph import SceneGraph
    from src.perception.detector import GTDetector
    from src.perception.canonical_view import annotate_visible_target
    from src.perception.anomaly import AnomalyFusion,MarkerBaseline
    from src.control.fsm import ScanFSM
    e=SO101Env(dr_profile=profile); obs,_=e.reset(seed=seed,options={'task':task}); graph=SceneGraph(); fusion=AnomalyFusion(MarkerBaseline()); fsm=ScanFSM(); rr.init('SO101 lab'); rr.save(output)
    detector=GTDetector(e.model)
    def log(row):
        rr.set_time('simulation',sequence=e.frame)
        for k in CAMERAS: rr.log('camera/'+k,rr.Image(row['observation.images.'+k]))
        if inspect_target:
            image=row['observation.images.inspect']
            target=teacher.conditioning.target_brick_id
            if target is not None:
                _,_,seg,_,_=e.camera('inspect',noise=False)
                mask=next((det.mask for det in detector.detect(seg) if det.source_id==target),None)
                image=annotate_visible_target(image,mask)
            rr.log('camera/inspect_target',rr.Image(image))
        rgb,depth,seg,K,T=e.camera('top'); g=graph.update(detector.detect(seg),depth,K,T); rr.log('camera/top_depth',rr.DepthImage(depth,meter=1.0)); rr.log('world/tcp',rr.Points3D([e.xyz],radii=.008))
        for key,node in g['nodes'].items():
            if node['missed']: continue
            score,heat=fusion.update(key,node,rgb,node['mask']); yaw=node['yaw']; q=Rotation.from_euler('z',yaw).as_quat(); rr.log('world/'+key,rr.Boxes3D(centers=[node['pos_3d']],half_sizes=[node['size_3d']/2],quaternions=[q],labels=[node['anomaly_status']])); rr.log('anomaly/'+key,rr.Image((np.clip(heat,0,1)*255).astype(np.uint8))); rr.log('scores/'+key,rr.Scalars(score))
        for i,j in enumerate(JOINTS):
            for offset,kind in [(0,'q'),(6,'tracking_error'),(12,'load_residual')]: rr.log(f'telemetry/{j}/{kind}',rr.Scalars(float(e.full_state[i+offset])))
        fsm.scanned=e.frame>5; rr.log('fsm',rr.TextLog(fsm.next(g).phase.value)); return row
    teacher=Teacher(e); teacher.encode=log
    try: results=teacher.clear(obs) if task==-1 else [teacher.run(obs)]; print([(r.task,r.success,r.reason) for r in results])
    finally: e.close(); rr.disconnect()
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=1000); p.add_argument('--task',type=int,choices=range(-1,5),default=2); p.add_argument('--output',default='episode.rrd'); p.add_argument('--profile',choices=('nominal','full_dr'),default='full_dr'); p.add_argument('--inspect-target',action='store_true',help='Log an inspection-camera debug view with the visible target marked'); a=p.parse_args(); replay(a.seed,a.task,a.output,a.inspect_target,a.profile)
