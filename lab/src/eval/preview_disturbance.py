"""Record a physical teacher recovery as an MP4 with raw camera images and policy view."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from src.sim.hand import DISTURBANCE_KINDS,HAND_KINDS


def write_frame(writer, raw: dict, row: dict, caption: str) -> None:
    top=raw['observation.images.top'];wrist=raw['observation.images.wrist'];side=raw['observation.images.inspect'];canonical=cv2.resize(row['observation.images.top'],(640,480),interpolation=cv2.INTER_NEAREST)
    frame=cv2.cvtColor(np.vstack([np.hstack([top,wrist]),np.hstack([side,canonical])]),cv2.COLOR_RGB2BGR)
    for i,label in enumerate(('Raw overhead','Raw wrist','Inspection','VLA canonical')):
        x=(i%2)*640+12;y=(i//2)*480+28
        cv2.putText(frame,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),4,cv2.LINE_AA);cv2.putText(frame,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(frame,caption,(12,950),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2,cv2.LINE_AA)
    writer.write(frame)


def preview(output: Path, seed: int, kind: str, slot: int, profile: str) -> dict:
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher
    e=SO101Env(dr_profile=profile,wrist_color_mode='rgb')
    output.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,960))
    if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
    try:
        obs,_=e.reset(seed=seed,options={'task':2,'brick_count':6,'include_hand':kind in HAND_KINDS})
        brick=next(b for b in e.rnd.bricks if e.rnd.scatter_slots[b.name]==slot)
        teacher=Teacher(e,disturbance_prob=1.,disturbance_kinds=(kind,))
        def log(row: dict) -> dict:
            write_frame(writer,teacher.obs,row,f'{kind} | seed {seed} | tick {e.frame}')
            return {} # video is streamed, not stored in memory
        teacher.encode=log
        result=teacher.run(obs,task=2,brick=brick)
        report={'success':result.success,'reason':result.reason,'kind':kind,'seed':seed,'slot':slot,'frames':len(result.frames),**(result.disturbance_metrics or {})}
        output.with_suffix('.json').write_text(json.dumps(report,indent=2));return report
    finally:writer.release();e.close()


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('hand.mp4'));p.add_argument('--seed',type=int,default=91005);p.add_argument('--slot',type=int,choices=range(6),default=2);p.add_argument('--kind',choices=DISTURBANCE_KINDS,default='hand_steal');p.add_argument('--profile',choices=['nominal','full_dr'],default='nominal');a=p.parse_args();r=preview(a.output,a.seed,a.kind,a.slot,a.profile);print(json.dumps(r,indent=2));raise SystemExit(0 if r['success'] else 1)
if __name__=='__main__':main()
