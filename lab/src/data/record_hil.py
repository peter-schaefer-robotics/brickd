"""Human takeover recorder for the shared 25D policy observation interface."""
import numpy as np
from src.data.generate_dataset import write_episode
from src.data.validate_dataset import validate_frames
from src.common import config
class InterventionRecorder:
    def __init__(self,writer,guard,async_runner=None):self.writer=writer;self.guard=guard;self.runner=async_runner;self.active=False;self.frames=[];self.prompt=None
    def takeover(self,prompt: str) -> None:
        if self.guard.fault:raise RuntimeError('resolve physical safety fault before takeover')
        if self.runner:self.runner.flush()
        self.guard.cancel_pending();self.frames=[];self.prompt=prompt;self.active=True
    def step(self,obs: dict,leader_target: np.ndarray) -> np.ndarray:
        if not self.active or self.guard.fault:raise RuntimeError('intervention unavailable')
        raw=self.guard.robot.get_observation(); action=self.guard.step(raw,leader_target);self.guard.robot.send_action(action)
        self.frames.append({**{k:np.asarray(v).copy() for k,v in obs.items() if k.startswith('observation.')},'action':np.asarray(action,np.float32),'task':self.prompt});return action
    def finish(self,verified: bool) -> int:
        if not self.active:raise RuntimeError('not recording')
        self.active=False; n=len(self.frames)
        if verified:
            c=config();validate_frames(self.frames,25,c['height'],c['width']);write_episode(self.writer,self.frames)
        self.frames=[];return n if verified else 0

def run_live(writer, guard, capture, predict, leader, verify, prompt: str, *, deadband: float=.08, duration: float=300.) -> int:
    """30 Hz policy/leader capture; the independent 50 Hz guard alone sends commands.

    Capture returns policy-ready observations; predict returns a 6D target or chunk;
    leader returns calibrated 6D radians or None. Verify must measure task success.
    Terminal commands (then Enter): t = take over, s = finish clip, q = quit.
    """
    import select,sys,time
    from src.control.async_runner import AsyncRunner
    class CallbackPolicy:
        def chunk(self,obs,prompt):return np.asarray(predict(obs,prompt),np.float32).reshape(-1,6)
    runner=AsyncRunner(CallbackPolicy(),guard);r=InterventionRecorder(writer,guard,runner); saved=0; deadline=time.monotonic(); end=deadline+duration; leader_home=None; chunk=[]
    if deadband<=0:raise ValueError('positive leader deadband required')
    guard.start()
    try:
        while time.monotonic()<end and not guard.fault:
            command=sys.stdin.readline().strip().lower() if select.select([sys.stdin],[],[],0)[0] else None
            if command=='q':break
            manual=leader(); manual=None if manual is None else np.asarray(manual,dtype=np.float32)
            if manual is not None and (manual.shape!=(6,) or not np.isfinite(manual).all()):raise ValueError('invalid leader target')
            if manual is not None and leader_home is None:leader_home=manual.copy()
            moved=manual is not None and np.max(abs(manual-leader_home))>deadband
            if not r.active and (command=='t' or moved):r.takeover(prompt);chunk=[];print('manual takeover',flush=True)
            if r.active and command=='s':
                guard.cancel_pending();saved+=r.finish(bool(verify()) and not guard.fault);leader_home=None;print('intervention finished',flush=True);continue
            obs=capture()
            if r.active:
                if manual is not None:
                    guard.submit(manual[None]);sent=guard.last_sent
                    if sent is not None:r.frames.append({**{k:np.asarray(v).copy() for k,v in obs.items() if k.startswith('observation.')},'action':np.asarray(sent,np.float32).copy(),'task':prompt})
            else:
                if not chunk:
                    prediction=runner.poll(np.empty((0,6),np.float32))
                    if prediction is not None:chunk=list(prediction[:12])
                    elif runner.pending is None:runner.submit(obs,prompt)
                if chunk:guard.submit(np.asarray(chunk.pop(0))[None])
            deadline+=1/30;time.sleep(max(0,deadline-time.monotonic()))
            if time.monotonic()-deadline>1/30:deadline=time.monotonic()
    finally:
        guard.close();runner.close()
        if r.active:r.finish(False)
    return saved

def main() -> None:
    import argparse
    from pathlib import Path
    from src.control.calibrate_gravity import load_factory
    from src.data.generate_dataset import make_writer
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--factory',required=True,help='module:function -> (robot, guard, capture, predict, leader, verify, prompt)');p.add_argument('--root',required=True);p.add_argument('--confirm-supervised',action='store_true');p.add_argument('--duration',type=float,default=300);a=p.parse_args()
    if not a.confirm_supervised:p.error('supervised workspace and physical emergency stop required')
    robot,guard,capture,predict,leader,verify,prompt=load_factory(a.factory);writer=make_writer(Path(a.root),'local/so101_real_hil',25)
    try:print('saved frames:',run_live(writer,guard,capture,predict,leader,verify,prompt,duration=a.duration))
    finally:writer.finalize();robot.disconnect()
if __name__=='__main__':main()
