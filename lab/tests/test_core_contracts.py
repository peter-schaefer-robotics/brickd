"""CPU numerical, data-contract and concurrency tests. Physical tests are separate."""
import json,time,threading,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pytest
from src.common import config,target_prompt
from src.data.coverage import grid,coverage,floor_stats,guard_dataset
from src.perception.canonical_view import CanonicalView,PolicyConditioning
from src.control.async_runner import AsyncRunner,blend_prefix
from src.control.safety_watchdog import Watchdog
from src.control.robot_interface import RobotObservation
from src.perception.preprocess import glare_mask
from src.perception.inspection_planner import CoverageTracker,PatchMemory
from src.training.cotrain import MixedBatchSampler
from src.eval.eval_swap import summarize
from src.eval.profiler import Profiler,compare
from src.control.calibrate_gravity import fit as fit_gravity,expected_load,basis
from src.control.sysid_fit import simulate,fit as fit_sysid


@pytest.fixture(autouse=True)
def _legacy_slot_layout(monkeypatch):
    # Written for the legacy 6-slot / centre-box layout (deterministic scenes); uniform placement has its own tests.
    monkeypatch.setenv('SO101_PLACEMENT', 'slots')



def test_scatter_and_novel_geometry(tmp_path):
    from src.sim.randomizer import Randomizer
    x=tmp_path/'source.xml';x.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/></body></worldbody><actuator/></mujoco>'); c=config(); seen=set()
    for seed in range(20):
        r=Randomizer(c,seed,'nominal');tree=ET.fromstring(r.build(x,2,brick_count=6)); assert len(r.bricks)==6 and set(r.scatter_slots.values())==set(range(6)); seen.add(np.sign(r.bins['bin_good'][1]));
        # Per-slot jitter is configured (brick.scatter_jitter, 15 mm); x is additionally clipped to the reach envelope.
        jit=c['brick']['scatter_jitter']+1e-6
        for b in r.bricks:assert np.max(abs(b.pos[:2]-grid()[r.scatter_slots[b.name]]))<=jit
        assert tree.find('.//body[@name="bin_good"]').get('mocap')=='true';r2=Randomizer(c,seed,'nominal');r2.build(x,2,brick_count=6);np.testing.assert_equal([b.pos for b in r.bricks],[b.pos for b in r2.bricks])
    assert seen=={-1,1}
    r=Randomizer(c,4);tree=ET.fromstring(r.build(x,2,brick_count=6,include_novel_objects=True)); assert r.bricks[0].kind=='cap' and r.bricks[1].kind=='l_bracket';assert tree.find('.//geom[@name="brick_0_cap"]').get('type')=='cylinder';assert len(tree.findall('.//body[@name="brick_1"]/geom'))==2


def test_coverage_gate_and_stats(tmp_path):
    rows=[{'seed':i,'target':str(slot),'skill':2,'scatter_slot':slot,'counterfactual':True,'target_xy':grid()[slot].tolist()} for i in range(8) for slot in range(6)]
    r=coverage(rows);assert r['passed'] and r['max_min']==1 and r['multi_target_fraction']==1
    assert not coverage([x for x in rows if x['scatter_slot']!=5])['passed']
    assert not coverage(rows,np.array([[.39,.15]]))['passed']
    state={'observation.state':{'std':[.1]*18+[0]*7,'mean':[0]*25}};floor_stats(state);assert state['observation.state']['std'][24]==.02 and state['observation.state']['std'][21]==0
    (tmp_path/'meta').mkdir();p=tmp_path/'meta/stats.json';p.write_text(json.dumps(state));guard_dataset(tmp_path);assert json.loads(p.read_text())['observation.state']['std'][24]>=.02


def test_prompt_determinism():
    nodes={'A':np.array([.165,-.042,.012]),'B':np.array([.167,.042,.012]),'C':np.array([.22,-.042,.012])}
    assert 'brick 1 of 3' in target_prompt(2,'B',nodes);assert 'brick 2 of 3' in target_prompt(2,'A',nodes)
    jittered={k:v+np.array([.001,-.001,0]) for k,v in reversed(list(nodes.items()))};assert target_prompt(2,'A',nodes)==target_prompt(2,'A',jittered)


def test_retrack_and_zero_bin_leakage():
    c=PolicyConditioning();n={'pos_3d':np.array([.22,0,.012]),'yaw':0.};g={'nodes':{'a':n},'bins':{'bin_good':{'pos_3d':np.array([.22,.16,0])}}};c.select(g,'a',None)
    n['pos_3d']=np.array([.25,0,.012]);assert c.retrack(g);obs=c.prepare({'observation.state':np.zeros(18,np.float32)});np.testing.assert_allclose(obs['observation.state'][-7:-4],[.25,0,.012]);assert not obs['observation.state'][-3:].any()
    n['pos_3d']+=.04;assert not c.retrack(g,carrying=True);c.set_bin(g,'bin_good');g['bins']['bin_good']['pos_3d']+=np.array([.03,0,0]);assert c.retrack(g,carrying=True);np.testing.assert_allclose(c.bin_node['pos_3d'],[.25,.16,0])


def test_projection_latency_and_shape():
    rgb=np.full((480,640,3),120,np.uint8);depth=np.full((480,640),.6,np.float32);K=np.array([[520,0,319.5],[0,520,239.5],[0,0,1.]]);T=np.diag([1.,-1.,-1.,1.]);T[:3,3]=[.24,0,.68];v=CanonicalView();times=[]
    for i in range(20):
        t=time.perf_counter();im=v.render(rgb,depth,K,T);times.append((time.perf_counter()-t)*1000)
    assert im.shape==(256,256,3) and np.mean(np.all(im==120,axis=-1))>.95
    # Performance varies by CI host. Strict acceptance is a separate reported gate.
    print('canonical median ms',np.median(times[4:]),'p95',np.percentile(times[4:],95))


def test_async_prefix_and_flush():
    old=np.ones((4,6));new=np.zeros((12,6));b=blend_prefix(new,old);assert np.allclose(b[0],1) and np.allclose(b[4:],0) and np.all(np.diff(b[:4,0])<=0)
    class ArithmeticPolicy:
        def __init__(self):self.ready=threading.Event()
        def chunk(self,obs,prompt):self.ready.wait(timeout=2);return np.repeat(obs['state'][None],12,axis=0)
    policy=ArithmeticPolicy();guard=Watchdog(None,np.array([[-2,2]]*6),lambda q:np.array([.22,0,.1]));runner=AsyncRunner(policy,guard)
    try:
        x=np.ones(6);assert runner.submit({'state':x},'arithmetic');x[:]=9;guard.cancel_pending();assert runner.pending is None;policy.ready.set();runner.drain();assert runner.poll(old) is None
        assert runner.submit({'state':x},'arithmetic');runner.pending.result(timeout=2);out=runner.poll(old,elapsed=2);assert out.shape==(10,6);np.testing.assert_equal(out[0],old[0]);np.testing.assert_equal(out[4:],9)
    finally:runner.close()


def test_exact_ratio_sampler():
    sampler=MixedBatchSampler(100,50,16,.7);ids=list(sampler);n=sum(sum(i<100 for i in b) for b in ids);assert all(len(b)==16 and 11<=sum(i<100 for i in b)<=12 for b in ids);assert abs(n/(len(ids)*16)-.7)<.015


def test_gravity_fit_numerical():
    rng=np.random.default_rng(42);q=rng.uniform(-.6,.6,(120,6));w=rng.normal(0,.1,(basis(q).shape[-1],6));y=basis(q)@w;c=fit_gravity(q,y,.00001);assert np.max(abs(expected_load(c,q)-y))<.003


def test_sysid_identifiability_proxy():
    t=np.arange(80)/30;cmd=np.stack([.08*np.sin(t*(3+i*.2)) for i in range(6)],axis=1);actual=np.stack([simulate(cmd[:,i],0,1/30,.47,.09,1) for i in range(6)],axis=1);r=fit_sysid(cmd,actual);assert all(v['latency_frames']==1 and v['rmse_rad']<.001 for v in r['joints'])


def test_glare_and_coverage():
    crop=np.zeros((256,256,3),np.uint8);crop[10:246,10:246]=[80,100,180];crop[40:70,50:90]=[255,255,255];mask=glare_mask(crop);assert mask[50,60] and not mask[100,100];tracker=CoverageTracker(blur=1)
    assert not tracker.observe('a','side_a',np.full((256,256,3),100,np.uint8),.1)
    for _ in range(3):tracker.observe('a','top',crop,.1)
    assert tracker.decision('a')==('UNKNOWN','side_a')
    for face in ('side_a','side_b'):
        for _ in range(3):assert tracker.observe('a',face,crop,.1)
    assert tracker.decision('a')==('CLEAN_INSPECT',None)
    for _ in range(5):tracker.observe('a','side_b',crop,.9)
    assert tracker.decision('a')[0]=='REJECT'


def test_patch_memory_numeric_encoder():
    # Test the nearest-neighbour algorithm with actual image patch averages;
    # DINOv2 model export/inference is separately hardware/dependency gated.
    def encoder(im):return im.reshape(4,64,4,64,3).mean((1,3)).reshape(16,3)
    ref=np.full((256,256,3),[200,30,30],np.uint8);p=PatchMemory(encoder);p.fit([ref]*5);s,heat=p.score(ref);assert s<1e-5 and heat.shape==(256,256);bad=ref.copy();bad[:128]=[20,200,30];assert p.score(bad)[0]>.5


def test_profiler_and_swap_gates(tmp_path):
    p=Profiler();
    with p.stage('canonical_view'):np.linalg.inv(np.eye(3))
    r=p.report(2);assert r['correct']==2 and r['stages'][0]['n']==1 and r['correct_per_hour']>0;compare({'continuous_vla':r,'scan_first_event_driven':r},tmp_path/'report.json');assert (tmp_path/'report.md').exists()
    rows=[{'seed':seed,'slot':slot,'success':True,'fault':None,'wrong':[]} for seed in range(10) for slot in range(6)];assert summarize(rows,oracle=True)['passed'];rows[0]['wrong']=['wrong'];assert not summarize(rows,oracle=True)['passed']


def test_contact_classifier_train_and_latency():
    torch=pytest.importorskip('torch');from src.training.train_contact_net import train;from src.control.contact_net import ContactWindow,make_model
    # Numerical temporal signal fixtures, not simulated physical contact labels.
    rng=np.random.default_rng(14);x=np.zeros((100,24,10),np.float32);y=np.repeat(np.arange(5),20)
    for i,label in enumerate(y):x[i,12+label*2:14+label*2]=1.5;x[i]+=rng.normal(0,.015,x[i].shape)
    t=time.perf_counter();model=train(x,y,epochs=15);elapsed=time.perf_counter()-t
    with torch.inference_mode():
        assert (model(torch.from_numpy(x)).argmax(1).numpy()==y).mean()>.95
        v=torch.from_numpy(x[:1]);times=[]
        for _ in range(100):t=time.perf_counter();model(v);times.append((time.perf_counter()-t)*1000)
    assert sum(p.numel() for p in model.parameters())<35000
    print('contact training seconds',elapsed,'median ms',np.median(times[10:]),'p95',np.percentile(times[10:],95))
    window=ContactWindow(lambda a:model(torch.from_numpy(a)).detach().numpy(),threshold=.5)
    for i in range(10):label=window.update(np.zeros(18,np.float32),i/50)
    assert len(window.history)==10


def test_policy_cpu_rng_and_uncertainty():
    torch=pytest.importorskip('torch');from src.control.policy import PolicyRunner
    a=torch.Generator(device='cpu').manual_seed(7);b=torch.Generator(device='cpu').manual_seed(7);assert torch.equal(torch.randn(50,32,generator=a),torch.randn(50,32,generator=b))
    class NumericalRunner(PolicyRunner):
        def __init__(self):self.rng=np.random.default_rng(5)
        def _chunk(self,obs,task,full=False,rtc_kwargs=None):return self.rng.normal(0,.2,(12,6))
    r=NumericalRunner();assert r.chunk({},'test',uncertainty_samples=3).shape==(12,6) and r.last_uncertainty>0


def test_hil_reject_unverified_clip():
    from src.data.record_hil import InterventionRecorder
    guard=Watchdog(None,np.array([[-2,2]]*6),lambda q:np.array([.22,0,.1]));r=InterventionRecorder(None,guard);r.takeover('manual');r.frames=[{'unverified':True}];assert r.finish(False)==0 and not r.frames and not r.active


def test_snapshot_physical_roundtrip():
    pytest.importorskip('mujoco');pytest.importorskip('gymnasium');from src.common import ROOT
    if not (ROOT/'assets/so101/menagerie/so101.xml').exists():pytest.skip('official CAD assets missing')
    from src.sim.env import SO101Env
    from src.data.mine_hard_examples import snapshot,restore
    e=SO101Env(render=False,dr_profile='nominal');e.reset(seed=91005,options={'task':2,'brick_count':6});s=snapshot(e);e.step(e.q,observe=False);restore(e,s);np.testing.assert_allclose(snapshot(e)['state'],s['state']);e.close()


def test_watchdog_fault_discards_pending_inference():
    class StopSink:
        stopped=False
        def emergency_stop(self):self.stopped=True
    class SlowArithmetic:
        def __init__(self):self.ready=threading.Event()
        def chunk(self,obs,prompt):self.ready.wait(timeout=2);return np.zeros((12,6))
    robot=StopSink();guard=Watchdog(robot,np.array([[-2,2]]*6),lambda q:np.array([.22,0,.1]));policy=SlowArithmetic();runner=AsyncRunner(policy,guard)
    try:
        guard.submit(np.zeros((12,6)));assert runner.submit({},'numeric')
        guard.interrupt('safety test');assert robot.stopped and guard.fault and not guard.queue and runner.pending is None
        policy.ready.set();runner.drain();assert runner.poll(np.empty((0,6))) is None and not runner.submit({},'numeric')
    finally:policy.ready.set();runner.close()
