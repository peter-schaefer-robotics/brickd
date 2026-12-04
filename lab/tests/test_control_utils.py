import json
from pathlib import Path
import numpy as np
import pytest
from src.control.sync_buffer import SensorRing
from src.control.target_order import optimal_order
from src.control.semantic_monitor import SemanticMonitor
from src.control.inference_budget import choose_budget
from src.control.ov_routing import errors
from src.data.quantiles import quantiles
from src.data.augmentation import jitter_coordinates,wrist_augment
from src.data.delay import delay_rows
from src.perception.grasp_affordances import candidates,relations,push_direction
from src.perception.preprocess import frame_quality
from src.eval.eval_causal import summarize,CausalCondition
from src.eval.report_failures import metrics,stratify,write
from src.eval.preflight import check_calibration
from src.training.train_vla import options,cli,BACKBONES

def test_sync_jitter():
    b=SensorRing(lag_s=.05)
    for t in (0.,.011,.020,.031,.042,.053,.064,.075,.086,.097,.108):b.push(t,np.full(6,t*2),np.full(6,t*3))
    s=b.at(.12);np.testing.assert_allclose(s.q,.14);np.testing.assert_allclose(s.load,.21)
    with pytest.raises(LookupError):b.at(.5)
    with pytest.raises(ValueError):b.push(.05,np.zeros(6),np.zeros(6))

def test_order_exact():
    import itertools
    picks={str(i):np.array([x,y]) for i,(x,y) in enumerate([(0,2),(4,1),(3,2),(2,5)])};drops={k:np.array([5-float(k),2]) for k in picks};tiers={k:int(k=='3') for k in picks};start=np.zeros(2)
    order,cost,greedy=optimal_order(start,picks,drops,tiers)
    def distance(seq):return sum(np.linalg.norm((start if i==0 else drops[seq[i-1]])-picks[k])+np.linalg.norm(picks[k]-drops[k]) for i,k in enumerate(seq))
    assert order[-1]=='3' and cost<=greedy and cost==pytest.approx(min(distance(s) for s in itertools.permutations(picks) if s[-1]=='3'))

def test_semantic_events():
    nodes={'A':{'pos_3d':np.array([.2,0,.02])},'B':{'pos_3d':np.array([.3,0,.02])}};g={'nodes':nodes};m=SemanticMonitor();m.begin(g,'A')
    assert m.check(g,np.array([.3,0,.02]),descending=True)=='wrong-brick approach'
    nodes['B']['pos_3d'][1]=.04;assert m.check(g,np.zeros(3))=='neighbor displacement'
    m.begin(g,'A');nodes['A']['in_bin']=True;assert m.check(g,np.zeros(3)) is None;nodes['A']['in_bin']=False;assert m.check(g,np.zeros(3))=='bin bounce-out'

def test_adaptive_and_parity():
    load=np.zeros(6);assert [choose_budget(d,load,'SORT').flow_steps for d in (.1,.05,.01)]==[1,3,5];assert choose_budget(.2,np.ones(6),'SORT').flow_steps==10
    assert errors(np.array([1.01]),np.array([1.]))[0]==pytest.approx(.01);assert errors(np.array([np.nan]),np.array([1.]))==(float('inf'),float('inf'))

def test_quantile_and_augmentation():
    x=np.zeros((100,25));x[:,0]=np.linspace(-1,1,100);s=quantiles(x);assert s['q99'][-1]-s['q01'][-1]>=.04;assert s['q99'][0]==pytest.approx(.98)
    rng=np.random.default_rng(42);goal=np.array([.2,.03,.01,0,0,0,0],np.float32);j=jitter_coordinates(goal,rng,1);assert np.all(j[-3:]==0) and np.linalg.norm(j[:3]-goal[:3])<=.009
    im=np.full((12,12,3),(100,140,200),np.uint8);g=wrist_augment(im,rng,1);assert np.array_equal(g[...,0],g[...,1])
    rows=[{'observation.state':np.r_[np.full(22,i),np.zeros(3) if i<2 else np.ones(3)],'action':np.full(6,i),'task':'x'} for i in range(4)];d=delay_rows(rows,1);assert d[1]['observation.state'][0]==0 and d[2]['observation.state'][0]==2 and d[3]['action'][0]==3

def test_affordances():
    a={'pos_3d':np.array([.2,0,.012]),'size_3d':np.array([.032,.032,.024]),'yaw':0.};b={**a,'pos_3d':np.array([.2,.04,.012])};nodes={'a':a,'b':b}
    g=candidates('a',nodes);assert len(g)==2 and not g[0].blockers;assert any(r[1]=='BLOCKS_GRASP' for r in relations(nodes));assert push_direction('a',nodes)[1]<0
    assert not candidates('a',nodes,lambda p,yaw:None)

def test_quality_and_causal_reports(tmp_path):
    bad=np.full((32,32,3),255,np.uint8);assert not frame_quality(bad)['accepted'];img=np.tile(np.indices((32,32)).sum(0)[...,None]%2*140+50,(1,1,3)).astype(np.uint8);assert frame_quality(img)['accepted']
    m=summarize([{'condition':'A/A/A','outcome':'A'}]);assert m[0]['A']==1 and m[1]['A'] is None
    r={'seed':1,'slot':0,'success':True,'steps':20,'vla_actions':20,'wrong':[],'fault':None,'latencies_ms':[2,4]};assert metrics([r])['joules_per_correct'] is None;assert stratify([r])['overall']['vla_fraction']==1
    write({'ours':{'rows':[r],'pairs_success':1,'pairs_total':1}},tmp_path/'report.json');assert (tmp_path/'report.md').exists()

def test_presets(tmp_path):
    d=tmp_path/'meta';d.mkdir();f={'observation.state':{'shape':[25]},'action':{'shape':[6]},**{f'observation.images.{k}':{'shape':[3,256,256] if k=='top' else [3,480,640]} for k in ('top','wrist','inspect')}};(d/'info.json').write_text(json.dumps({'features':f}))
    for b in BACKBONES:
        opts=options(str(tmp_path),'run',b,'l4_24gb',2000,'cuda','local/test');assert opts['policy.input_features']['observation.state']['shape']==[25];assert opts['policy.output_features']['action']['shape']==[6];assert cli(opts)[0]=='lerobot-train'
        if b=='molmoact2':assert opts['policy.scheduler_decay_steps']==2000 and not opts['policy.enable_inference_cuda_graph']
        if b=='xvla':assert opts['batch_size']*opts['accelerator.gradient_accumulation.steps']==16

def test_preflight_calibration(tmp_path):
    import yaml
    p=tmp_path/'c.yaml';p.write_text(yaml.safe_dump({'K':np.eye(3).tolist(),'base_from_optical':np.eye(4).tolist(),'reprojection_rms_px':.4}));assert check_calibration(p)['passed']

def test_shadow_physics_if_available():
    pytest.importorskip('mujoco');pytest.importorskip('gymnasium')
    from src.common import ROOT,config
    if not (ROOT/'assets/so101/menagerie/so101.xml').exists():pytest.skip('SO-101 asset missing')
    from src.sim.env import SO101Env
    from src.control.shadow_mpc import screen
    e=SO101Env(render=False,dr_profile='nominal');e.reset(seed=91005,options={'task':2,'brick_count':4})
    try:
        q=e.data.qpos.copy();screen(e,[np.tile(e.q,(12,1))],config()['workspace']);np.testing.assert_array_equal(e.data.qpos,q)
    finally:e.close()

def test_disturbance_schedule_and_recovery_metrics():
    from src.eval.perturbations import DisturbanceSchedule
    assert DisturbanceSchedule('nudge').ready(.01,.06,0,False)
    assert not DisturbanceSchedule('nudge').ready(.01,.02,0,False)
    assert DisturbanceSchedule('slip').ready(.01,.03,.04,True)
    assert not DisturbanceSchedule('bin_shift',started=True).ready(.01,.03,.04,True)
    rows=[{'success':True,'disturbance':'nudge','disturbance_triggered':True,'disturbance_completed':True},{'success':True,'disturbance':'nudge','disturbance_triggered':False}]
    assert metrics(rows)['recovery_rate']==.5
    assert metrics(rows)['disturbance_trigger_rate']==.5

def test_causal_numeric_and_marker_independence():
    from src.perception.canonical_view import CanonicalView,PolicyConditioning
    view=CanonicalView();a={'pos_3d':np.array([.2,-.04,.02]),'yaw':0.};b={'pos_3d':np.array([.275,.04,.02]),'yaw':.3};c=PolicyConditioning(view);c.select({'nodes':{'A':a},'bins':{}},'A',None)
    raw={'observation.state':np.zeros(18,np.float32),'observation.images.top':np.zeros((20,20,3),np.uint8),'top_depth':np.zeros((20,20),np.float32),'top_K':np.eye(3),'top_T':np.eye(4)}
    o=CausalCondition(b,a).prepare(c,raw);p=np.rint(view.pixel(b['pos_3d'][:2])).astype(int)
    assert o['observation.images.top'][p[1],p[0],1]==255
    np.testing.assert_allclose(o['observation.state'][-7:-4],a['pos_3d']);assert np.all(o['observation.state'][-3:]==0)
    assert not CausalCondition(None,b).prepare(c,raw)['observation.images.top'].any()

def test_grayscale_ablation_with_augmentation():
    from src.perception.canonical_view import PolicyConditioning
    c=PolicyConditioning(rng=np.random.default_rng(42),modality_augmentation=True,wrist_color_mode='grayscale');raw={'observation.state':np.zeros(18,np.float32),'observation.images.wrist':np.full((12,12,3),80,np.uint8)}
    for _ in range(10):
        x=c.prepare(raw)['observation.images.wrist'];assert np.array_equal(x[...,0],x[...,2])
