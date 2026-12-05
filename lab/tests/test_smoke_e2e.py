"""CPU unit tests plus real Menagerie/LeRobot integration (no fake physics)."""
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import pytest
from src.common import ROOT,config,TASKS
from src.sim.telemetry import Telemetry
from src.perception.detector import Detection
from src.perception.scene_graph import SceneGraph,unproject,xy_gap
from src.perception.anomaly import AnomalyFusion,MarkerBaseline,crop_roi
from src.control.robot_interface import RobotObservation
from src.control.safety_watchdog import Watchdog,SafetyFault
from src.control.fsm import ScanFSM,Phase,ScanController
from src.data.generate_dataset import features,encode_frame,decode_frame
from src.data.validate_dataset import validate_frames
from src.training.train_smolvla import command

def test_telemetry():
    z=np.zeros(6); a=np.ones(6); t=Telemetry(alpha=.2,delay=1)
    v=t.update(z,a,a,z); np.testing.assert_allclose(v,np.r_[z,a,a]); t.update(z,2*a,2*a,z); v=t.update(z,3*a,3*a,z); np.testing.assert_allclose(v,np.r_[z,2*a,1.2*a]); assert v.dtype==np.float32
    assert t.update(z,a,a,z,'joints_plus_tracking_error').shape==(12,)

def calibrated_fixture():
    # Exact pinhole projection of two horizontal visible faces 23.7 and 43 mm above support.
    K=np.array([[400.,0.,99.5],[0.,400.,79.5],[0.,0.,1.]]); T=np.diag([1.,-1.,-1.,1.]); T[:3,3]=[.23,0,.4]
    depth=np.full((160,200),.4,np.float32); a=np.zeros(depth.shape,bool); b=a.copy(); a[60:92,30:62]=1; b[60:92,112:144]=1; depth[a]=.4-.0237; depth[b]=.4-.043; rgb=np.full((*depth.shape,3),150,np.uint8); rgb[a]=[220,35,25]; rgb[b]=[50,120,225]
    return rgb,depth,K,T,[Detection('brick',a),Detection('brick',b)]

def test_scene_graph_height_and_tracking():
    rgb,d,K,T,det=calibrated_fixture(); g=SceneGraph(); p=unproject(det[0].mask,d,K,T); assert np.allclose(p[:,2],.0237,atol=1e-6)
    result=g.update(det,d,K,T); assert len(result['nodes'])==2; nodes=list(result['nodes'].values()); assert nodes[0]['anomaly_status']=='UNKNOWN'; assert nodes[1]['anomaly_status']=='REJECT'; assert abs(nodes[1]['size_3d'][2]-.043)<1e-5; keys=list(g.nodes); g.update(det[::-1],d,K,T); assert list(g.nodes)==keys
    assert xy_gap(*nodes)>.02

def test_mask_median_fsm():
    rgb,d,K,T,det=calibrated_fixture(); g=SceneGraph(); g.update(det,d,K,T); f=AnomalyFusion(MarkerBaseline()); key=list(g.nodes)[0]; n=g.nodes[key]; mask=det[0].mask
    for _ in range(3): f.update(key,n,rgb,mask)
    assert n['anomaly_status']=='CLEAN_TOP'; assert crop_roi(rgb,mask).shape==(256,256,3)
    fsm=ScanFSM(); assert fsm.next(g.as_dict()).phase==Phase.SCAN; fsm.completed(fsm.next(g.as_dict()),True); decision=fsm.next(g.as_dict()); assert decision.destination=='bin_reject'; assert fsm.next(g.as_dict(),fault='stall').phase==Phase.RECOVER
    # A deterministic dark cross has a high anomaly score, but is not used as a model substitute.
    rgb[63:89,43:49]=3; rgb[73:79,33:59]=3; score,_=MarkerBaseline().score(crop_roi(rgb,mask)); assert score>.65

def test_safety_clamp_stall_workspace():
    guard=Watchdog(None,np.array([[-2,2]]*6),lambda q:np.array([.22,0,.10])); q=np.array([0,0,0,0,0,.6],np.float32); state=np.r_[q,np.zeros(12)].astype(np.float32)
    obs=RobotObservation(state,np.array([.22,0,.1]),time.monotonic(),{}); cmd=guard.step(obs,np.ones(6)); assert np.max(abs(cmd-q))<=config()['robot']['max_relative_target']+1e-6
    guard.fk=lambda q:np.array([.8,0,.10]);
    with pytest.raises(SafetyFault,match='predicted'): guard.step(obs,np.ones(6))
    guard.fk=lambda q:np.array([.22,0,.1]); state[6]=1.
    for _ in range(config()['safety']['stall_ticks']-1): guard.step(obs)
    with pytest.raises(SafetyFault,match='sustained'): guard.step(obs)
    guard.stalls=0; state[6]=0; state[5]=-.13
    with pytest.raises(SafetyFault,match='empty'): guard.step(obs,expect_grasp=True)

def test_frame_codec_and_training_command(tmp_path):
    # Real analytical fixture, no synthetic model predictions.
    rgb,_,_,_,_=calibrated_fixture(); import cv2
    gray=np.repeat(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)[...,None],3,axis=-1); row={'observation.state':np.zeros(25,np.float32),'action':np.zeros(6,np.float32),'task':TASKS[0],'observation.images.top':cv2.resize(rgb,(256,256)),'observation.images.wrist':gray,'observation.images.inspect':rgb}
    compressed=encode_frame(row); decoded=decode_frame(compressed); assert np.array_equal(decoded['observation.images.top'],row['observation.images.top']); validate_frames([compressed],25,*rgb.shape[:2]); f=features(25,480,640); assert f['observation.images.top']['shape']==(3,256,256)
    (tmp_path/'meta').mkdir(); (tmp_path/'meta/info.json').write_text(json.dumps({'features':f})); cmd=command(tmp_path,tmp_path/'out','local/test',tiny=True); inp=json.loads(next(a.split('=',1)[1] for a in cmd if a.startswith('--policy.input_features='))); assert inp['observation.state']['shape']==[25]; assert inp['observation.images.camera1']['shape']==[3,256,256]; assert '--policy.max_state_dim=32' in cmd and '--steps=1' in cmd and '--policy.chunk_size=50' in cmd and '--policy.n_action_steps=10' in cmd and '--policy.train_state_proj=true' in cmd

def test_randomizer_generates_valid_scene_xml_without_physics(tmp_path):
    # Minimal XML solely for testing the scene-construction transformation, never used for rollout.
    import xml.etree.ElementTree as ET
    from src.sim.randomizer import Randomizer
    x=tmp_path/'source.xml'; x.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/></body></worldbody><actuator/></mujoco>'); r=Randomizer(config(),13,'full_dr'); root=ET.fromstring(r.build(x,1)); assert 4<=len(r.bricks)<=8; assert all(g.get('condim')=='4' for g in root.findall('.//body[@name="brick_0"]/geom') if 'shell' in g.get('name','')); assert root.find('.//body[@name="bin_good"]') is not None; assert len(root.findall('.//freejoint'))==8

def test_real_sim_dataset_graph_watchdog(tmp_path):
    pytest.importorskip('mujoco'); pytest.importorskip('gymnasium'); pytest.importorskip('lerobot'); pytest.importorskip('pyarrow')
    path=ROOT/'assets/so101/menagerie/so101.xml'
    if not path.exists(): pytest.skip('official CAD assets missing; run assets/so101/fetch.py')
    from src.sim.env import SO101Env
    from src.sim.ik_teacher import Teacher,IK
    from src.data.generate_dataset import generate
    from src.data.validate_dataset import validate
    from src.perception.detector import GTDetector
    from src.control.robot_interface import SimRobot
    import mujoco as mj
    root=tmp_path/'dataset'; generate(root,episodes=3,workers=1,seed=300,profile='nominal',tasks=(0,2,3),max_attempts_per_episode=12,mode='focused'); report=validate(root); assert report['episodes']==3 and report['state_dim']==25
    e=SO101Env(dr_profile='nominal');
    try:
        obs,_=e.reset(seed=300,options={'task':2}); assert obs['observation.state'].shape==(18,); assert obs['top_depth'].shape==(480,640); rgb,depth,seg,K,T=e.camera('top'); graph=SceneGraph().update(GTDetector(e.model).detect(seg),depth,K,T); assert graph['nodes'] and 'bin_good' in graph['bins']
        robot=SimRobot(e); robot.connect(); ik=IK(e)
        def fk(q):
            ik.d.qpos[:]=e.data.qpos; ik.d.qpos[e.qidx]=q; mj.mj_forward(e.model,ik.d); return ik.d.site_xpos[e.site].copy()
        guard=Watchdog(robot,e.limits,fk); assert np.max(np.abs(guard.step(robot.get_observation(),e.q)-e.q))<1e-5
    finally:e.close()

def test_multibrick_pool_physics_and_seed_consistency(tmp_path):
    import xml.etree.ElementTree as ET
    from src.sim.randomizer import Randomizer,MAX_BRICKS
    from src.common import target_prompt,task_index
    source=tmp_path/'model.xml'; source.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/></body></worldbody><actuator/></mujoco>')
    seen=set(); counts=set(); fused=False
    for seed in range(60):
        dr=Randomizer(config(),seed,'full_dr'); nominal=Randomizer(config(),seed,'nominal'); root=ET.fromstring(dr.build(source,-1)); nominal.build(source,-1)
        seen.add(dr.scenario); counts.add(len(dr.bricks)); fused|=any(b.fused for b in dr.bricks)
        assert len(root.findall('.//freejoint'))==MAX_BRICKS==8
        assert dr.scenario==nominal.scenario and len(dr.bricks)==len(nominal.bricks)
        for a,b in zip(dr.bricks,nominal.bricks):
            np.testing.assert_allclose(a.size,b.size); np.testing.assert_allclose(dr.table_rotation.T@a.pos,b.pos,atol=1e-8)
            assert (a.defective,a.side,a.fused)==(b.defective,b.side,b.fused)
            geoms=root.findall(f'.//body[@name="{a.name}"]/geom'); mass=sum(float(g.get('mass','0')) for g in geoms); assert .005<=mass<=.045+1e-9
            for g in geoms:
                if 'mark' not in g.get('name',''):
                    assert g.get('condim')=='4' and .20<=float(g.get('friction').split()[0])<=.40
        active={b.name for b in dr.bricks}   # bricks deleted for spawning under a bin leave index gaps
        for i in [i for i in range(MAX_BRICKS) if f'brick_{i}' not in active]:
            body=root.find(f'.//body[@name="brick_{i}"]'); assert float(body.get('pos').split()[2])<-.5
            assert all(g.get('contype')=='0' and g.get('conaffinity')=='0' for g in body.findall('geom'))
    assert {'scattered','cluster','stack','single','edge','double'}<=seen and 8 in counts and fused
    nodes={'a':np.array([.15,0,.01]),'b':np.array([.23,0,.01]),'c':np.array([.31,0,.01])}
    prompts=[target_prompt(2,k,nodes) for k in nodes]; assert len(set(prompts))==3 and all(task_index(p)==2 for p in prompts)
    assert 'brick 2 of 3' in prompts[1]

def test_bin_success_requires_support():
    mj = pytest.importorskip('mujoco')
    pytest.importorskip('gymnasium')
    path = ROOT / 'assets/so101/menagerie/so101.xml'
    if not path.exists():
        pytest.skip('official CAD assets missing; run assets/so101/fetch.py')
    from src.sim.env import SO101Env

    env = SO101Env(dr_profile='nominal', render=False)
    try:
        env.reset(seed=14, options={'task': 2})
        brick = env.rnd.bricks[0].name
        destination = 'bin_good'
        joint = env.model.joint(brick + '_free').id
        address = env.model.jnt_qposadr[joint]
        env.data.qpos[address:address+3] = env.bin_position(destination) + [0, 0, .06]
        env.data.qpos[address+3:address+7] = [1, 0, 0, 0]
        mj.mj_forward(env.model, env.data)
        assert env.in_bin(brick, destination)
        assert not env.settled_in_bin(brick, destination)
        mj.mj_step(env.model, env.data, nstep=350)
        assert env.settled_in_bin(brick, destination)
    finally:
        env.close()

def test_canonical_view_and_shared_conditioning():
    from src.perception.canonical_view import CanonicalView,PolicyConditioning,TARGET_NAMES
    rgb,d,K,T,det=calibrated_fixture(); g=SceneGraph().update(det,d,K,T); g['bins']['bin_reject']={'pos_3d':np.array([.23,.15,0.])}; view=CanonicalView(); a=view.render(rgb,d,K,T); assert a.shape==(256,256,3) and a.dtype==np.uint8
    key=list(g['nodes'])[1]; node=g['nodes'][key]; x,y=np.rint(view.pixel(node['pos_3d'][:2])).astype(int); assert np.array_equal(a[y,x],rgb[72,120]); fsm=ScanFSM(); fsm.scanned=True; decision=fsm.next(g); assert decision.target_brick_id==key and decision.target_bin_id=='bin_reject'; cond=fsm.condition(decision,g,view)
    gray=np.repeat(rgb[...,0,None],3,axis=-1); raw={'observation.state':np.arange(18,dtype=np.float32),'observation.images.top':rgb,'observation.images.wrist':gray,'observation.images.inspect':rgb,'top_depth':d,'top_K':K,'top_T':T}; conditioned=cond.prepare(raw); assert conditioned['observation.state'].shape==(25,); np.testing.assert_array_equal(conditioned['observation.state'][:18],raw['observation.state']); np.testing.assert_allclose(conditioned['observation.state'][18:21],node['pos_3d']); np.testing.assert_allclose(conditioned['observation.state'][22:],g['bins']['bin_reject']['pos_3d']); assert np.array_equal(conditioned['observation.images.top'][y,x],[30,255,65]); assert conditioned['observation.images.wrist'] is gray
    unknown=PolicyConditioning(view); unknown.select(g,key,None); assert np.all(unknown.prepare(raw)['observation.state'][-3:]==0); unknown.set_bin(g,'bin_reject'); np.testing.assert_array_equal(unknown.prepare(raw)['observation.state'],conditioned['observation.state']); assert len(TARGET_NAMES)==7
    # Distinct camera viewpoints of the same plane and point project to the same location.
    view=CanonicalView(center=(0.,0.)); K=np.array([[100.,0.,20.],[0.,100.,20.],[0.,0.,1.]]); T=np.diag([1.,-1.,-1.,1.]); T[2,3]=.4; d=np.zeros((41,41),np.float32); im=np.zeros((41,41,3),np.uint8); d[20,20]=.4; im[20,20]=[200,30,10]; first=view.render(im,d,K,T); T[0,3]=.04; d[20,20]=0; d[20,10]=.4; im[20,10]=[200,30,10]; second=view.render(im,d,K,T); np.testing.assert_array_equal(first,second)

def test_fsm_target_priority():
    def node(x,y,z=.012,status='CLEAN_TOP',reason=''): return {'pos_3d':np.array([x,y,z]),'yaw':0.,'anomaly_status':status,'anomaly_reason':reason}
    graph={'nodes':{'base':node(.2,0),'top':node(.2,0,.045),'reject':node(.25,.02,status='REJECT'),'near':node(.15,0),'far':node(.31,0),'cluster1':node(.24,.08),'cluster2':node(.27,.08)},'edges':[('top','ON_TOP_OF','base'),('cluster1','TOUCHING','cluster2')],'bins':{},'gripper_xyz':[.14,0,.012]}
    fsm=ScanFSM(); fsm.scanned=True; assert fsm.next(graph).target=='top'; graph['nodes'].pop('top'); graph['nodes'].pop('base'); assert fsm.next(graph).target=='reject'; graph['nodes'].pop('reject'); assert fsm.next(graph).target=='near'; graph['nodes'].pop('near'); graph['nodes'].pop('far'); assert fsm.next(graph).phase==Phase.SINGULATE
    graph['nodes']={'double':node(.2,0,status='REJECT',reason='height outlier')}; graph['edges']=[]; graph['bins']['bin_structural']={'pos_3d':[.39,0,0]}; assert fsm.next(graph).target_bin_id=='bin_structural'

def test_charuco_pose_recovery():
    import cv2
    from src.perception.calibrate_camera import board_model,estimate,calibrate
    board=board_model(); obj=board.getChessboardCorners(); K=np.array([[600.,0,320.],[0,600.,240.],[0,0,1.]]); dist=np.zeros(5); rvec=np.array([.15,-.12,.06]); t=np.array([-.08,-.05,.55]); image=cv2.projectPoints(obj,rvec,t,K,dist)[0]; B=np.eye(4); B[:3,3]=[.12,-.06,0.]; T,rms=estimate(obj,image,K,dist,B); known=np.eye(4); known[:3,:3]=cv2.Rodrigues(rvec)[0]; known[:3,3]=t; np.testing.assert_allclose(T,B@np.linalg.inv(known),atol=2e-6); assert rms<1e-4
    # Exercise actual board detection on a rendered printable board, no camera dependency.
    raw=board.generateImage((700,500)); padded=cv2.copyMakeBorder(raw,50,50,50,50,cv2.BORDER_CONSTANT,value=255); K2=np.array([[800.,0.,400.],[0.,800.,300.],[0.,0.,1.]]); T,rms=calibrate(padded,K2,dist,np.eye(4),board); assert rms<1.5 and np.isfinite(T).all()

def test_bowl_and_optional_structural_geometry(tmp_path):
    import xml.etree.ElementTree as ET
    from src.sim.randomizer import Randomizer
    from src.common import destination_for
    x=tmp_path/'source.xml'; x.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/></body></worldbody><actuator/></mujoco>'); c=config(); c['bins']['structural_bin']=True; c['bins']['bowl_probability']=1.; r=Randomizer(c,12); root=ET.fromstring(r.build(x,3)); assert set(r.bins)=={'bin_good','bin_reject','bin_structural'}
    for key,spec in r.bin_specs.items():
        geoms=root.findall(f'.//body[@name="{key}"]/geom'); assert len(geoms)==17 and geoms[0].get('type')=='cylinder'; assert all(g.get('condim')=='4' for g in geoms); assert spec['rim']==pytest.approx(.054)
    from types import SimpleNamespace
    assert destination_for(SimpleNamespace(fused=True,defective=True),r.bins)=='bin_structural'
