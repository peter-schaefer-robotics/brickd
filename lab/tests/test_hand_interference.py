"""Visible interference geometry, dataset audit and optional real MuJoCo contact test."""
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from src.sim.hand import add_hand,plan_hand,interpolate_path,HAND_NAME,HAND_KINDS
from src.eval.perturbations import DisturbanceSchedule
from src.eval.disturbance_report import audit
from src.common import config,ROOT


def test_hand_xml_deterministic_and_does_not_change_layout(tmp_path):
    from src.sim.randomizer import Randomizer
    x=tmp_path/'source.xml';x.write_text('<mujoco><compiler meshdir="assets"/><option/><worldbody><body><camera name="wrist_cam" pos="0 0 0"/></body></worldbody><actuator/></mujoco>')
    c=config(); c['gripper']['model']='rigid'  # minimal XML has no gripper body (flex is the config default now)
    a=Randomizer(c,42,'full_dr');b=Randomizer(c,42,'full_dr')
    xml0=ET.fromstring(a.build(x,2,brick_count=6));xml1=ET.fromstring(b.build(x,2,brick_count=6,include_hand=True));world=xml1.find('worldbody');hand=world.find(f'body[@name="{HAND_NAME}"]')
    assert hand is not None and hand.get('mocap')=='true';assert len(hand.findall('geom'))==9
    assert [g.get('name') for g in hand.findall('geom') if g.get('contype')=='1']==['human_contact_tip']
    world.remove(hand);assert ET.tostring(xml0)==ET.tostring(xml1)
    assert ET.tostring(add_hand(ET.Element('worldbody'),42))==ET.tostring(add_hand(ET.Element('worldbody'),42))


def test_hand_plan_bounded_speed_and_obstacles():
    center=np.array([.22,.04,.012]);size=np.array([.032,.032,.024]);rng=np.random.default_rng(42)
    p=plan_hand(center,size,0.,[],rng);assert p is not None and .035<=p.requested_shift<=.065
    frames=interpolate_path(p.points,30,.15);assert np.max(np.linalg.norm(np.diff(frames,axis=0),axis=1))*30<=.151
    assert p.points[:,2].min()>=.010; assert np.allclose(frames[[0,-1]],p.points[[0,-1]])
    assert plan_hand(center,size,0.,[(center,.30)],np.random.default_rng(42)) is None
    p=plan_hand(center,size,0.,[],np.random.default_rng(42),'hand_occlude');assert p.requested_shift==0 and p.points[:,2].min()>.10


def test_disturbance_coverage_no_false_success():
    a=[{'disturbance':None},{'disturbance':'hand_steal','hand_contacts':2,'hand_shift_m':.04},{'disturbance':'hand_steal','hand_contacts':0,'hand_shift_m':.04},{'disturbance':'external_slip','external_slip_verified':True},{'disturbance':'hand_repeat','hand_contacts':4,'hand_shift_m':.07,'hand_repetitions':1}]
    r=audit(a,[{'disturbance':'hand_rotate'}]);assert r['verified_hand_episodes']==1 and r['invalid_hand_episodes']==2 and r['external_slips_verified']==1 and r['disturbed_accepted']==4
    for k in HAND_KINDS:assert DisturbanceSchedule(k).ready(.015,.06,0,False) and not DisturbanceSchedule(k).ready(.015,.02,0,False)
    assert DisturbanceSchedule('external_slip').ready(.01,.03,.04,True)


def test_actual_mocap_contact_if_available():
    mj=pytest.importorskip('mujoco')
    # Isolated real rigid body + actor geometry; independent of robot assets.
    root=ET.fromstring('<mujoco><option timestep=".002"/><worldbody><geom type="plane" size="1 1 .1" friction=".3 .005 .0001"/><body name="brick_0" pos=".22 .04 .012"><freejoint/><geom type="box" size=".016 .016 .012" mass=".008" condim="4" friction=".3 .005 .0001"/></body></worldbody></mujoco>')
    add_hand(root.find('worldbody'),42);m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));d=mj.MjData(m)
    from scipy.spatial.transform import Rotation
    p=plan_hand(np.array([.22,.04,.012]),np.array([.032,.032,.024]),0.,[],np.random.default_rng(42));assert p is not None
    mid=int(m.body_mocapid[m.body(HAND_NAME).id]);d.mocap_quat[mid]=np.roll(Rotation.from_euler('z',np.arctan2(p.direction[1],p.direction[0])).as_quat(),1);d.mocap_pos[mid]=p.points[0]
    for _ in range(100):mj.mj_step(m,d)
    initial=d.qpos[:3].copy();contact=False
    path=interpolate_path(p.points,500,.15)
    for point in path:
        d.mocap_pos[mid]=point;mj.mj_step(m,d)
        contact |= any(m.geom(c.geom1).name=='human_contact_tip' or m.geom(c.geom2).name=='human_contact_tip' for c in d.contact[:d.ncon])
    assert contact and np.linalg.norm(d.qpos[:2]-initial[:2])>.025
