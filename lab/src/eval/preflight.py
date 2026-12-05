"""Read-only preflight checklist. No motor commands, no fabricated device checks."""
import argparse,json,importlib.util
from pathlib import Path
import yaml,numpy as np
from src.common import config

def check_calibration(path: Path) -> dict:
    data=yaml.safe_load(path.read_text());T=np.asarray(data['base_from_optical']);K=np.asarray(data['K']);r=float(data['reprojection_rms_px']);ok=T.shape==(4,4) and K.shape==(3,3) and np.isfinite(T).all() and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and np.allclose(T[3],[0,0,0,1]) and np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=.01) and np.linalg.det(T[:3,:3])>.99 and 0<=r<=1.5
    return {'passed':bool(ok),'rms_px':r}

def check(path: Path,gravity: Path,sysid: Path,ir: Path|None,device_map: Path|None,cameras: bool=False) -> dict:
    rows={}
    def run(name,fn):
        try:rows[name]=fn()
        except Exception as exc:rows[name]={'passed':False,'reason':str(exc)}
    run('charuco',lambda:check_calibration(path))
    def load_gravity():
        data=yaml.safe_load(gravity.read_text());w=np.asarray(data['weights']);r=np.asarray(data['rmse_nm']);return {'passed':bool(w.shape==(23,6) and r.shape==(6,) and np.isfinite(w).all() and np.isfinite(r).all()),'rmse_nm':r.tolist()}
    def load_sysid():
        data=yaml.safe_load(sysid.read_text());j=data['joints'];return {'passed':len(j)==6 and all(0<=v['latency_frames']<=2 and np.isfinite(v['rmse_rad']) for v in j),'model':data.get('model')}
    run('gravity',load_gravity);run('sysid',load_sysid)
    c=config();w=np.asarray(c['workspace']);s=c['safety'];rows['watchdog']={'passed':bool(w.shape==(2,3) and np.all(w[1]>w[0]) and all(np.all(np.asarray(s[k],float)>0) for k in ('tracking_error','load_residual','stall_ticks','max_observation_age')) and c['robot']['max_relative_target']>0),'workspace':w.tolist(),'settings':s,'hardware_estop_verified':False}
    if ir and device_map:
        def route():
            import openvino as ov
            from src.control.ov_routing import verified_route
            d,p=verified_route(ir,device_map,ov.Core());return {'passed':True,'device':d,'precision':p}
        run('openvino',route)
    else:rows['openvino']={'passed':False,'reason':'provide verified IR and device map'}
    if cameras:
        def inspect():
            import pyrealsense2 as rs
            devices=list(rs.context().query_devices());return {'passed':bool(devices),'devices':[d.get_info(rs.camera_info.name) for d in devices],'live_stream_verified':False}
        run('cameras',inspect)
    else:rows['cameras']={'passed':False,'reason':'camera enumeration not requested'}
    return {'passed':all(x['passed'] for x in rows.values()),'checks':rows,'manual_checks':['physical e-stop','joint signs and gripper scaling','camera slot order','unloaded replay at reduced speed']}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--camera',type=Path,default=Path('camera_extrinsics.yaml'));p.add_argument('--gravity',type=Path,default=Path('configs/gravity_calib.yaml'));p.add_argument('--sysid',type=Path,default=Path('configs/sysid_fitted.yaml'));p.add_argument('--ir',type=Path);p.add_argument('--device-map',type=Path);p.add_argument('--cameras',action='store_true');p.add_argument('--output',type=Path,default=Path('preflight.json'));a=p.parse_args();r=check(a.camera,a.gravity,a.sysid,a.ir,a.device_map,a.cameras);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));raise SystemExit(0 if r['passed'] else 1)
