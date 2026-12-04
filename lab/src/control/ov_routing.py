"""Fail-closed device routing for full-policy OpenVINO graphs (#40374)."""
from pathlib import Path
import hashlib,time
import numpy as np
import yaml
ROUTES=(('NPU','f16'),('GPU','f32'),('GPU','f16'),('CPU','f32'))

def errors(actual: np.ndarray,reference: np.ndarray) -> tuple[float,float]:
    a,b=np.asarray(actual,dtype=np.float64),np.asarray(reference,dtype=np.float64)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():return float('inf'),float('inf')
    absolute=float(np.max(np.abs(a-b)));return absolute,absolute/max(float(np.max(np.abs(b))),1e-8)

def digest(path: Path) -> str:
    h=hashlib.sha256()
    for p in (path,path.with_suffix('.bin')):
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def auto_route(path: Path,examples: list[dict],references: list[np.ndarray],output: Path,transform=None) -> dict:
    import openvino as ov
    if not examples or len(examples)!=len(references):raise ValueError('representative references required')
    core=ov.Core();rows=[]
    for device,precision in ROUTES:
        row={'device':device,'precision':precision,'passed':False}
        try:
            compiled=core.compile_model(str(path),device,{'INFERENCE_PRECISION_HINT':precision}); results=[];lat=[]
            for x,ref in zip(examples,references):
                t=time.perf_counter();actual=compiled(x)[compiled.output(0)];lat.append((time.perf_counter()-t)*1000);results.append(errors(transform(actual) if transform else actual,transform(ref) if transform else ref))
            row.update(max_abs_err=max(x[0] for x in results),rel_err=max(x[1] for x in results),median_ms=float(np.median(lat)),device_name=str(core.get_property(device,'FULL_DEVICE_NAME')))
            row['passed']=row['max_abs_err']<=.01 and row['rel_err']<=.05
            # Report GPU f16 result, but never silently route to the known bad mode.
            row['eligible']=row['passed'] and (device,precision)!=('GPU','f16')
        except Exception as exc:row.update(error=str(exc),eligible=False)
        rows.append(row)
    eligible=[r for r in rows if r.get('eligible')]; report={'sha256':digest(path),'openvino_version':ov.__version__,'samples':len(examples),'routes':rows,'selected':min(eligible,key=lambda r:r['median_ms']) if eligible else None}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(yaml.safe_dump(report,sort_keys=False))
    if not eligible:raise RuntimeError('no parity-verified OpenVINO route')
    return report

def verified_route(path: Path,map_path: Path,core) -> tuple[str,str]:
    import openvino as ov
    report=yaml.safe_load(map_path.read_text());r=report['selected']
    if report['sha256']!=digest(path) or report['openvino_version']!=ov.__version__ or not r or not r['passed'] or not r['eligible'] or r['max_abs_err']>.01 or r['rel_err']>.05:raise ValueError('stale or invalid device map')
    if (r['device'],r['precision'])==('GPU','f16') or str(core.get_property(r['device'],'FULL_DEVICE_NAME'))!=r['device_name']:raise ValueError('device changed or unsafe precision')
    return r['device'],r['precision']
