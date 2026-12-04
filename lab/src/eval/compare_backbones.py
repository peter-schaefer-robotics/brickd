"""Run independent checkpoint comparisons on identical reset seeds."""
from pathlib import Path
import json,subprocess,sys
from src.eval.report_failures import write

def compare_backbones(entries: list[str],seeds: list[int],output: Path,device: str='cpu',wrist: str='rgb') -> dict:
    output.parent.mkdir(parents=True,exist_ok=True);reports={}
    for entry in entries:
        name,path=entry.split('=',1)
        if not name.replace('_','').replace('-','').isalnum():raise ValueError('invalid run label')
        report=output.parent/(output.stem+'_'+name+'.json'); spec=json.loads(Path(path).read_text()) if path.endswith('.json') else {'checkpoint':path}; path=spec['checkpoint'];cmd=[spec.get('python',sys.executable),'-m','src.eval.eval_swap','--seeds',*map(str,seeds),'--device',spec.get('device',device),'--wrist-color-mode',spec.get('wrist',wrist),'--output',str(report)]
        if path!='oracle':cmd+=['--checkpoint',path]
        for key in ('ir','device_map','flow_steps','ov_device','profile','ir_variants','disturbance','calibration_offset_mm'):
            if key in spec:cmd+=['--'+key.replace('_','-'),str(spec[key])]
        if spec.get('adaptive_budget'):cmd+=['--adaptive-budget']
        if spec.get('semantic_monitor'):cmd+=['--semantic-monitor']
        if report.exists():report.unlink()
        subprocess.run(cmd,check=False)
        if not report.exists():raise RuntimeError(f'{name} evaluation did not produce a report')
        reports[name]=json.loads(report.read_text())
    write(reports,output);return reports
