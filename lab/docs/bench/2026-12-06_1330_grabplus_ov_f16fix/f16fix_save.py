import re, json, numpy as np, openvino as ov
from pathlib import Path
H = Path.home(); src = H / 'so101-models/grabplus10k_ov_f32/openvino/model.xml'
dst = H / 'so101-models/grabplus10k_ov_f16fix'; (dst / 'openvino').mkdir(parents=True, exist_ok=True)
m = ov.Core().read_model(str(src))
mm = [o for o in m.get_ordered_ops() if o.get_type_name() == 'MatMul' and 'connector.modality_projection.proj' in o.get_friendly_name()]
assert len(mm) == 1, mm
m.add_outputs([mm[0].output(0)])
m.outputs[-1].get_tensor().set_names({'f16fix_connector_proj'})
ov.save_model(m, str(dst / 'openvino/model.xml'), compress_to_fp16=True)
ck = H / 'so101-models/grabplus10k_ov_f32'
for f in ck.iterdir():
    if f.name != 'openvino' and not (dst / f.name).exists(): (dst / f.name).symlink_to(f.readlink())
(dst / 'openvino/f16fix.json').write_text(json.dumps({'source_ir': str(src.resolve()), 'fix': 'extra model output on connector.modality_projection.proj MatMul (breaks the buggy GPU f16 fusion of that FC with the following x sqrt(960) Multiply); output 0 = actions unchanged',
    'use': 'SO101_POLICY_BACKEND=openvino SO101_OV_DEVICE=GPU SO101_OV_PRECISION=f16', 'date': '2026-12-06'}, indent=1))
print([o.get_any_name() for o in m.outputs])
