import os, re, sys, json, numpy as np, openvino as ov
from pathlib import Path
d = np.load(Path.home() / 'so101-bench/f16fix/feed.npz')
ir = str(Path.home() / 'so101-models/grabplus10k_ov_f32/openvino/model.xml')
core = ov.Core()
m = core.read_model(ir)
last = {}
for o in m.get_ordered_ops():
    n = o.get_friendly_name()
    mm = re.search(r'(vision_model\.encoder\.layers|text_model\.layers|lm_expert\.layers)\.(\d+)\.', n)
    if mm and o.get_type_name() == 'Add' and o.get_output_partial_shape(0).rank.get_length() == 3:
        key = (mm.group(1).split('.')[0], int(mm.group(2)))
        last.setdefault(key, []).append(o)
sel = []
for k in sorted(last):
    L = last[k]
    sel.append((k, L[-1]) if k[0] != 'lm_expert' else (k, L[3] if len(L) > 3 else L[-1]))  # expert: first call's layer output
    if k[0] == 'lm_expert': sel.append(((k[0]+'_last', k[1]), L[-1]))
print('n per key', {f'{a}{b}': len(v) for (a, b), v in sorted(last.items())}, file=sys.stderr)
outs = m.add_outputs([o.output(0) for _, o in sel])
feed = {n: d[n] for n in ('observation.images.camera2', 'observation.state', 'observation.language.tokens', 'observation.language.attention_mask')}
feed['flow_noise'] = d['noises'][0]
res = {}
for prec in ('f32', 'f16'):
    c = core.compile_model(m, 'GPU', {'INFERENCE_PRECISION_HINT': prec})
    r = c.infer_new_request(feed)
    res[prec] = [np.asarray(r[c.outputs[i]]).astype(np.float32) for i in range(len(c.outputs))]
    del c
for i, (k, o) in enumerate([(('final', 0), None)] + sel):
    a, b = res['f16'][i], res['f32'][i]
    print(f'{k[0]:14s}{k[1]:3d} absmax32 {np.abs(b).max():10.1f} maxerr {np.abs(a-b).max():9.4f} rel {np.abs(a-b).max()/max(np.abs(b).max(),1e-6):.4f} inf/nan16 {int((~np.isfinite(a)).sum())}')
