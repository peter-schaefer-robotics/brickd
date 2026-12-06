import re, sys, numpy as np, openvino as ov
from pathlib import Path
d = np.load(Path.home() / 'so101-bench/f16fix/feed.npz')
core = ov.Core(); m = core.read_model(str(Path.home() / 'so101-models/grabplus10k_ov_f32/openvino/model.xml'))
first = [o for o in m.get_ordered_ops() if re.search(r'text_model\.layers\.0\.input_layernorm/aten::add', o.get_friendly_name())][0]
cat = first.input_value(0).get_node().input_value(0).get_node().input_value(0).get_node()
sel = [('concat', cat)]
for i in range(cat.get_input_size()):
    node = cat.input_value(i).get_node()
    for h in range(4):
        sel.append((f'cat_in{i}_h{h}:{node.get_type_name()}:{node.get_friendly_name()[-50:]}', node))
        if node.get_input_size() == 0: break
        node = node.input_value(0).get_node()
sel = [(k, o) for k, o in sel if o.get_type_name() not in ('Constant', 'Parameter')]
m.add_outputs([o.output(0) for _, o in sel])
feed = {n: d[n] for n in ('observation.images.camera2', 'observation.state', 'observation.language.tokens', 'observation.language.attention_mask')}
feed['flow_noise'] = d['noises'][0]
res = {}
for prec in ('f32', 'f16'):
    c = core.compile_model(m, 'GPU', {'INFERENCE_PRECISION_HINT': prec}); r = c.infer_new_request(feed)
    res[prec] = [np.asarray(r[c.outputs[i]]).astype(np.float32) for i in range(len(c.outputs))]; del c
for i, (k, o) in enumerate([('final', None)] + sel):
    a, b = res['f16'][i], res['f32'][i]
    if a.shape != b.shape: print(k, a.shape, b.shape); continue
    e = np.abs(a - b); idx = np.unravel_index(e.argmax(), e.shape)
    print(f'{k:80s} {str(b.shape):16s} absmax32 {np.abs(b).max():9.2f} maxerr {e.max():9.3f} at {idx} f32={b[idx]:.2f} f16={a[idx]:.2f}')
