"""GPU f16 variants of the GRAB+ IR vs the GPU f32 reference (fixed feed + 4 fixed noises).
usage: var.py MODE...   MODE = base | asf:<x> | name:<regex> | type:<A,B> | all   (combine with +)"""
import os, re, sys, time, json
import numpy as np, openvino as ov
from pathlib import Path
d = np.load(Path.home() / 'so101-bench/f16fix/feed.npz')
ir = os.environ.get('IR', str(Path.home() / 'so101-models/grabplus10k_ov_f32/openvino/model.xml'))
core = ov.Core()
import openvino.opset13 as ops
def rescale(m, S):
    """RMSNorm f16 overflow fix: for every VLM text-model RMSNorm  x*rsqrt(mean(x^2)+eps)  ->  y=x/S;
    y*rsqrt(mean(y^2)+eps/S^2) (exact in f32; keeps x^2 below the f16 max 65504)."""
    eps_adds = [o for o in m.get_ordered_ops() if re.search(r'text_model\.(layers\.\d+\.)?\w*norm/aten::add', o.get_friendly_name())
                and o.get_type_name() == 'Add']
    n = 0
    for a in eps_adds:
        rm = a.input_value(0).get_node(); assert rm.get_type_name() == 'ReduceMean', rm
        pw = rm.input_value(0).get_node(); assert pw.get_type_name() == 'Power', pw
        x = pw.input_value(0)
        prefix = a.get_friendly_name().split('/aten::')[0]
        y = ops.multiply(x, ops.constant(np.array(1.0 / S, dtype=np.float32)))
        pw.input(0).replace_source_output(y.output(0))
        epsn = a.input_value(1).get_node(); assert epsn.get_type_name() == 'Constant'
        eps = epsn.get_data().astype(np.float32)
        a.input(1).replace_source_output(ops.constant(eps / (S * S)).output(0))
        muls = [t.get_node() for t in x.get_target_inputs() if t.get_node().get_type_name() == 'Multiply'
                and t.get_node().get_friendly_name().startswith(prefix)]
        assert len(muls) == 1, (prefix, [t.get_node().get_friendly_name() for t in x.get_target_inputs()])
        for i in range(2):
            if muls[0].input_value(i) == x: muls[0].input(i).replace_source_output(y.output(0))
        n += 1
    print('rmsnorms patched', n, 'eps', float(eps.ravel()[0]), file=sys.stderr)
    return n
for mode in sys.argv[1:]:
    m = core.read_model(ir); cfg = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f16'}
    marked = 0
    for part in mode.split('+'):
        if part.startswith('asf:'): cfg['ACTIVATIONS_SCALE_FACTOR'] = float(part[4:])
        elif part.startswith('rs:'):
            marked += rescale(m, float(part[3:]))
        elif part in ('xo', 'xocat'):
            first = [o for o in m.get_ordered_ops() if re.search(r'text_model\.layers\.0\.input_layernorm/aten::add', o.get_friendly_name())][0]
            cat = first.input_value(0).get_node().input_value(0).get_node().input_value(0).get_node()
            assert cat.get_type_name() == 'Concat', cat
            m.add_outputs([cat.output(0)] if part == 'xocat' else [cat.input_value(i) for i in range(cat.get_input_size())])
            marked += cat.get_input_size()
        elif part.startswith('h:'):   # expose hop(s) h of the image branch (concat input 0), e.g. h:1,2
            first = [o for o in m.get_ordered_ops() if re.search(r'text_model\.layers\.0\.input_layernorm/aten::add', o.get_friendly_name())][0]
            cat = first.input_value(0).get_node().input_value(0).get_node().input_value(0).get_node()
            hops = [int(x) for x in part[2:].split(',')]; node = cat.input_value(0).get_node(); outs = []
            for h in range(max(hops) + 1):
                if h in hops: outs.append(node.output(0)); print('expose', node.get_type_name(), node.get_friendly_name(), file=sys.stderr)
                node = node.input_value(0).get_node()
            m.add_outputs(outs); marked += len(outs)
        elif part == 'f32': cfg['INFERENCE_PRECISION_HINT'] = 'f32'
        elif part.startswith(('name:', 'type:')) or part == 'all':
            rx = re.compile(part[5:]) if part.startswith('name:') else None
            ty = set(part[5:].split(',')) if part.startswith('type:') else None
            for o in m.get_ordered_ops():
                if o.get_type_name() in ('Constant', 'Parameter', 'Result'): continue
                if part == 'all' or (rx and rx.search(o.get_friendly_name())) or (ty and o.get_type_name() in ty):
                    o.get_rt_info()['disable_fp16_compression_0'] = ''; marked += 1
    t = time.time(); c = core.compile_model(m, 'GPU', cfg); cs = time.time() - t
    r = c.create_infer_request()
    feed = {n: d[n] for n in ('observation.images.camera2', 'observation.state', 'observation.language.tokens', 'observation.language.attention_mask')}
    errs = []
    for i, n in enumerate(d['noises']):
        out = np.asarray(r.infer({**feed, 'flow_noise': n})[0]); assert out.shape == (1, 50, 6); errs.append(float(np.abs(out - d['ref_gpu_f32'][i]).max()))
    ms = []
    for _ in range(6):
        t = time.time(); r.infer({**feed, 'flow_noise': d['noises'][0]}); ms.append((time.time() - t) * 1000)
    print(json.dumps({'mode': mode, 'marked': marked, 'compile_s': round(cs, 1), 'max_err': round(max(errs), 4),
                      'errs': [round(e, 4) for e in errs], 'median_ms': round(float(np.median(ms)))}), flush=True)
    del r, c, m
