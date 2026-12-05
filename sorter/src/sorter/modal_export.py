"""SmolVLA as an OpenVINO IR: the sorter's variant A policy, checked against PyTorch and timed.

    modal run src/sorter/modal_export.py::main --policy grasp_release_smolvla_v3 --prompt "grasp the brick below the gripper"

The graph is the policy's action sampling, as in the lab's src/training/export_openvino.py: camera images, the
normalized state, the prompt's tokens (padded to the tokenizer's fixed length), its attention mask and the flow
noise in; one chunk of normalized actions out, with the 10 denoising steps unrolled. Weights are stored as FP16.
The same inputs go through PyTorch and the IR (OpenVINO CPU, f32), and the largest difference is reported. Then
both are timed per chunk on the container's CPU (an Intel Xeon). The IR and report go to
/vol/runs/policies/<policy>/openvino/. On the Core Ultra laptop, src/sorter/bench.py --ir <model.xml> times it
on CPU, GPU and NPU.
"""
import json
import time
from pathlib import Path

import modal

app = modal.App('so101-export')
volume = modal.Volume.from_name('so101-vision')
image = (modal.Image.debian_slim(python_version='3.12').apt_install('libgl1', 'libglib2.0-0', 'ffmpeg')
         .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', 'lerobot[smolvla]==0.4.4', 'openvino==2026.3.1'))


@app.function(image=image, cpu=8.0, memory=32768, volumes={'/vol': volume}, timeout=3600)
def export(policy: str, prompt: str, runs: int = 10):
    import numpy as np
    import openvino as ov
    import torch
    import torch.nn.functional as F
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    volume.reload()
    root = Path(f'/vol/runs/policies/{policy}')
    ckpt = root / 'model' if (root / 'model/model.safetensors').exists() else root
    torch.manual_seed(0)
    from lerobot.configs.policies import PreTrainedConfig
    cfg = PreTrainedConfig.from_pretrained(str(ckpt))
    cfg.device = 'cpu'  # trained on a GPU; the export runs on the CPU
    model = SmolVLAPolicy.from_pretrained(str(ckpt), config=cfg).to('cpu').eval()
    pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt),
                                      preprocessor_overrides={'device_processor': {'device': 'cpu'}})
    image_keys = list(cfg.image_features)
    length = int(cfg.tokenizer_max_length)
    g = torch.Generator().manual_seed(0)

    def sample():
        """One observation as the sorter gives it (random pixels and a random state: parity and speed only)."""
        b = {k: torch.rand(*ft.shape, generator=g) for k, ft in cfg.image_features.items()}
        b['observation.state'] = torch.randn(cfg.input_features['observation.state'].shape[0], generator=g) * .3
        b['task'] = prompt
        batch = pre(b)
        tokens, mask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        if tokens.shape[-1] < length:
            tokens, mask = F.pad(tokens, (0, length - tokens.shape[-1])), F.pad(mask, (0, length - mask.shape[-1]))
        noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
        return [batch[k] for k in image_keys] + [batch['observation.state'], tokens, mask, noise]
    names = image_keys + ['observation.state', OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, 'flow_noise']

    class Sampler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = model

        def forward(self, *v):
            n = len(image_keys)
            batch = dict(zip(image_keys, v[:n]))
            batch['observation.state'] = v[n]
            batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK] = v[n + 1], v[n + 2]
            images, masks = self.p.prepare_images(batch)
            state = self.p.prepare_state(batch)
            actions = self.p.model.sample_actions(images, masks, v[n + 1], v[n + 2], state, noise=v[n + 3])
            return actions[:, :, :int(cfg.output_features['action'].shape[0])]  # the arm's joints, not the padding

    wrapper = Sampler().eval()
    examples = [sample() for _ in range(3)]
    with torch.inference_mode():
        reference = [wrapper(*x).float().numpy() for x in examples]
        t = time.perf_counter()
        for _ in range(3):
            wrapper(*examples[0])
        torch_ms = (time.perf_counter() - t) / 3 * 1000
    t = time.perf_counter()
    ir = ov.convert_model(wrapper, example_input=tuple(examples[0]))
    for port, name in zip(ir.inputs, names):
        port.get_tensor().set_names({name})
    ir.reshape({name: list(v.shape) for name, v in zip(names, examples[0])})  # static: the NPU needs it
    ir.output(0).get_tensor().set_names({'actions'})
    out = root / 'openvino'
    out.mkdir(parents=True, exist_ok=True)
    ov.save_model(ir, str(out / 'model.xml'), compress_to_fp16=True)
    convert_s = time.perf_counter() - t
    core = ov.Core()
    compiled = core.compile_model(str(out / 'model.xml'), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32', 'PERFORMANCE_HINT': 'LATENCY'})
    feed = lambda x: {name: v.numpy() for name, v in zip(names, x)}
    errors = [float(np.max(np.abs(np.asarray(compiled(feed(x))[compiled.output(0)]) - ref))) for x, ref in zip(examples, reference)]
    request = compiled.create_infer_request()
    request.infer(feed(examples[0]))
    ms = []
    for _ in range(runs):
        t = time.perf_counter()
        request.infer(feed(examples[0]))
        ms.append((time.perf_counter() - t) * 1000)
    report = {'policy': policy, 'prompt': prompt, 'inputs': {n: list(v.shape) for n, v in zip(names, examples[0])},
              'chunk': [cfg.chunk_size, int(cfg.output_features['action'].shape[0])], 'flow_steps': cfg.num_steps,
              'weights': 'fp16', 'convert_s': round(convert_s, 1), 'max_abs_error_normalized_actions': round(max(errors), 5),
              'cpu': core.get_property('CPU', 'FULL_DEVICE_NAME'), 'threads': torch.get_num_threads(),
              'openvino_cpu_f32_ms_per_chunk': {'median': round(float(np.median(ms)), 1), 'p90': round(float(np.percentile(ms, 90)), 1)},
              'pytorch_cpu_ms_per_chunk': round(torch_ms, 1)}
    (out / 'export.json').write_text(json.dumps(report, indent=1))
    (out / 'model.json').write_text(json.dumps(report, indent=1))  # the spec the lab's PolicyRunner reads next to an IR
    volume.commit()
    return report


@app.local_entrypoint()
def main(policy: str = 'grasp_release_smolvla_v3', prompt: str = 'grasp the brick below the gripper'):
    print(json.dumps(export.remote(policy, prompt), indent=1))
