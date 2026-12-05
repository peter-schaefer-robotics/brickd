"""`main`'s VLA as a sorter skill: the minimal adapter that tries `main`'s SmolVLA in the sorter's loop in place of
variant A's grasp or release.

What `main`'s model sees, as in its training (configs/vla_bench.yaml, src/perception/canonical_view.py):
- the canonical top view (256x256, rendered from the top camera's RGB-D) with a green crosshair on the target brick
  and a blue circle around the target box;
- the wrist camera;
- a 25-value state: the 18 telemetry values plus the target's position and yaw and the box's position.
The sorter supplies the target and the box from its own survey, not from the simulator's truth, and they stay frozen
for the whole skill, as `main`'s PolicyConditioning keeps them.

Roles:
- pick: from the parked pose (where `main`'s episodes start) until the brick is held 45 mm up (`main`'s PICK).
- place: from where the arm is after the station until the brick is let go over the box (`main`'s PLACE).

Until `main`'s production model exists, only its 3-way bench checkpoint (IntelHack/so101-vla-bench) can be plugged
in. That model knows only the combined prompt and always saw the good bin circled, so it runs as role pick with
`prompt=BENCH_PROMPT, box='bin_good'`. Such a run tests the plumbing, not the idea: in its own scenes the model
reached 1 of 30.
"""
from pathlib import Path

import numpy as np

BENCH_PROMPT = 'pick up the brick at the green crosshair and place it in the blue-circled good bin'
EXECUTED = 8  # actions executed per chunk, as in `main`'s bench


class MainSkill:
    """Same interface as pipeline.Skill (run, stopped, backend), plus condition(): the target and box to mark."""

    def __init__(self, checkpoint, role='pick', prompt=None, box=None, device='cpu', save_views=None):
        from src.common import PROMPT_PICK, PROMPT_PLACE, config
        from src.control.policy import PolicyRunner
        from src.perception.canonical_view import CanonicalView, PolicyConditioning
        self.runner = PolicyRunner(str(checkpoint), device=device, seed=42, self_contained=True)
        self.runner.cfg.n_action_steps = EXECUTED
        self.cond = PolicyConditioning(CanonicalView(**config()['canonical_view']), wrist_color_mode='rgb')
        self.role, self.box, self.backend = role, box, f'pytorch {device} (main)'
        self.prompt = prompt or (PROMPT_PICK if role == 'pick' else PROMPT_PLACE)
        self.save_views, self.views, self.stopped = save_views, 0, None

    def condition(self, sorter, node=None, box=None):
        """Freeze the crosshair on the target brick (pick) and the circle around the box, both from the survey."""
        box = box or self.box
        graph = {'nodes': {}, 'bins': {}}
        if node is not None:
            graph['nodes']['target'] = {k: np.asarray(node[k], float) if k in ('pos_3d', 'size_3d') else node[k]
                                        for k in ('pos_3d', 'yaw', 'size_3d', 'symmetry') if k in node}
        if box is not None:
            graph['bins'][box] = {'pos_3d': np.asarray(sorter.bins[box]['pos_3d'], float)}
        self.cond.select(graph, 'target' if node is not None else None, box)

    def observation(self, e):
        """The policy input: the env's state and wrist image, the top camera rendered into the marked canonical view."""
        raw = e.observe()
        rgb, depth, _, K, T = e.camera('top', noise=False)
        raw.update({'observation.images.top': rgb, 'top_depth': depth, 'top_K': K, 'top_T': T})
        return self.cond.prepare(raw)

    def run(self, sorter, done, limit, extra_state=None, prompt=None, guard=None):
        """As pipeline.Skill.run: execute action chunks until done() or `limit` control ticks; guard() stops at once."""
        e, ticks, self.stopped = sorter.e, 0, None
        sorter.insp.ms.setdefault('policy', [])
        self.runner.reset()
        first = True
        while ticks < limit:
            obs = self.observation(e)
            if first and self.save_views:
                self.save_view(obs)
            first = False
            for action in sorter.insp.timed('policy', lambda: self.runner.chunk(obs, prompt or self.prompt)):
                sorter.arm.tick(np.asarray(action, float), True)
                ticks += 1
                if done():
                    return True
                if guard is not None and (why := guard()):
                    self.stopped = why
                    return False
        self.stopped = 'time limit'
        return False

    def save_view(self, obs):
        """The marked top view next to the wrist image, as the policy got them at the start of a run."""
        import cv2
        out = Path(self.save_views)
        out.mkdir(parents=True, exist_ok=True)
        top, wrist = obs['observation.images.top'], obs['observation.images.wrist']
        wrist = cv2.resize(wrist, (top.shape[1], top.shape[0]), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f'main_{self.role}_{self.views:02d}.png'), np.concatenate([top, wrist], axis=1)[..., ::-1])
        self.views += 1
