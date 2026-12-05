"""Collect near-miss states from closed-loop production SmolVLA rollouts."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from src.common import PROMPT_COMBINED, PROMPT_PICK
from src.control.run_sim import SimExecutor
from src.perception.anomaly import OracleFusion
from src.sim.env import SO101Env
from src.sim.randomizer import SCATTER_CAPACITY
from src.sim.recovery import brick_poses


def condition_node(node):
    if node is None:
        return None
    return {key: np.asarray(node[key]).tolist()
            for key in ('pos_3d', 'yaw', 'size_3d') if key in node}


class FailureAttempt:
    def __init__(self, executor, target, phase, prompt, scene, count):
        self.ex = executor
        self.env = env = executor.e
        self.target = target
        self.count = count
        self.origin = env.brick_position(target)
        self.samples = []
        self.events = {}
        self.lifted = False
        self.released_in_bin = False
        self.destination = executor.conditioning.target_bin_id
        self.previous_grip = env.q[-1]
        self.meta = {
            'seed': env.seed_value, 'scene': scene, 'phase': phase, 'prompt': prompt,
            'target': target, 'target_kind': next(b.kind for b in env.rnd.bricks if b.name == target),
            'destination': self.destination, 'attempt_frame': env.frame,
        }

    def tick(self):
        env = self.env
        q, tcp, pos = env.q, env.xyz, env.brick_position(self.target)
        xy = float(np.linalg.norm(tcp[:2] - pos[:2]))
        lift = pos[2] - self.origin[2]
        contacts = len(self.ex.teacher.contacts(self.target))
        if lift >= .025 and contacts == 2:
            self.lifted = True
        if self.lifted and self.destination and env.in_bin(self.target, self.destination):
            self.released_in_bin = True
        if self.lifted and lift < .018 and contacts < 2:
            self.events.setdefault('lift lost', env.frame)
        if not self.lifted:
            if np.linalg.norm(pos[:2] - self.origin[:2]) > .01:
                self.events.setdefault('brick nudged >1 cm', env.frame)
            if self.previous_grip >= .30 > q[-1] and contacts < 2 and .01 < xy <= .05:
                self.events.setdefault('off-centre close', env.frame)
        self.previous_grip = q[-1]
        # Label starts close enough for a correction, with the brick back at
        # table height. Keep adjacent event frames and subsample the dwell.
        if xy > .05 or abs(tcp[2] - pos[2]) > .085 or abs(lift) > .018:
            return
        if env.frame % 3 and env.frame not in self.events.values():
            return
        conditioning = self.ex.conditioning
        self.samples.append({
            **self.meta, 'frame': env.frame, 'q': q.tolist(), 'gripper': float(q[-1]),
            'tcp': tcp.tolist(), 'tcp_xy_error_m': xy, 'brick_poses': brick_poses(env),
            'target_conditioning': condition_node(conditioning.target),
            'bin_conditioning': condition_node(conditioning.bin_node),
        })

    def failed_states(self, *, timed_out):
        reason = next((name for name in ('lift lost', 'brick nudged >1 cm', 'off-centre close')
                       if name in self.events), 'pick timeout' if timed_out else None)
        if reason is None or self.released_in_bin or (self.lifted and reason != 'lift lost'):
            return []
        event = self.events.get(reason)
        # For a timeout use closest/lowest states. For an event prioritize
        # nearby snapshots, with temporal separation to avoid duplicate poses.
        def rank(sample):
            if event is not None:
                return abs(sample['frame'] - event)
            pose = sample['brick_poses'][self.target]['pos']
            return np.linalg.norm(np.asarray(sample['tcp']) - pose)
        selected = []
        for sample in sorted(self.samples, key=rank):
            if all(abs(sample['frame'] - other['frame']) >= 6 for other in selected):
                selected.append({**sample, 'reason': reason, 'event_frame': event})
            if len(selected) == self.count:
                break
        return sorted(selected, key=lambda row: row['frame'])


class FailureCollector(SimExecutor):
    def __init__(self, env, runner, scene, samples, emit, **kwargs):
        super().__init__(env, 'smolvla_phased', runner, oracle_scene=True,
                         fusion=OracleFusion(env), inference_horizon=25, **kwargs)
        self.scene, self.samples, self.emit = scene, samples, emit
        self.physical_target = None

    def _execute_phased(self, decision, graph, node, physical, before):
        self.physical_target = physical
        try:
            return super()._execute_phased(decision, graph, node, physical, before)
        finally:
            self.physical_target = None

    def policy_step(self, prompt, until, limit=300, on_frame=None):
        phase = {PROMPT_PICK: 'PICK', PROMPT_COMBINED: 'COMBINED'}.get(prompt)
        if phase is None or self.physical_target is None:
            return super().policy_step(prompt, until, limit, on_frame)
        attempt = FailureAttempt(self, self.physical_target, phase, prompt, self.scene, self.samples)
        self.on_policy_tick = attempt.tick
        try:
            success = super().policy_step(prompt, until, limit, on_frame)
        finally:
            self.on_policy_tick = None
        if not success:
            timed_out = self.e.frame - attempt.meta['attempt_frame'] >= limit
            for state in attempt.failed_states(timed_out=timed_out):
                self.emit(state)
        return success


def collect_scene(runner, seed, brick_count, samples, emit, *, pick_limit=360,
                  sort_limit=600, max_cycles=None):
    reset = {'task': 0, 'brick_count': brick_count,
             'scenario': 'single' if brick_count == 1 else 'scattered'}
    scene = {'reset': reset, 'profile': 'full_dr', 'gripper': 'flex',
             'wrist': 'rgb', 'telemetry': 'full_smoothed_force'}
    env = SO101Env(dr_profile=scene['profile'], gripper_model=scene['gripper'],
                   wrist_color_mode=scene['wrist'], telemetry_mode=scene['telemetry'])
    try:
        env.reset(seed=seed, options=reset)
        executor = FailureCollector(env, runner, scene, samples, emit,
                                    pick_limit=pick_limit, sort_limit=sort_limit)
        return executor.run(max_cycles=3 * brick_count + 3 if max_cycles is None else max_cycles)
    finally:
        env.close()


def scene_spec(value):
    try:
        seed, count = map(int, value.split(':'))
        if seed >= 0 and 1 <= count <= SCATTER_CAPACITY:
            return seed, count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected SEED:BRICK_COUNT within the simulator limits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scene', action='append', required=True, type=scene_spec)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--samples-per-attempt', type=int, default=3)
    parser.add_argument('--pick-limit', type=int, default=360)
    parser.add_argument('--sort-limit', type=int, default=600)
    parser.add_argument('--max-cycles', type=int)
    args = parser.parse_args()
    if min(args.samples_per_attempt, args.pick_limit, args.sort_limit) < 1:
        parser.error('sample count and frame limits must be positive')
    if args.max_cycles is not None and args.max_cycles < 2:
        parser.error('max cycles must allow a scan and at least one grasp attempt')
    from src.control.policy import PolicyRunner

    runner = PolicyRunner(str(args.checkpoint), device=args.device, image_codec='yuv420p')
    runner.cfg.n_action_steps = max(25, runner.cfg.n_action_steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        for seed, count in args.scene:
            n = 0

            def emit(row):
                nonlocal n
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                n += 1

            start = perf_counter()
            collect_scene(runner, seed, count, args.samples_per_attempt, emit,
                          pick_limit=args.pick_limit, sort_limit=args.sort_limit,
                          max_cycles=args.max_cycles)
            print(f'seed={seed} bricks={count} states={n} wall_s={perf_counter()-start:.2f}', flush=True)


if __name__ == '__main__':
    main()
