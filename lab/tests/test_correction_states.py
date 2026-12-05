import json
from pathlib import Path

import numpy as np
import pytest

from src.data.collect_failure_states import FailureAttempt
from src.sim.env import SO101Env
from src.sim.ik_teacher import Teacher
from src.sim.recovery import brick_poses, restore_start


@pytest.fixture(autouse=True)
def _legacy_slot_layout(monkeypatch):
    # Written for the legacy 6-slot / centre-box layout (deterministic scenes); uniform placement has its own tests.
    monkeypatch.setenv('SO101_PLACEMENT', 'slots')



# Actual failures from the 15k CPU smoke, including a nudged brick, both
# runtime prompts and a three-brick scene.
STATES = [json.loads(line) for line in
          (Path(__file__).parent / 'fixtures' / 'correction_states.jsonl').read_text().splitlines()]


@pytest.fixture
def env(state):
    scene = state['scene']
    env = SO101Env(render=False, dr_profile=scene['profile'], gripper_model=scene['gripper'],
                   wrist_color_mode=scene['wrist'], telemetry_mode=scene['telemetry'])
    try:
        env.reset(seed=state['seed'], options=scene['reset'])
        yield env
    finally:
        env.close()


def state_id(state):
    return str(state['seed'])


@pytest.mark.parametrize('state', STATES, ids=state_id)
def test_failure_state_roundtrip(state, env):
    replay = Teacher(env, phase_mode='vla')
    restore_start(replay, state)
    assert not replay.frames
    np.testing.assert_allclose(env.q, state['q'], atol=np.deg2rad(1), rtol=0)
    restored = brick_poses(env)
    assert set(restored) == set(state['brick_poses'])
    for name, pose in state['brick_poses'].items():
        assert np.linalg.norm(np.asarray(restored[name]['pos']) - pose['pos']) < .001
        np.testing.assert_allclose(restored[name]['quat'], pose['quat'])


@pytest.mark.parametrize('state', STATES[:3], ids=state_id)
def test_teacher_corrects_failure_state(state, env):
    dest = state['destination']
    rollout = Teacher(env, phase_mode='vla').run(start_state=state)
    assert rollout.success, rollout.reason
    assert rollout.disturbance_metrics['dagger_start']
    assert rollout.target_kind == state['target_kind']
    assert rollout.pick_frames is None
    first = rollout.frames[0]
    assert all(row['task'] == state['prompt'] for row in rollout.frames)
    np.testing.assert_allclose(first['observation.state'][-7:-4],
                               state['target_conditioning']['pos_3d'], atol=1e-7)
    if dest is None:
        assert all(not row['observation.state'][-3:].any() for row in rollout.frames)
    else:
        assert env.settled_in_bin(state['target'], dest)
        np.testing.assert_allclose(first['observation.state'][-3:],
                                   state['bin_conditioning']['pos_3d'], atol=1e-7)


def test_failure_sampling_prefers_separated_event_frames():
    attempt = FailureAttempt.__new__(FailureAttempt)
    attempt.events = {'lift lost': 50}
    attempt.lifted = True
    attempt.released_in_bin = False
    attempt.count = 3
    attempt.samples = [{'frame': n} for n in range(35, 65, 3)]
    result = attempt.failed_states(timed_out=False)
    assert len(result) == 3
    assert min(np.diff([r['frame'] for r in result])) >= 6
    assert {r['reason'] for r in result} == {'lift lost'}
    attempt.released_in_bin = True
    assert not attempt.failed_states(timed_out=True)
    attempt.released_in_bin = False
    attempt.events = {}
    assert not attempt.failed_states(timed_out=False)
