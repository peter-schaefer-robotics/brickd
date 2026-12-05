"""Phased VLA controller (smolvla_phased): prompt/overlay per skill, scripted inspection, slip recovery.

The VLA is replaced by scripted skills so the orchestration is tested without a trained checkpoint.
"""
import numpy as np
import pytest
from src.common import PROMPT_PICK, PROMPT_PLACE, PROMPT_COMBINED


@pytest.fixture(autouse=True)
def _legacy_slot_layout(monkeypatch):
    # Written for the legacy 6-slot / centre-box layout (deterministic scenes); uniform placement has its own tests.
    monkeypatch.setenv('SO101_PLACEMENT', 'slots')



def scripted_policy_step(calls, slip_once, grasp_offset=(0., 0.)):
    def policy_step(self, prompt, until, limit=300, on_frame=None):
        e = self.e; t = self.teacher; c = e.cfg; cond = self.conditioning
        opened, closed = c['robot']['open'], c['robot']['closed']
        calls.append((prompt, cond.target is not None, cond.bin_node is not None))
        if prompt in (PROMPT_PICK, PROMPT_COMBINED):
            # Teacher primitives on the ground-truth brick (stand-in for a trained policy).
            from src.sim.duplo import grasp_dz
            brick = next(b for b in e.rnd.bricks if b.name == self.physical_id(cond.target))
            p = e.brick_position(brick.name); yaw = t.grasp_target_yaw(brick)
            grasp_open = float(c['teacher'].get('grasp_open', opened))
            yaw = t.grasp_yaw(brick, p, yaw, grasp_open, c['teacher']['approach_height'])
            lateral, height = grasp_offset
            p += [lateral * np.cos(yaw), lateral * np.sin(yaw), height]
            last_teacher_command = t.last_command
            t.move(p + [0, 0, .09], yaw, grasp_open, vertical_weight=.025)
            t.move(p + [0, 0, c['teacher']['approach_height']], yaw, grasp_open, vertical_weight=.025)
            t.follow_line(p + [0, 0, grasp_dz(brick.kind)], yaw, grasp_open, vertical_weight=.055, speed=c['teacher'].get('descent_speed'))
            t.close_on(brick, closed)
            t.follow_line(e.xyz + [0, 0, .056], yaw, closed, vertical_weight=.035)
            if prompt == PROMPT_PICK:
                # The actual VLA never updates the teacher's cached command.
                t.last_command = last_teacher_command
                return until()
        if slip_once is not None and not slip_once.get('done'):
            slip_once['done'] = True
            q = e.q; q[-1] = opened; t.hold(q, 40)  # drop the brick mid-transport
            return until()
        from src.sim.geometry import drop_point
        brick = next((b for b in e.rnd.bricks if len(t.contacts(b.name)) == 2), None)
        if brick is None: return until()
        binpos, level = drop_point(e, brick, self.conditioning.target_bin_id); high = c['teacher']['transport_height']
        release = max(binpos[2] + e.rnd.bin_specs[self.conditioning.target_bin_id]['rim'] + brick.size[2] / 2 + .010, level + brick.size[2] / 2 + .018)
        t.move([*binpos[:2], max(high, release + .012)], None, closed, vertical_weight=.008)
        t.move([*binpos[:2], release], None, closed, vertical_weight=.008)
        t.release(brick, opened); t.move([*binpos[:2], high], None, opened, vertical_weight=.008); t.hold(e.q, 30)
        return until()
    return policy_step


def run(seed, slip=False, max_cycles=4, grasp_offset=(0., 0.)):
    from src.sim.env import SO101Env
    from src.control.run_sim import SimExecutor
    e = SO101Env(dr_profile='full_dr', gripper_model='flex', wrist_color_mode='rgb')
    e.reset(seed=seed, options={'task': 0, 'brick_count': 1})
    calls = []
    from src.perception.anomaly import OracleFusion
    ex = SimExecutor(e, 'smolvla_phased', runner=None, fusion=OracleFusion(e))
    ex.policy_step = scripted_policy_step(calls, {} if slip else None, grasp_offset).__get__(ex)
    try: return ex.run(max_cycles=max_cycles), calls
    finally: e.close()


@pytest.mark.parametrize('seed', [1001, 1002])
def test_inspect_path_prompts_and_overlays(seed):
    result, calls = run(seed)
    # Unknown bin: PICK sees the crosshair only, PLACE sees the blue circle only; the inspection is scripted.
    assert calls[:2] == [(PROMPT_PICK, True, False), (PROMPT_PLACE, False, True)], calls
    sort = [d for d in result['decisions'] if d['phase'] in ('INSPECT', 'SORT')]
    assert sort and sort[0]['success'], result


def test_slip_recovers_with_combined_prompt():
    result, calls = run(1001, slip=True)
    prompts = [p for p, *_ in calls]
    assert prompts[:2] == [PROMPT_PICK, PROMPT_PLACE], calls
    # After the drop the bin is already known: re-pick goes straight to COMBINED with both overlays.
    assert (PROMPT_COMBINED, True, True) in calls[2:], calls
    assert any('recovered' in d for d in result['decisions']), result
    assert any(d['success'] for d in result['decisions'][1:]), result


def test_off_center_pick_survives_inspection():
    result, calls = run(1002, max_cycles=2, grasp_offset=(-.008, .005))
    assert calls[:2] == [(PROMPT_PICK, True, False), (PROMPT_PLACE, False, True)], (calls, result)
