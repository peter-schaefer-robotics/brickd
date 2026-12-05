from src.chain.watchdog import Obs, PickWatchdog, WatchdogConfig


def run(wd, frames, start=0):
    """Feed observations until the watchdog stops saying continue; -> (decision, step)."""
    for k, obs in enumerate(frames, start):
        obs.step = k
        d = wd.update(obs)
        if d.kind != "continue":
            return d, k
    return d, k


def reach(n, gripper=1.0):
    return [Obs(0, gripper, False) for _ in range(n)]


def carry(n, lift=40.0, dist=200.0):
    return [Obs(0, 0.3, True, lift, dist) for _ in range(n)]


def test_normal_pick_and_place_is_never_aborted():
    wd = PickWatchdog()
    assert wd.start_task("B1 -> G1") == "policy"
    frames = reach(80) + carry(60) + [Obs(0, 1.0, False, 2.0, 20.0) for _ in range(30)]
    d, _ = run(wd, frames)
    assert d.kind == "continue" and wd.picked and wd.released_at_goal
    assert wd.attempt.picked_at == 80
    assert wd.attempt_done(True, "resting in G1").kind == "done"


def test_jaws_closed_on_nothing_aborts_long_before_the_budget():
    wd = PickWatchdog()
    wd.start_task("B1")
    d, step = run(wd, reach(60) + reach(100, gripper=0.02))
    assert d.kind == "abort" and d.reason == "jaws closed on nothing"
    assert step == 60 + wd.cfg.closed_empty_steps - 1 < wd.cfg.pick_budget_steps


def test_closing_on_the_brick_is_not_closed_on_nothing():
    wd = PickWatchdog()
    wd.start_task("B1")
    frames = reach(60) + [Obs(0, 0.3, True, 0.0) for _ in range(20)] + carry(20)   # jaws stop at the brick
    d, _ = run(wd, frames)
    assert d.kind == "continue" and wd.picked


def test_no_pickup_within_the_budget():
    wd = PickWatchdog(WatchdogConfig(pick_budget_steps=100))
    wd.start_task("B1")
    d, step = run(wd, reach(300))
    assert d.kind == "abort" and "no pickup" in d.reason and step == 100


def test_ladder_escalates_to_pick_only_then_scripted_then_operator():
    wd = PickWatchdog()
    seen = [wd.start_task("B1")]
    for _ in range(3):
        d = wd.attempt_done(False, "jaws closed on nothing")
        assert d.kind == "next"
        seen.append(d.strategy)
    assert seen == ["policy", "policy", "pick_only", "scripted_ik"]
    d = wd.attempt_done(False, "no bilateral jaw contact")
    assert d.kind == "ask_operator" and "all 4 attempts failed" in d.reason
    assert [a.outcome for a in wd.attempts] == ["failed"] * 4


def test_new_attempt_starts_clean():
    wd = PickWatchdog()
    wd.start_task("B1")
    run(wd, reach(60) + reach(100, gripper=0.0))
    assert wd.attempt_done(False, "jaws closed on nothing").strategy == "policy"
    d, _ = run(wd, reach(30) + carry(30))
    assert d.kind == "continue" and wd.picked and len(wd.attempts) == 2


def test_brick_lost_during_the_carry():
    wd = PickWatchdog()
    wd.start_task("B1 -> G1")
    frames = reach(50) + carry(40) + [Obs(0, 0.3, False, 0.0, 180.0) for _ in range(20)]
    d, step = run(wd, frames)
    assert d.kind == "abort" and d.reason == "brick lost during the carry"
    assert step == 90 + wd.cfg.carry_loss_steps - 1


def test_one_missed_tracker_frame_during_the_carry_is_tolerated():
    wd = PickWatchdog()
    wd.start_task("B1 -> G1")
    frames = reach(50) + carry(20) + [Obs(0, 0.3, False, 40.0, 150.0)] + carry(20)
    d, _ = run(wd, frames)
    assert d.kind == "continue"


def test_attempt_limit():
    wd = PickWatchdog(WatchdogConfig(attempt_limit_steps=200))
    wd.start_task("B1 -> G1")
    d, step = run(wd, reach(40) + carry(400))
    assert d.kind == "abort" and "attempt limit" in d.reason and step == 200


def test_unknown_object_pauses_and_resumes():
    wd = PickWatchdog()
    wd.start_task("B1")
    assert wd.update(Obs(10, 1.0, False, unknown_in_workspace=True)).kind == "pause"
    assert wd.update(Obs(11, 1.0, False)).kind == "continue"


def test_brick_outside_the_envelope_goes_to_the_operator():
    wd = PickWatchdog()
    wd.start_task("B1")
    d = wd.update(Obs(5, 1.0, False, in_envelope=False))
    assert d.kind == "abort"
    assert wd.attempt_done(False, d.reason).kind == "ask_operator"
    assert len(wd.attempts) == 1


def test_to_json_is_plain():
    import json
    wd = PickWatchdog()
    wd.start_task("B1")
    wd.update(Obs(3, 1.0, False))
    assert json.loads(json.dumps(wd.to_json()))["attempts"][0]["strategy"] == "policy"


def test_gripper_resting_shut_at_the_start_is_not_closed_on_nothing():
    """The real arm starts every PICK with the gripper closed and opens it on the way."""
    wd = PickWatchdog()
    wd.start_task("B1")
    d, _ = run(wd, reach(120, gripper=0.05) + reach(60, gripper=0.9) + carry(30))
    assert d.kind == "continue" and wd.picked
    wd.start_task("B2")
    d, step = run(wd, reach(120, gripper=0.05) + reach(40, gripper=0.9) + reach(40, gripper=0.05))
    assert d.kind == "abort" and d.reason == "jaws closed on nothing" and step == 160 + wd.cfg.closed_empty_steps - 1
