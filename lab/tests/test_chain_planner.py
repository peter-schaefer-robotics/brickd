import pytest

from src.chain.planner import is_stop, job_commands, plan_rules, verdict_drop
from src.orchestrator.scene import from_graph


@pytest.fixture
def ids():
    graph = {"bins": {"bin_good": {"pos_3d": [0.16, -0.15, 0.0], "kind": "plate", "radius": 0.06},
                      "bin_reject": {"pos_3d": [0.30, 0.15, 0.0], "kind": "bowl", "radius": 0.06}},
             "nodes": {"a": {"pos_3d": [0.30, 0.00, 0.01], "label": "brick_2x4", "color": "red"},
                       "b": {"pos_3d": [0.30, -0.02, 0.01], "label": "brick_2x2", "color": "red"},
                       "c": {"pos_3d": [0.17, 0.02, 0.01], "label": "brick_2x2", "color": "green"}}}
    return from_graph(graph)


def by(ids, color, kind):
    return next(b.id for b in ids.bricks if b.color == color and b.kind == kind)


def test_stop_words_bypass_the_planner():
    assert is_stop("stop") and is_stop("  STOP now!") and is_stop("halt")
    assert not is_stop("put the brick at the stop sign") and not is_stop("")


def test_unique_brick_and_goal_by_role(ids):
    plan = plan_rules("put the green brick into the reject bowl", ids)
    reject = next(g.id for g in ids.goals if g.role == "reject")
    assert plan["status"] == "ok"
    assert plan["jobs"] == [{"brick": by(ids, "green", "brick_2x2"), "inspect": False, "drop": {"type": "goal", "id": reject}}]
    assert plan["commands"] == [f"Pick up brick {by(ids, 'green', 'brick_2x2')}", f"Drop off at goal object {reject}"]


def test_ambiguous_brick_becomes_a_question_not_a_guess(ids):
    plan = plan_rules("put the red brick into G1", ids)
    assert plan["status"] == "clarify" and "Which brick" in plan["question"] and not plan["jobs"]


def test_size_singles_out_the_brick(ids):
    plan = plan_rules("put the red 2x4 brick into G1", ids)
    assert plan["status"] == "ok" and plan["jobs"][0]["brick"] == by(ids, "red", "brick_2x4")


def test_explicit_ids_win_and_all_takes_every_match(ids):
    one = plan_rules("the red one, I mean B1, to G2", ids)
    assert one["status"] == "ok" and one["jobs"][0]["brick"] == "B1" and one["jobs"][0]["drop"]["id"] == "G2"
    both = plan_rules("put all red bricks into G1", ids)
    assert both["status"] == "ok" and len(both["jobs"]) == 2 and len(both["commands"]) == 4


def test_missing_destination_is_asked(ids):
    plan = plan_rules("pick up the green brick", ids)
    assert plan["status"] == "clarify" and "Where should it go" in plan["question"]


def test_inspection_without_destination_is_sorted_by_verdict(ids):
    plan = plan_rules("inspect the green brick and sort it", ids)
    job = plan["jobs"][0]
    assert plan["status"] == "ok" and job["inspect"] and job["drop"] is None
    assert plan["commands"][-1] == "Drop off by the inspection verdict"
    good = next(g.id for g in ids.goals if g.role == "good")
    reject = next(g.id for g in ids.goals if g.role == "reject")
    assert verdict_drop({"verdict": "clean"}, ids) == good
    assert verdict_drop({"verdict": "defect"}, ids) == verdict_drop({"verdict": "uncertain"}, ids) == reject
    assert job_commands(job, good)[-1] == f"Drop off at goal object {good}"


def test_two_clauses_and_quadrant_destination(ids):
    q = ids.quadrants[0]
    plan = plan_rules(f"put the green brick into G1 then the red 2x4 to quadrant {q.id}", ids)
    assert plan["status"] == "ok" and [j["drop"]["type"] for j in plan["jobs"]] == ["goal", "quadrant"]


def test_no_match_lists_what_is_pickable(ids):
    plan = plan_rules("put the purple brick into G1", ids)
    assert plan["status"] == "clarify" and "no pickable brick" in plan["question"]


def test_bricks_in_a_goal_are_picked_only_when_asked():
    from src.orchestrator.scene import from_graph
    graph = {"bins": {"bin_good": {"pos_3d": [0.16, -0.15, 0.0], "kind": "bowl", "radius": 0.06},
                      "bin_reject": {"pos_3d": [0.30, 0.15, 0.0], "kind": "plate", "radius": 0.06}},
             "nodes": {"a": {"pos_3d": [0.16, -0.15, 0.01], "label": "brick_2x2", "color": "red", "in_bin": True},
                       "b": {"pos_3d": [0.25, 0.0, 0.01], "label": "brick_2x2", "color": "red"}}}
    ids = from_graph(graph)
    in_bowl = next(b for b in ids.bricks if b.in_goal)
    free = next(b for b in ids.bricks if not b.in_goal)
    plate = next(g.id for g in ids.goals if g.kind == "plate")
    assert plate_choice(plan_rules(f"put the red brick into {plate}", ids)) == free.id
    assert plate_choice(plan_rules(f"take the red brick out of the bowl and put it on {plate}", ids)) == in_bowl.id
    assert plate_choice(plan_rules(f"put {in_bowl.id} into {plate}", ids)) == in_bowl.id
    assert "lies in" in ids.describe()


def plate_choice(plan):
    assert plan["status"] == "ok", plan
    return plan["jobs"][0]["brick"]
