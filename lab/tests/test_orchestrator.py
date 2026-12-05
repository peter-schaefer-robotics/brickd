"""Gemma orchestrator: IDs, command-chain grammar/validation/compilation and the tool loop (scripted fake LLM)."""
import json

import numpy as np
import pytest

from src.common import PROMPT_COMBINED, PROMPT_PICK, PROMPT_PLACE
from src.orchestrator.commands import ChainError, compile_chain, parse_chain, parse_line, validate
from src.orchestrator.gemma import Orchestrator, text_tool_calls
from src.orchestrator.scene import Brick, Goal, QuadrantGrid, SceneIds, normalize_id


FINE = QuadrantGrid((0.12, 0.34), (-0.20, 0.20), cols=4, rows=3)   # small cells make the logic tests denser


def scene():
    grid = FINE   # col 1 = +y (image left), row 1 = far x (image top)
    def brick(i, x, y, color, **kw):
        return Brick(f"B{i}", f"brick_{i}", np.array([x, y, .012]), "brick_2x2", color, grid.locate((x, y)), **kw)
    bricks = [brick(1, .30, .05, "red"), brick(2, .22, .04, "blue"), brick(3, .22, -.03, "green"),
              brick(4, .16, .16, "yellow", in_goal="G1"), brick(5, .21, .045, "blue", visible=False)]
    goals = [Goal("G1", "bin_good", np.array([.16, .16, 0.]), "bowl", "gray", .06, "good", grid.locate((.16, .16))),
             Goal("G2", "bin_reject", np.array([.25, -.16, 0.]), "circle", "", .06, "reject", grid.locate((.25, -.16)))]
    return SceneIds(bricks, goals, grid.cells(), grid)


def test_quadrant_layout_matches_image_convention():
    grid = FINE
    assert grid.locate((.33, .19)) == "Q11"      # far + robot's left = image top-left
    assert grid.locate((.13, -.19)) == "Q43"     # near + robot's right = image bottom-right
    assert grid.locate((.50, 0)) is None
    ids = [q.id for q in grid.cells()]
    assert len(ids) == 12 and len(set(ids)) == 12


def test_default_grid_is_coarse_with_position_names():
    cells = {q.id: q.name for q in QuadrantGrid().cells()}
    assert cells == {"Q11": "top-left", "Q21": "top", "Q31": "top-right",
                     "Q12": "bottom-left", "Q22": "bottom", "Q32": "bottom-right"}
    assert all(q.reachable for q in QuadrantGrid().cells())


@pytest.mark.parametrize("text,op,ref,version", [
    ("Pick up quadrant x".replace("x", "Q21"), "pick_quadrant", "Q21", 1),
    ("pick up quadrant 2,1", "pick_quadrant", "Q21", 1),
    ("1. Pick up brick b2.", "pick_brick", "B2", 1),
    ("Pick up B2", "pick_brick", "B2", 1),
    ("IK investigate", "investigate", None, 1),
    (" Ik Investigate version 2", "investigate", None, 2),
    ("IK investigate v2", "investigate", None, 2),
    ("Drop off at goal object G1", "drop_goal", "G1", 1),
    ("- drop off at quadrant Q 4 3", "drop_quadrant", "Q43", 1),
    ("Place it in G2", "drop_goal", "G2", 1),
])
def test_parse_variants(text, op, ref, version):
    cmd = parse_line(text)
    assert (cmd.op, cmd.ref, cmd.version) == (op, ref, version)
    assert parse_line(cmd.text()) == cmd     # canonical text round-trips


def test_parse_rejects_free_text():
    with pytest.raises(ChainError) as exc:
        parse_chain(["Pick up brick B1", "wave at the operator"])
    assert "line 2" in exc.value.errors[0]


def test_normalize_id():
    assert normalize_id("quadrant 1 2") == "Q12" and normalize_id("goal object 3") == "G3" and normalize_id(" b10 ") == "B10"


def test_validate_state_machine():
    ids = scene()
    ok = parse_chain("Pick up brick B1\nIK investigate v2\nDrop off at goal object G2")
    assert validate(ok, ids) == []
    errs = validate(parse_chain("IK investigate\nPick up brick B1\nPick up brick B2"), ids)
    assert any("nothing is held" in e for e in errs)
    assert any("still holds B1" in e for e in errs)
    assert any("ends with B1" in e for e in errs)
    assert any("already in G1" in e for e in validate(parse_chain("Pick up brick B4\nDrop off at goal object G2"), ids))
    assert any("hidden" in e for e in validate(parse_chain("Pick up brick B5\nDrop off at goal object G2"), ids))
    assert any("not a goal" in e for e in validate(parse_chain("Pick up brick B1\nDrop off at goal object G9"), ids))
    # B1 cannot be picked twice in one chain.
    twice = parse_chain("Pick up brick B1\nDrop off at quadrant Q42\nPick up brick B1\nDrop off at goal object G1")
    assert any("already dropped off" in e for e in validate(twice, ids))


def test_pick_quadrant_needs_exactly_one_brick():
    ids = scene()
    assert ids.bricks_in("Q22") == [ids.get("B2")]      # B5 shares the quadrant but is hidden
    assert validate(parse_chain("Pick up quadrant Q22\nDrop off at goal object G1"), ids) == []
    errs = validate(parse_chain("Pick up quadrant Q13\nDrop off at goal object G1"), ids)
    assert "0 pickable bricks" in errs[0]


def test_drop_quadrant_checks_reach_and_occupancy():
    ids = scene()
    occupied = ids.get("B3").quadrant
    q = ids.get(occupied)
    ids.get("B3").xyz[:2] = q.center[:2]
    errs = validate(parse_chain(f"Pick up brick B1\nDrop off at quadrant {occupied}"), ids)
    assert "occupied by B3" in errs[0]


def test_compile_fuses_pick_and_drop_and_keeps_investigation_separate():
    ids = scene()
    tasks = compile_chain(parse_chain("Pick up brick B1\nDrop off at goal object G1\n"
                                      "Pick up quadrant Q32\nIK investigate\nDrop off at quadrant Q12"), ids)
    assert [(t.kind, t.skill, t.prompt) for t in tasks] == [
        ("vla", "pick_place", PROMPT_COMBINED), ("vla", "pick", PROMPT_PICK), ("ik", "inspect_v1", None),
        ("vla", "place", PROMPT_PLACE)]
    assert tasks[0].brick_source == "brick_1" and tasks[0].goal_source == "bin_good" and tasks[0].steps == [1, 2]
    assert tasks[1].brick == "B3" and tasks[1].params["from"] == "Q32"
    assert tasks[3].goal == "Q12" and tasks[3].goal_source is None
    assert tasks[3].goal_xyz[:2] == pytest.approx(ids.get("Q12").center[:2].tolist(), abs=1e-4)
    unfused = compile_chain(parse_chain("Pick up brick B1\nDrop off at goal object G1"), ids, fuse_pick_place=False)
    assert [t.skill for t in unfused] == ["pick", "place"]


def test_text_tool_call_recovery():
    native = 'call:choose_targets{pairs:[{pick:<|"|>B1<|"|>,drop:<|"|>G2<|"|>}],reasoning:<|"|>red one<|"|>}<tool_call|>'
    calls = text_tool_calls(native)
    assert calls[0]["function"] == {"name": "choose_targets",
                                    "arguments": {"pairs": [{"pick": "B1", "drop": "G2"}], "reasoning": "red one"}}
    fenced = 'Sure.\n```json\n{"name": "submit_command_chain", "arguments": {"commands": ["Pick up brick B1"]}}\n```'
    assert text_tool_calls(fenced)[0]["function"]["arguments"] == {"commands": ["Pick up brick B1"]}


class ScriptedChat:
    """Replays assistant messages and records what the orchestrator sent back."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, tools):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0)


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_agent_loop_fixes_errors_and_compiles():
    chat = ScriptedChat([
        call("choose_targets", pairs=[{"pick": "B4", "drop": "G2"}], reasoning="yellow"),          # B4 already in G1
        call("choose_targets", pairs=[{"pick": "B1", "drop": "G2"}], reasoning="the red brick goes to the drop circle"),
        call("submit_command_chain", commands=["Pick up brick B1", "Drop off at goal G9"]),  # bad goal
        call("submit_command_chain", commands=["Pick up brick B1", "IK investigate", "Drop off at goal object G2"],
             explanation="Inspect the red brick, then drop it on the circle."),
    ])
    plan = Orchestrator(chat).plan("check the red brick and put it on the circle", scene())
    assert plan.status == "ok"
    assert plan.commands == ["Pick up brick B1", "IK investigate", "Drop off at goal object G2"]
    assert [t["skill"] for t in plan.tasks] == ["pick", "inspect_v1", "place"]
    assert plan.selection["pairs"][0]["brick"] == "B1"
    tool_msgs = [m for m in chat.seen[1] if m["role"] == "tool"]
    assert "already in G1" in tool_msgs[-1]["content"]
    assert "not a goal" in [m for m in chat.seen[3] if m["role"] == "tool"][-1]["content"]


def test_agent_loop_ask_operator_and_plain_text_chain():
    plan = Orchestrator(ScriptedChat([call("ask_operator", question="Which blue brick, B2 or B5?")])).plan("blue", scene())
    assert plan.status == "clarify" and "B2" in plan.question
    text = {"role": "assistant", "content": "Pick up brick B3\nDrop off at quadrant Q11"}
    plan = Orchestrator(ScriptedChat([text])).plan("move green far left", scene())
    assert plan.status == "ok" and plan.commands[-1] == "Drop off at quadrant Q11"


def test_overlay_ids_on_sim_scene():
    pytest.importorskip("mujoco")
    from src.orchestrator.overlay import OverheadView
    from src.perception.detector import GTDetector
    from src.sim.env import SO101Env
    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    env.cfg["brick"]["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0}
    env.reset(seed=91005, options={"task": 2, "brick_count": 4})
    try:
        view = OverheadView()
        ids, raw, overlay = view.snapshot(env)
        assert [b.id for b in ids.bricks] == [f"B{i}" for i in range(1, len(env.rnd.bricks) + 1)]
        assert {g.source_id for g in ids.goals} == set(env.rnd.bins)
        assert overlay.shape == raw.shape and np.any(overlay != raw)
        masks = {d.source_id: d.mask for d in GTDetector(env.model).detect(view.segmentation(env))}
        for b in ids.bricks:
            if b.source_id in masks:   # projected label point lies within ~6 px of the brick's pixels
                y, x = np.nonzero(masks[b.source_id])
                assert np.hypot(*(np.array(view.project(b.xyz)) - [x.mean(), y.mean()])) < 8
    finally:
        env.close()


def test_choose_targets_flags_lookalike_bricks():
    ids = scene()
    ids.get("B5").visible = True    # now two pickable blue bricks
    from src.orchestrator.gemma import Plan
    result = Orchestrator(ScriptedChat([])).tool_choose_targets(ids, Plan("x"), [{"pick": "B2", "drop": "G2"}], "blue")
    assert result["ok"] and "B5 is also blue" in result["check"][0]


def test_choose_targets_pairs_shape_errors():
    from src.orchestrator.gemma import Plan
    orch, ids = Orchestrator(ScriptedChat([])), scene()
    assert "pairs is empty" in orch.tool_choose_targets(ids, Plan("x"), [], "")["errors"][0]
    assert "needs both" in orch.tool_choose_targets(ids, Plan("x"), [{"pick": "B1"}], "")["errors"][0]
    single = orch.tool_choose_targets(ids, Plan("x"), {"pick": "B1", "drop": "Q11"}, "")
    assert single["ok"] and single["pairs"][0]["brick"] == "B1"
    two = orch.tool_choose_targets(ids, Plan("x"), json.dumps([{"pick": "B1", "drop": "G2"}, {"pick": "B3", "drop": "Q11"}]), "")
    assert two["ok"] and [p["brick"] for p in two["pairs"]] == ["B1", "B3"]



def test_choose_targets_drop_decided_by_inspection():
    from src.orchestrator.gemma import Plan
    orch, ids = Orchestrator(ScriptedChat([])), scene()
    res = orch.tool_choose_targets(ids, Plan("x"), [{"pick": "B1", "drop": "inspect"}, {"pick": "B3", "drop": "G2"}], "sort")
    assert res["ok"] and res["pairs"][0]["drop"] == "inspect" and "decided by IK investigate" in res["pairs"][0]["drop_desc"]
    assert not orch.tool_choose_targets(ids, Plan("x"), [{"pick": "B9", "drop": "inspect"}], "")["ok"]


def test_choose_targets_no_lookalike_warning_when_all_twins_chosen():
    ids = scene()
    ids.get("B5").visible = True    # two pickable blue bricks, both chosen
    from src.orchestrator.gemma import Plan
    res = Orchestrator(ScriptedChat([])).tool_choose_targets(ids, Plan("x"), [{"pick": "B2", "drop": "G2"},
                                                                            {"pick": "B5", "drop": "G2"}], "both blue")
    assert res["ok"] and not res.get("check")

# ---- inspection reports + closed loop ----------------------------------------------------------------------------

class FixedScorer:
    name = "fixed"

    def __init__(self, scores):
        self.scores = list(scores)

    def score(self, crop):
        return self.scores.pop(0), None


def textured_crop(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(30, 255, (64, 64, 3), dtype=np.uint8)


def test_inspection_log_verdicts():
    from src.orchestrator.inspection import InspectionLog
    log = InspectionLog("B1", clean=.35, reject=.65)
    for face, score in [("side_a", .1), ("side_a", .2), ("side_a", .15)]:
        log.add(face, textured_crop(), FixedScorer([score]))
    report = log.report("inspect_v1")
    assert report["verdict"] == "uncertain" and "side_b" in report["reason"] and "version 2" in report["suggestion"]
    assert report["faces"] == {"side_a": .15}
    for score in (.4, .5, .45):
        log.add("side_b", textured_crop(), FixedScorer([score]))
    report = log.report("inspect_v2")
    assert report["verdict"] == "uncertain" and "between clean" in report["reason"]
    assert report["routines_so_far"] == ["inspect_v1", "inspect_v2"] and "more frames" in report["suggestion"]
    for score in (.9, .8, .85):
        log.add("top", textured_crop(), FixedScorer([score]))
    assert log.report("inspect_v2")["verdict"] == "defect"
    clean = InspectionLog("B2")
    for face in ("side_a", "side_b"):
        for _ in range(3):
            clean.add(face, textured_crop(), FixedScorer([.1]))
    assert clean.report("inspect_v1")["verdict"] == "clean"
    blank = InspectionLog("B3")
    assert blank.add("side_a", np.zeros((64, 64, 3), np.uint8), FixedScorer([.1])) is None
    assert blank.rejected == [("side_a", "brick too small or occluded")]


def test_closed_loop_rerun_then_drop_by_verdict():
    from src.orchestrator.executor import ScriptedExecutor
    ex = ScriptedExecutor([{"verdict": "uncertain", "score": .5, "reason": "side_b median .50"},
                           {"verdict": "defect", "score": .8, "reason": "top median .80"}])
    chat = ScriptedChat([
        call("choose_targets", pairs=[{"pick": "B1", "drop": "G2"}], reasoning="inspect, reject bin if bad"),
        call("submit_command_chain", commands=["Pick up brick B1", "IK investigate"]),
        call("rerun_inspection", version=2, reason="uncertain"),
        call("submit_command_chain", commands=["Drop off at goal object G2"], explanation="defect -> reject bin"),
    ])
    plan = Orchestrator(chat).run("check the red brick and sort it", scene(), executor=ex)
    assert plan.status == "done"
    assert ex.calls == [("pick", "B1"), ("investigate", "B1", 1, 0), ("investigate", "B1", 2, 0),
                        ("place", "B1", "G2")]
    assert [r["verdict"] for r in plan.inspections] == ["uncertain", "defect"]
    # After the inspection Gemma saw the report and the rerun tool was offered.
    pause = [m for m in chat.seen[2] if m["role"] == "user"][-1]["content"]
    assert '"inspection finished"' in pause and "uncertain" in pause
    assert plan.commands == ["Pick up brick B1", "IK investigate", "Drop off at goal object G2"]


def test_closed_loop_continue_chain_and_holding_validation():
    from src.orchestrator.executor import ScriptedExecutor
    ex = ScriptedExecutor([{"verdict": "clean", "score": .1, "reason": "ok"}])
    chat = ScriptedChat([
        call("submit_command_chain", commands=["Pick up brick B3", "IK investigate", "Drop off at quadrant Q11"]),
        call("submit_command_chain", commands=["Pick up brick B2", "Drop off at goal object G1"]),  # still holding B3
        call("continue_chain", reason="clean, as planned"),
    ])
    plan = Orchestrator(chat).run("inspect the green brick, then put it top-left", scene(), executor=ex)
    assert plan.status == "done" and ex.calls[-1] == ("place", "B3", "Q11")
    holding_error = [m for m in chat.seen[2] if m["role"] == "tool"][-1]["content"]
    assert "still holds B3" in holding_error


def test_rerun_limit_and_plan_only_open_end():
    from src.orchestrator.executor import ScriptedExecutor
    ex = ScriptedExecutor([{"verdict": "uncertain", "score": .5, "reason": "x"}] * 3)
    chat = ScriptedChat([call("submit_command_chain", commands=["Pick up brick B1", "IK investigate"]),
                         call("rerun_inspection", version=2), call("rerun_inspection", version=2),
                         call("submit_command_chain", commands=["Drop off at goal object G2"])])
    orch = Orchestrator(chat, max_reruns=1)
    plan = orch.run("sort the red brick", scene(), executor=ex)
    limit = [t for t in plan.trace if t.get("name") == "rerun_inspection"][-1]["result"]
    assert not limit["ok"] and "rerun limit" in limit["errors"][0] and plan.status == "done"
    # Without an executor, a chain that stops at the inspection is a valid plan.
    plan = Orchestrator(ScriptedChat([call("submit_command_chain", commands=["Pick up brick B1", "IK investigate v2"])])).plan("x", scene())
    assert plan.status == "ok" and plan.tasks[-1]["skill"] == "inspect_v2"


def test_sim_executor_pick_inspect_place():
    pytest.importorskip("mujoco")
    from src.orchestrator.executor import SimIKExecutor
    from src.orchestrator.overlay import OverheadView
    from src.sim.env import SO101Env

    class Stub:
        name = "stub"

        def score(self, crop):
            return 0.1, None

    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    env.cfg["brick"]["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0}
    env.reset(seed=91005, options={"task": 4, "brick_count": 4})
    try:
        ids, _, _ = OverheadView().snapshot(env)
        b = next(x for x in ids.bricks if x.pickable)
        goal = next(g for g in ids.goals if g.kind != "circle")
        ex = SimIKExecutor(env, Stub())
        task = {"brick": b.id, "brick_source": b.source_id}
        assert ex.pick(task)["ok"]
        v1 = ex.investigate(b.id, b.source_id, 1)
        assert set(v1["faces"]) == {"side_a", "side_b"} and v1["verdict"] == "clean"
        v2 = ex.investigate(b.id, b.source_id, 2)
        assert v2["frames"]["used"] > v1["frames"]["used"] and v2["routines_so_far"] == ["inspect_v1", "inspect_v2"]
        result = ex.place({**task, "goal": goal.id, "goal_source": goal.source_id, "goal_xyz": goal.xyz.tolist()})
        assert result["ok"], result
        ex.refresh(ids)
        assert ids.get(b.id).in_goal == goal.id
    finally:
        env.close()


def test_views_are_not_diluted_by_other_poses():
    from src.orchestrator.inspection import InspectionLog
    log = InspectionLog("B1", clean=.35, reject=.65)
    for _ in range(3):
        log.add("side_b", textured_crop(), FixedScorer([.9]), view="side_b@v1")     # mark visible from this pose
    for _ in range(6):
        log.add("side_b", textured_crop(), FixedScorer([.1]), view="side_b@v2")     # not from the v2 pose
    report = log.report("inspect_v2")
    assert report["verdict"] == "defect" and "side_b@v1" in report["reason"] and report["faces"]["side_b"] == .9


def test_brick_lost_during_rerun_is_reported_and_clears_holding():
    from src.orchestrator.executor import ScriptedExecutor
    ex = ScriptedExecutor([{"verdict": "uncertain", "score": .55, "reason": "x"},
                           {"verdict": "uncertain", "score": .55, "reason": "x", "lost": True, "warning": "slipped"}])
    chat = ScriptedChat([
        call("submit_command_chain", commands=["Pick up brick B1", "IK investigate"]),
        call("rerun_inspection", version=2),
        call("submit_command_chain", commands=["Drop off at goal object G2"]),     # invalid now: nothing is held
        call("ask_operator", question="B1 fell, retry?"),
    ])
    plan = Orchestrator(chat).run("sort the red brick", scene(), executor=ex)
    rerun = [t for t in plan.trace if t.get("name") == "rerun_inspection"][0]["result"]
    assert not rerun["ok"] and "slipped" in rerun["errors"][0] and rerun["holding"] is None
    submit = [t for t in plan.trace if t.get("name") == "submit_command_chain"][-1]["result"]
    assert not submit["ok"] and any("nothing is held" in e for e in submit["errors"])
    assert plan.status == "clarify" and ("place", "B1", "G2") not in ex.calls


def test_sim_truth_stub_inspection_matches_ground_truth():
    """No inspection model needed: scorer=None scores frames from segmentation (sim only)."""
    pytest.importorskip("mujoco")
    from src.orchestrator.executor import SimIKExecutor
    from src.orchestrator.scene import from_env
    from src.sim.env import SO101Env
    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    env.cfg["brick"]["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0}
    try:
        env.reset(seed=9012, options={"task": 4, "brick_count": 4})   # brick_0: side defect (black 2x2)
        b = next(x for x in from_env(env).bricks if x.source_id == "brick_0")
        ex = SimIKExecutor(env, None, clean=.35, reject=.65)
        assert ex.pick({"brick": b.id, "brick_source": b.source_id})["ok"]
        report = ex.investigate(b.id, b.source_id, 1)
        assert report["verdict"] == "defect" and report["model"].startswith("sim-truth stub")
    finally:
        env.close()
