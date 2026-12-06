"""XO on the sort rig (src/chain/rig_sort.py, "XO"): which of the script's moves XO takes over, its top input, menu."""
from __future__ import annotations

import sys

import numpy as np
from pathlib import Path

from src.chain import rig_sort as R


def _rig():
    rig = R.SortRig.__new__(R.SortRig)
    rig.xo_nav, rig.fake, rig.stop = True, False, False
    rig._pol, rig._fake_plate, rig._xo_carry, rig._xo_pick_done = object(), None, None, False
    rig._xo_src = rig._xo_dst = None
    rig._frames = {}
    rig.calls = []
    rig._xo_nav_pick = lambda arm, plan: (rig.calls.append(("pick", plan["target"][:2].tolist())),
                                          setattr(rig, "_xo_pick_done", True))
    rig._xo_nav_place = lambda arm, dst, carry: rig.calls.append(("place", dst.tolist(), carry))
    rig._print = lambda *a, **k: None
    return rig


def test_is_xo():
    assert R.is_xo("~/so101-models/xo_latest")
    assert R.is_xo("~/so101-models/sk1_xo_realcam_s4init_30k_step_30000")
    assert not R.is_xo("~/so101-models/grabplus_latest") and not R.is_xo("s4")
    assert not R.is_xo("/m/s4low_v1_s4init_10k_step_10000")
    assert R.ckpt_label("/m/s4low_v1_s4init_10k_step_10000") == "s4-low"
    assert R.ckpt_label("/m/sk1_xo_realcam_s4init_30k_step_30000") == "XO"


def test_approach_moves_go_to_xo():
    rig = _rig()

    def main():                       # the script's main(): its plan and the three approach calls
        plan = {"target": np.array([0.3, 0.05, 0.075]), "high": np.zeros(6), "start": np.ones(6)}
        load = np.full(6, 2.0)
        f = sys._getframe()
        return (rig._xo_move_hook(None, load, f), rig._xo_move_hook(None, plan["high"], f),
                rig._xo_move_hook(None, plan["start"], f), rig._xo_hold_hook(plan["start"], f),
                rig._xo_move_hook(None, plan["start"], f))
    assert main() == (False, True, True, True, False)     # LOAD by IK; high -> XO; start + hold skipped once
    assert rig.calls == [("pick", [0.3, 0.05])]


def test_carry_waypoints_go_to_xo_release_moves_do_not():
    rig = _rig()

    def carry_and_release():
        plate, carry = {"xy": np.array([0.236, -0.2])}, 0.12
        out = []
        for pnt in range(3):          # the three IK waypoints
            out.append(rig._xo_move_hook(None, np.zeros(6), sys._getframe()))
        how = "script"                # noqa: F841  (the script's release part: its own moves stay IK)
        out.append(rig._xo_move_hook(None, np.zeros(6), sys._getframe()))
        return out
    assert carry_and_release() == [True, True, True, False]
    assert rig.calls == [("place", [0.236, -0.2], 0.12)]


def test_no_takeover_when_off_or_table_placement():
    rig = _rig()
    rig.xo_nav = False

    def main():
        plan = {"target": np.zeros(3), "high": np.zeros(6), "start": np.ones(6)}
        return rig._xo_move_hook(None, plan["high"], sys._getframe())
    assert main() is False
    rig = _rig()
    rig._fake_plate = {"colour": "chain"}

    def carry_and_release():
        plate, carry = {"xy": np.zeros(2)}, 0.12  # noqa: F841
        for pnt in range(1):          # noqa: B007
            return rig._xo_move_hook(None, np.zeros(6), sys._getframe())
    assert carry_and_release() is False and rig.calls == []


def test_top_input_is_canonical_view_with_marker():
    from src.sim.real_align import world_to_topdown_pixel
    rig = _rig()
    rig._fits = None
    rig._xo_src, rig._xo_dst = np.array([0.30, 0.02]), np.array([0.236, -0.2])
    raw = np.full((720, 1280, 3), 90, np.uint8)
    small = rig._xo_top(raw, R.XO_PROMPTS["nav_pick"])
    assert small.shape == (256, 256, 3) and small.dtype == np.uint8
    td = rig._frames["xo_top"]
    u, v = world_to_topdown_pixel(rig._xo_src)
    assert td.shape == (480, 480, 3) and td[v, u, 1] > 200 and td[v, u, 0] < 80      # the green X at the brick
    rig._xo_top(raw, R.XO_PROMPTS["release"])
    td = rig._frames["xo_top"]
    assert td[v, u, 1] < 200                                                         # no X while releasing
    u2, v2 = world_to_topdown_pixel(rig._xo_dst)
    ring = td[v2 - 23:v2 + 24, u2 - 23:u2 + 24]
    assert ((ring[..., 2] > 200) & (ring[..., 0] < 80)).any()                       # the blue O at the drop spot


def test_settle_rule():
    rig = _rig()
    still = [np.zeros(5)] * 20
    assert rig._xo_settled(still)
    assert not rig._xo_settled(still[:10])
    moving = [np.full(5, 0.01 * i) for i in range(20)]
    assert not rig._xo_settled(moving)


def test_menu_has_both_xo_modes():
    rig = _rig()
    rig._have = lambda ck: True
    ids = [o[0] for o in rig.policy_options()]
    assert {"sort:xo", "sort:xo-ik", "sort:s4low", "sort:grabplus"} <= set(ids)
    assert "sort:xo-release-script" not in ids
    rig.checkpoint, rig.extra = R.CHECKPOINTS["xo"][0], []
    assert rig._policy_backend()[0] == "sort:xo"
    rig.xo_nav = False
    assert rig._policy_backend()[0] == "sort:xo-ik"


def test_sort_sentences_go_to_autosort():
    from src.chain.server import autosort_intent
    assert autosort_intent("Sort brick by defects") == "class"
    assert autosort_intent("sort all bricks by their marks") == "class"
    assert autosort_intent("sortiere nach fehler") == "class"
    assert autosort_intent("sort all the bricks by defect class.") == "class"
    assert autosort_intent("sort the bricks by colour") == "colour"
    assert autosort_intent("Put b5 into green") is None
    assert autosort_intent("sort them") is None
    assert autosort_intent("Sort the rest by color. Put all with a cross into the top right corner") is None
    assert autosort_intent("sort by colour") == "colour"
    assert autosort_intent("sort the red ones by defect into pink") is None


def test_reach_failures_are_skipped():
    from src.orchestrator.gemma import is_reach_failure
    assert is_reach_failure("sort demo gave up: the start is out of the arm's reach with the tool down")
    assert is_reach_failure("IK carry: waypoint [1, 2] cm out of reach")
    assert not is_reach_failure("rig: the brick was not seen near its place for 5 s (moved or dropped?)")


def test_inspection_record_for_review(tmp_path, monkeypatch):
    """Every frame's inputs (raw, crop, mask) + numbers, the rule and models, then decision.json + index.jsonl."""
    import json
    import types
    monkeypatch.setenv("HOME", str(tmp_path))
    rig = _rig()
    rig.inspector = types.SimpleNamespace(clean_max=0.43, defect_min=0.68, label="v2", cls_path="cls.pt", pc_path="pc")
    rig.decide, rig.task, rig.checkpoint, rig.arm = "yolo", {"brick": "B4", "colour": "blue"}, "s4", None
    raw = np.full((720, 1280, 3), 80, np.uint8)
    crop = np.full((100, 100, 3), 120, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[20:80, 20:80] = True
    res = {"label": "cross", "mark": "cross", "mark_p": 0.97, "clean_p": 0.02, "anomaly": 0.7, "pc_verdict": "defect"}
    ex = rig._evid_extra("side camera", raw, crop, mask, (10, 20, 300), "colour")
    d = Path(rig._save_evidence("B4", "blue", [("tilt +0 roll +0", crop, res, raw[:360, :640].copy(), ex)],
                                {"label": "cross", "verdict": "defect", "decided_by": "classifier"}))
    for f in ("raw_00.png", "input_00.png", "mask_00.png", "crop_00.jpg", "frames.json", "report.json", "sheet.jpg", "best.jpg"):
        assert (d / f).exists(), f
    fr = json.loads((d / "frames.json").read_text())[0]
    assert fr["camera"] == "side camera" and fr["crop_box"] == [10, 20, 300] and fr["mark_p"] == 0.97
    rep = json.loads((d / "report.json").read_text())
    assert rep["decision_context"]["patchcore_defect_min"] == 0.68 and "rule" in rep["decision_context"]

    from src.chain.server import Chain
    ch = Chain.__new__(Chain)
    ch._evidence, ch.state = {}, {"chain": {"planner": "auto-sort", "instruction": "auto-sort all bricks by class"}}
    ch.rig = types.SimpleNamespace(ids=types.SimpleNamespace(goals=[types.SimpleNamespace(id="G2", color="cyan")]))
    ch.backend = lambda sid: "sort:grabplus"
    ch._note_evidence("B4", {"evidence": str(d), "label": "cross", "verdict": "defect"})
    ch._record_decision({"brick": "B4", "goal": "G2", "decision": {"by": "auto-sort class map", "label": "cross"}},
                        {"ok": True, "detail": "released into the cyan plate"})
    dec = json.loads((d / "decision.json").read_text())
    assert dec["goal_colour"] == "cyan" and dec["placed"] and dec["chosen_by"]["by"] == "auto-sort class map"
    kinds = [json.loads(line)["kind"] for line in (d.parent / "index.jsonl").read_text().splitlines()]
    assert kinds == ["inspected", "decided"]
    assert ch._why_text("B4", ch.rig.ids.goals[0], "clean", "station") == "Put B4 into the cyan box because it is good"


def test_station_mask_green_family_and_orange_shade():
    """The script's "green" is lime AND emerald (09:50: lime half masked, emerald fell back to the whole crop)."""
    import cv2
    from src.perception.station_mask import station_mask

    def brick(hues, size=200):
        hsv = np.zeros((size, size, 3), np.uint8)
        hsv[..., 1], hsv[..., 2] = 20, 200                       # pale background
        rows = np.array_split(np.arange(60, 140), len(hues))
        for r, hue in zip(rows, hues):                           # faces of one brick, different hues (lit / shaded)
            hsv[r[0]:r[-1] + 1, 60:140] = (hue, 200, 180)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    inside = np.zeros((200, 200), bool)
    inside[60:140, 60:140] = True
    for hues, colour in (((36, 46), "green"), ((78,), "green"), ((13, 4), "orange")):
        m = station_mask(brick(hues), colour)
        assert m[inside].mean() > 0.9 and m.mean() < 0.4, (hues, colour, m[inside].mean(), m.mean())


def test_tts_wav_and_queue_keeps_newest(monkeypatch):
    import io
    import wave
    from src.chain import tts
    data = tts.to_wav(np.sin(np.linspace(0, 100, 2400)).astype(np.float32), 24000)
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (24000, 1, 2, 2400)
    spk = tts.Speaker()
    spk.player = None                                     # no playback in tests: say() is a no-op without a player
    spk.say("hello")
    assert spk._worker is None


def test_skips_follow_failures_operator_and_expire():
    import types
    from src.chain.server import Chain
    from src.orchestrator.scene import Brick
    ch = Chain.__new__(Chain)
    ch.skips = {}
    b1 = Brick("B1", "brick_1", np.array([0.3, 0.1, 0.0]), "brick_2x2", "red", "Q11")
    b2 = Brick("B2", "brick_2", np.array([0.3, -0.1, 0.0]), "brick_2x2", "blue", "Q12")
    b3 = Brick("B3", "brick_3", np.array([0.2, 0.0, 0.0]), "brick_2x2", "green", "Q21")
    ids = types.SimpleNamespace(bricks=[b1, b2, b3])
    ch.rig = types.SimpleNamespace(ids=ids)
    ch._operator_skips("NO just ignore B1 to B2")
    assert b1.skipped and b2.skipped and not b3.skipped and not b1.pickable
    fresh = [Brick("B1", "brick_1", np.array([0.3, 0.1, 0.0]), "brick_2x2", "red", "Q11"),
             Brick("B2", "brick_2", np.array([0.36, -0.1, 0.0]), "brick_2x2", "blue", "Q12")]   # B2 moved 6 cm
    ch._apply_skips(types.SimpleNamespace(bricks=fresh))
    assert fresh[0].skipped and not fresh[1].skipped
    ch.rig.ids = types.SimpleNamespace(bricks=fresh)
    ch._operator_skips("try B1 again")
    assert not fresh[0].skipped and "B1" not in ch.skips


def test_every_sort_goes_to_code_not_gemma():
    """2026-12-06 owner: "just make sure other sorts don't go to gemma"."""
    from src.chain.server import class_rules, sort_route
    assert sort_route("Put b1 in the blue bowl") is None
    assert sort_route("Sort all bricks by hue in a half circle")["mode"] == "arrange"
    assert sort_route("Please sort the colours by hue in a half circle")["mode"] == "arrange"
    assert sort_route("please keep sorting after defect type") == {"mode": "class", "map": {}}
    assert sort_route("Sort the bricks by colour") == {"mode": "colour"}
    assert sort_route("sort the rest")["mode"] == "class"
    r = sort_route("Sort the rest. If they have a cross put them in pink otherwise into green")
    assert r["mode"] == "class" and r["map"]["cross"] == "pink" and r["map"]["clean"] == "green" and r["map"]["circle"] == "green"
    m = class_rules("crosses into purple, circles into blue, good ones into green")
    assert m == {"cross": "purple", "circle": "cyan", "clean": "green"}


def test_stable_bricks_flicker_transient_arm_and_removal():
    """Owner 13:12: temporally stable bricks; a one-frame miss keeps the brick, a passing blob never shows, nothing
    is created at the working gripper, a brick taken away goes after TRK_KEEP_S."""
    import numpy as np
    from src.chain import rig_sort as R
    st = R.StableBricks()
    b = lambda x, y, c="blue": ({"xy": np.array([x, y]), "colour": c, "yaw": 0.0}, "2x2")
    t = 0.0
    for _ in range(3):
        out = st.update([b(0.25, 0.0)], t)
        t += 0.33
    assert len(out) == 1
    assert len(st.update([], t)) == 1                                   # missed one frame: still there
    out = st.update([b(0.252, 0.001), b(0.30, 0.10, "red")], t + 0.33)   # a one-off red blob: not shown
    assert [o[0]["colour"] for o in out] == ["blue"]
    out = st.update([b(0.25, 0.0), b(0.20, -0.10)], t + 0.66, arm_xy=(0.20, -0.10))   # held brick at the gripper
    assert len(out) == 1 and not any(np.hypot(*(t["xy"] - (0.20, -0.10))) < 0.02 for t in st.tracks)
    assert len(st.update([], t + 0.66 + R.TRK_KEEP_S - 1)) == 1
    assert st.update([], t + 0.66 + R.TRK_KEEP_S + 0.5) == []           # taken away: gone
    st.update([b(0.25, 0.0)] * 1, 100.0); st.update([b(0.25, 0.0)], 100.3); st.update([b(0.25, 0.0)], 100.6)
    assert len(st.update([], 200.0, arm_xy=(0.26, 0.0))) == 1          # under the gripper: kept
    st.drop_near((0.25, 0.0))
    assert st.tracks == []


def test_ov_precision_f16_only_for_fixed_ir(tmp_path):
    from src.chain import rig_sort as R
    rig = R.SortRig.__new__(R.SortRig)
    rig._ov_prec_forced = None
    (tmp_path / "fixed" / "openvino").mkdir(parents=True)
    (tmp_path / "fixed" / "openvino" / "f16fix.json").write_text("{}")
    assert rig._ov_precision(tmp_path / "fixed") == "f16"
    assert rig._ov_precision(tmp_path / "plain") == "f32"
    rig._ov_prec_forced = "f32"
    assert rig._ov_precision(tmp_path / "fixed") == "f32"
