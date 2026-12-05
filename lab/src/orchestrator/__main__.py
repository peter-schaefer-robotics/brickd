"""Plan a sim scene with Gemma: overlay IDs, natural language in, command chain + VLA tasks out.

    python -m src.orchestrator --seed 91005 --count 4 "put the green brick in the bowl"
    python -m src.orchestrator --seed 7 --interactive          # type instructions, one plan per line
    python -m src.orchestrator --seed 7 --overlay-only         # just write the labelled image + scene table
    python -m src.orchestrator --seed 7 --execute --anomaly-ir <model.xml> "inspect the blue brick and sort it"
        # closed loop in MuJoCo: IK picks/drop-offs, IK inspection (tool) -> report, Gemma reacts to it.
        # Without --anomaly-ir the inspection score is a sim-truth stub (defect mark visible or not).

Gemma endpoint: --base-url / GEMMA_BASE_URL (default http://127.0.0.1:8080/v1, llama-server --jinja).
Outputs go to --out: overlay.png (IDs), plan_<n>.png (chosen targets highlighted), plan_<n>.json, scene.json.
"""
import argparse
import json
import os
from pathlib import Path

import cv2

os.environ.setdefault("MUJOCO_GL", "egl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruction", nargs="*")
    ap.add_argument("--seed", type=int, default=91005)
    ap.add_argument("--count", type=int, default=4, help="bricks in the scene")
    ap.add_argument("--mixed", action="store_true", help="all shapes (default: 2x2/2x4 box bricks only)")
    ap.add_argument("--grid", type=int, nargs=2, default=(3, 2), metavar=("COLS", "ROWS"))
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--think", action="store_true", help="Gemma 4 thinking mode")
    ap.add_argument("--no-image", action="store_true", help="send only the scene table (text-only endpoints)")
    ap.add_argument("--no-fuse", action="store_true", help="keep pick and drop-off as separate VLA tasks")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--overlay-only", action="store_true")
    ap.add_argument("--task", type=int, default=4, help="scene task (4: 40%% of box bricks carry defect marks)")
    ap.add_argument("--layout-drop", choices=("ik", "vla"), default="ik",
                    help="layout places: 'ik' = scripted IK drop at the exact spot + rotation (default), "
                         "'vla' = the VLA picks and drops at the place, any rotation")
    ap.add_argument("--vla-checkpoint", help="VLA checkpoint for the pick/drop skills (default: IK stand-in)")
    ap.add_argument("--vla-device", default="cpu", help="torch device for the VLA (cpu, cuda, xpu)")
    ap.add_argument("--vla-ir", help="OpenVINO IR of the VLA (optional)")
    ap.add_argument("--execute", action="store_true", help="run the chain in MuJoCo (IK skills, inspection tool)")
    ap.add_argument("--anomaly-ir", type=Path, help="optional Anomalib OpenVINO model (.xml); default: sim-truth stub scorer")
    ap.add_argument("--anomaly-device", default="CPU")
    ap.add_argument("--clean", type=float, help="score at or below = clean (default: calibration.json next to the model, else 0.35)")
    ap.add_argument("--reject", type=float, help="score at or above = defect (default: calibration.json, else 0.65)")
    ap.add_argument("--out", type=Path, default=Path("runs/orchestrator"))
    args = ap.parse_args()

    from src.orchestrator.gemma import ChatClient, Orchestrator
    from src.orchestrator.overlay import OverheadView
    from src.orchestrator.scene import QuadrantGrid
    from src.sim.env import SO101Env

    env = SO101Env(dr_profile="nominal", held_out=False, wrist_color_mode="rgb")
    if not args.mixed:
        env.cfg["brick"]["kinds"] = {"brick_2x2": 1.0, "brick_2x4": 1.0}
    env.reset(seed=args.seed, options={"task": args.task, "brick_count": args.count})
    view = OverheadView()
    ids, raw, overlay = view.snapshot(env, QuadrantGrid(cols=args.grid[0], rows=args.grid[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    (args.out / "scene.json").write_text(json.dumps({"seed": args.seed, **ids.to_json()}, indent=1))
    print(ids.describe())
    print(f"\noverlay: {args.out / 'overlay.png'}")
    if args.overlay_only:
        return

    orch = Orchestrator(ChatClient(args.base_url, args.model, think=args.think), max_turns=args.max_turns,
                        fuse_pick_place=not args.no_fuse, send_image=not args.no_image,
                        preview=lambda scene: view.annotate_layout(raw, scene),   # late-bound: the current frame
                        layout_drop=args.layout_drop)
    executor = None
    if args.execute:
        from src.orchestrator.executor import SimIKExecutor
        scorer, calibration = None, {}
        if args.anomaly_ir is not None:
            from src.orchestrator.inspection import AnomalibScorer
            scorer = AnomalibScorer(args.anomaly_ir, args.anomaly_device)
            calibration = scorer.calibration
        clean = args.clean if args.clean is not None else calibration.get("clean", 0.35)
        reject = args.reject if args.reject is not None else calibration.get("reject", 0.65)
        print(f"inspection: {'Anomalib ' + str(args.anomaly_ir) if scorer else 'sim-truth stub'}; "
              f"clean <= {clean}, defect >= {reject}")
        runner = None
        if args.vla_checkpoint:
            from src.control.policy import PolicyRunner
            runner = PolicyRunner(args.vla_checkpoint, device=args.vla_device, ir=args.vla_ir)
        print(f"skills: {'VLA ' + args.vla_checkpoint if runner else 'IK stand-in for the VLA'}; "
              f"layout drops: {args.layout_drop}")
        executor = SimIKExecutor(env, scorer, clean=clean, reject=reject, runner=runner)
        truth = {b.source_id: next(x for x in env.rnd.bricks if x.name == b.source_id) for b in ids.bricks}

        def on_event(kind, task, result):
            if kind == "inspect":
                gt = truth[task["brick_source"]]
                print(f"     [sim truth] {task['brick']}: {'DEFECT (' + ('side' if gt.side else 'top') + ')' if gt.defective else 'normal'}")
            print(f"     {kind} {task['brick']}: {result.get('verdict', result.get('ok'))} - "
                  f"{result.get('detail') or result.get('reason')}")
    instructions = [" ".join(args.instruction)] if args.instruction else []
    n = 0
    while True:
        if not instructions:
            if not args.interactive:
                break
            try:
                line = input("\ninstruction> ").strip()
            except EOFError:
                break
            if not line:
                continue
            instructions.append(line)
        text = instructions.pop(0)
        n += 1
        plan = orch.run(text, ids, overlay, executor=executor, on_event=on_event if executor else None)
        (args.out / f"plan_{n}.json").write_text(json.dumps(plan.to_json(), indent=1, default=str))
        print(f"\n[{plan.status}] {text!r} ({plan.seconds} s)")
        if plan.selection:
            print("  targets:", ", ".join(f"{p['brick']} -> {p['drop']}" for p in plan.selection["pairs"]),
                  "|", plan.selection["reasoning"])
        if plan.layout:
            print("  layout:", plan.layout["params"], "|", plan.layout["reasoning"])
            for row in plan.layout["places"]:
                print(f"     {row['place']}: {row['brick']} ({row['quadrant']}, x {row['x_cm']} cm, y {row['y_cm']} cm)")
        for i, line in enumerate(plan.commands, 1):
            print(f"  {i}. {line}")
        for t in plan.tasks:
            print(f"     -> {t['kind']}:{t['skill']} {t['prompt'] or ''} brick={t['brick']} goal={t['goal']}")
        if plan.question:
            print("  question:", plan.question)
        if plan.explanation:
            print("  note:", plan.explanation)
        for r in plan.inspections:
            print(f"  inspection {r.get('brick')} {r.get('routine')}: {r.get('verdict')} score={r.get('score')} "
                  f"faces={r.get('faces')} ({r.get('reason')})")
        if executor is not None:
            from src.orchestrator.inspection import contact_sheet
            for source, log in executor.logs.items():
                sheet = contact_sheet(log)
                if sheet is not None:
                    cv2.imwrite(str(args.out / f"inspect_{n}_{log.brick}.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

        chosen = {}
        for t in plan.tasks:
            if t["brick"]:
                chosen[t["brick"]] = (60, 255, 90)
            if t["goal"]:
                chosen[t["goal"]] = (80, 140, 255)
        if orch.last_preview is not None:   # exactly what Gemma saw, before the bricks moved
            cv2.imwrite(str(args.out / f"layout_{n}.png"), cv2.cvtColor(orch.last_preview, cv2.COLOR_RGB2BGR))
        if chosen:
            img = view.annotate(raw, ids, highlight=chosen)
            cv2.imwrite(str(args.out / f"plan_{n}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if executor is not None:   # the scene changed: the next instruction sees the new state
            raw = view.render(env)
            overlay = view.annotate(raw, ids)
            cv2.imwrite(str(args.out / f"after_{n}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        print(f"  saved {args.out / f'plan_{n}.json'}")


if __name__ == "__main__":
    main()
