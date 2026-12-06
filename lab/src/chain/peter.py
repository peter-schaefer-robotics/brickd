"""Peter's sorter pipeline on a MuJoCo arm: IK -> VLA grasp -> IK carry -> VLA release.

The learned skills are the simulation-trained SmolVLA `peter_smolvla_sim_grasp_release_v4` ("s4": hand camera
only, 256x192, joints in radians, 20 actions per chunk, prompts "grasp the brick below the gripper" and "release
the brick into the box"), run through the lab's PolicyRunner as Peter's sim pipeline runs them
(origin/peter-dev so101-lab/src/sorter/pipeline.py, class Skill). Everything around the skills follows the script
that runs it on the real arm, ~/smolvla_grasp_test.py on the Intel laptop (`~/grasp -c s4 --go --sort`, 22:12):

  start   home, then the demonstrations' approach: high over the brick (clear of neighbours), down to 5.5 cm over
          its top, up to 3 cm lower where the arm cannot reach that high; jaws across the long axis, opened 0.45 rad
  grasp   chunks of 20 at 30 Hz; a gripper command under grasp_open - 0.2 rad (the script's 22 m100) counts as
          closing only with the gripper frame at most 2 cm up; then the arm holds still while the jaws shut (at most
          0.8 s, until they stop), and the gripper stays commanded shut; it runs on 2 s after the close, 10 s at most
  got it  jaws closed on something (the script's 6..25 m100 = -0.055..0.31 rad) and the gripper frame > 2.5 cm up
  carry   up to 14 cm (12, 10, 8 where the plate is too far for that), in to x 22.5 cm, over the plate's centre
  release the release skill for at most 5 s; released = jaws open past grasp_open - 0.1 rad with the gripper frame
          less than 3 cm under the carry height; drifting 7 cm off the plate, or no release in time, opens by script
          over the plate's centre (0.50 rad, the script's GRIP_OPEN 35)
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("chain.peter")

S4 = "smolvla/peter_smolvla_sim_grasp_release_v4"
GRASP_PROMPT = "grasp the brick below the gripper"
RELEASE_PROMPT = "release the brick into the box"
HOVER = 0.055                     # m between brick top and gripper frame at the start (the demonstrations')
CLOSE_Z = 0.02                    # m: a closing command counts only this low (sim grips at 0.8-1.3 cm)
SETTLE_STEPS = 24                 # 0.8 s at most holding still while the jaws shut
AFTER_CLOSE = 60                  # 2 s on after the close
MAX_GRASP = 300                   # 10 s
HOLD_RANGE = (-0.055, 0.31)       # rad: jaws stopped on a brick (script GRIP_HOLDING 6 .. GRIP_ON_BRICK 25 m100)
LIFTED_Z = 0.025                  # m: gripper frame height that counts as lifted
CARRIES = (0.14, 0.12, 0.10, 0.08)
VIA_X = 0.225                     # m: the carry goes in to this x before it goes over the plate
RELEASE_STEPS = 150               # 5 s
DRIFT = 0.07                      # m off the plate: the release skill is stopped, the script opens
SCRIPT_OPEN = 0.50                # rad (GRIP_OPEN 35 m100 on the script's linear gripper map)
# The sort demo's hardening (smolvla_grasp_test.py, origin/peter-dev 886adb6, 22:37):
RESCUE_Z, RESCUE_STEPS = 0.02, 45 # the policy holds the jaws this low 1.5 s without closing: close by script
SCRIPT_LIFT_Z = 0.06              # jaws closed on something but not lifted: lift to this by script
RELEASE_FAILS = 2                 # learned releases that fail before releasing by script from then on
RIM_INSIDE = 0.035                # a far plate takes the brick at its reachable part, this far inside the rim


class Peter:
    """The s4 skills in the IK pipeline around them. One instance per loaded checkpoint."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        from src.control.policy import PolicyRunner
        try:
            self.runner = PolicyRunner(str(checkpoint), device=device)
        except Exception as exc:                 # an XPU that is busy or absent: the 0.45 B model runs on a CPU too
            log.warning("s4 on %s failed (%s); loading on the CPU", device, exc)
            self.runner = PolicyRunner(str(checkpoint), device="cpu")
        self.horizon = int(getattr(self.runner.cfg, "n_action_steps", 20) or 20)
        self.checkpoint = str(checkpoint)
        self.name = m = "s4-low" if "s4low" in self.checkpoint else "GRAB+" if "grabplus" in self.checkpoint else "s4"
        self.label = f"Peter IK -> {m} grasp -> IK carry -> {m} release ({self.horizon}/chunk)"
        self.last_ms = 0
        self.calib = None
        self.release_mode, self.release_fails = "policy", 0        # the script's release_state                        # radians in and out: no follower calibration involved

    # ---- helpers ------------------------------------------------------------------------------------------------
    @staticmethod
    def node(env, name: str) -> dict:
        """The brick as the pipeline's scene graph gives it: centre, top, long-axis yaw."""
        b = next(x for x in env.rnd.bricks if x.name == name)
        body = env.data.body(name)
        p = body.xpos.copy()
        w, x, y, z = body.xquat
        yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        size = np.asarray(b.size, float)
        if size[1] > size[0]:                    # yaw along the long side: the jaws close across it
            yaw += np.pi / 2
        return {"pos": p, "top_z": float(p[2] + size[2] / 2), "yaw": yaw, "size": size}

    @staticmethod
    def reachable(t, xyz, yaw, vertical, tol=.010) -> bool:
        """As the script's start check (ik_start.plan_start: a start with up to 10 mm IK error is taken)."""
        q, cost = t.solve(np.asarray(xyz, float), yaw, vertical_weight=vertical)
        return cost < .03 and t.position_error(q, xyz) < tol and not t.self_collides(q)

    @staticmethod
    def move_joints(t, env, q, speed=1.5):
        from src.sim.ik_teacher import min_jerk
        for a, b in t.joint_route(t.command(), np.asarray(q, float)):
            for s in min_jerk(max(6, int(np.ceil(1.875 * np.max(abs(b - a)[:5]) / speed * env.fps)))):
                t.tick(a + s * (b - a))
        t.hold(q, 8)

    def approach(self, t, env, node, grip) -> bool:
        """pipeline.py Sorter.approach(node, .055, grasp_open, vertical=.025): the demonstrations' start."""
        p, yaw, vertical = node["pos"], node["yaw"], .025
        r = max(float(np.linalg.norm(p[:2])), 1e-6)
        goal = next((np.r_[p[:2], node["top_z"] + h] for h in (HOVER, HOVER - .01, HOVER - .02, HOVER - .03)
                     if self.reachable(t, np.r_[p[:2], node["top_z"] + h], yaw, vertical)), None)
        if goal is None:
            return False
        # As Sorter.demo_start: whether the last line settles within the teacher's tolerance is not checked, the
        # skill takes over from wherever the approach ended (the script's start is 'reached' a few mm off as well)
        self.start_height = float(goal[2] - node["top_z"])
        for clear, inward in ((.10, 0.), (.08, 0.), (.10, .06), (.08, .06), (.065, .06), (.065, .09)):
            above = np.r_[p[:2] * max(r - inward, .05) / r, node["top_z"] + clear]
            if clear > goal[2] - node["top_z"] and self.reachable(t, above, yaw, .025):
                t.move(above, yaw, grip, vertical_weight=.025)
                t.follow_line(goal, yaw, grip, vertical_weight=vertical, speed=.2)
                return True
        t.move(goal, yaw, grip, vertical_weight=vertical)
        return True

    def chunk(self, env, prompt: str) -> np.ndarray:
        obs = {"observation.state": env.q.copy(), "observation.images.wrist": env.camera("wrist", noise=False)[0]}
        t0 = time.perf_counter()
        acts = np.asarray(self.runner.chunk(obs, prompt), float)
        self.last_ms = round(1000 * (time.perf_counter() - t0))
        return acts.reshape(-1, acts.shape[-1])[:, :6]

    # ---- the pick: IK to the start, the grasp skill ---------------------------------------------------------------
    def grasp(self, env, t, name: str, held=None, z0: float | None = None, home: bool = True) -> dict:
        c = env.cfg
        grasp_open, closed = float(c["teacher"]["grasp_open"]), float(c["robot"]["closed"])
        close_below = grasp_open - 0.2
        record, t.record = t.record, False
        guard, t.watchdog = t.watchdog, None       # the real script has no workspace guard (step clamp, range, floor)
        try:
            node = self.node(env, name)
            z0 = float(node["pos"][2]) if z0 is None else z0
            if home:
                self.move_joints(t, env, c["robot"]["home"])
            if not self.approach(t, env, node, grasp_open):
                return {"ok": False, "detail": "IK: the start 2.5-5.5 cm over the brick is out of reach", "steps": 0}
            start_z = float(env.xyz[2])
            self.close_err = None
            self.runner.reset()
            steps, chunks, closed_at, settled, z_close = 0, 0, None, False, None
            low_since, rescued = None, False
            while steps < MAX_GRASP and not (closed_at is not None and steps - closed_at > AFTER_CLOSE):
                acts = self.chunk(env, GRASP_PROMPT)
                chunks += 1
                for x in acts[:self.horizon]:
                    x = x.copy()
                    if closed_at is not None:    # closed stays closed (the simulation's pipeline)
                        x[5] = closed
                    t.tick(x, True)
                    steps += 1
                    z = float(env.xyz[2])
                    if closed_at is None and not settled:      # rescue: low and not closing
                        low_since = (low_since if low_since is not None else steps) if z <= RESCUE_Z else None
                        if low_since is not None and steps - low_since >= RESCUE_STEPS:
                            x = x.copy()
                            x[5] = closed - 1.0                 # forces the settle below
                            rescued = True
                    if x[5] < close_below and z <= CLOSE_Z and not settled:
                        q = t.command()           # hold still and shut the jaws before it lifts
                        q[5] = closed
                        prev, still = None, 0
                        for k in range(SETTLE_STEPS):
                            t.tick(q, True)
                            steps += 1
                            g = float(env.q[5])
                            still = still + 1 if prev is not None and abs(g - prev) < .0096 else 0
                            prev = g
                            if still >= 3 and k >= 7:
                                break
                        settled, closed_at, z_close = True, steps, z
                        bp = env.brick_position(name)
                        self.close_err = (float(env.xyz[0] - bp[0]), float(env.xyz[1] - bp[1]))   # gripper - brick at the close
                    if closed_at is not None and steps - closed_at > AFTER_CLOSE:
                        break
            g, z = float(env.q[5]), float(env.xyz[2])
            lifted_by_script = False
            if closed_at is not None and HOLD_RANGE[0] <= g <= HOLD_RANGE[1] and z <= LIFTED_Z:
                t.follow_line(np.r_[env.xyz[:2], SCRIPT_LIFT_Z], None, closed, vertical_weight=.02)   # lift by script
                g, z, lifted_by_script = float(env.q[5]), float(env.xyz[2]), True
            got = closed_at is not None and HOLD_RANGE[0] <= g <= HOLD_RANGE[1] and z > LIFTED_Z
            lift = 1000 * (float(env.brick_position(name)[2]) - z0)
            truth = held(name) if held else None
            detail = (f"IK start {100 * self.start_height:.1f} cm over the top ({100 * start_z:.1f} cm up), {self.name} grasp: {'closed at %.1f cm' % (100 * z_close) if z_close is not None else 'never closed low enough'}"
                      f", jaws {g:+.2f} rad, gripper {100 * z:.1f} cm up, brick lifted {lift:.0f} mm"
                      f" ({chunks} chunks, {self.last_ms} ms each)"
                      + ("; rescue close by script" if rescued else "") + ("; lifted by script" if lifted_by_script else ""))
            ok = got and (truth is None or truth) and lift > 15
            return {"ok": bool(ok), "detail": (f"{self.name} got it: " if ok else f"{self.name} missed: ") + detail, "steps": steps,
                    "lift_mm": round(lift, 1), "close_err_m": getattr(self, "close_err", None) if closed_at else None,
                    "yaw": float(node["yaw"])}
        finally:
            t.record, t.watchdog = record, guard

    # ---- the place: IK carry, the release skill -----------------------------------------------------------------
    def carry_release(self, env, t, name: str, plate_xy, plate_name: str | None = None) -> dict:
        c = env.cfg
        grasp_open, closed = float(c["teacher"]["grasp_open"]), float(c["robot"]["closed"])
        plate_xy = np.asarray(plate_xy, float)[:2]
        record, t.record = t.record, False
        guard, t.watchdog = t.watchdog, None       # the real script has no workspace guard (step clamp, range, floor)
        try:
            centre = plate_xy.copy()
            radius = None
            if plate_name and plate_name in env.rnd.bin_specs:
                radius = float(env.rnd.bin_specs[plate_name].get("radius", 0.06)) + .004
            spots = [centre]                       # the centre, else its reachable part 3.5 cm inside the rim
            if radius and radius > RIM_INSIDE:
                toward = -centre / max(np.linalg.norm(centre), 1e-6)
                spots += [centre + toward * d for d in np.arange(.01, radius - RIM_INSIDE + 1e-6, .01)]
            found = next(((sp, h) for sp in spots for h in CARRIES
                          if self.reachable(t, np.r_[sp, h], None, .008, tol=.012)), None)
            if found is None:
                return {"ok": False, "detail": f"the plate at {np.round(100 * plate_xy, 1)} cm is out of reach"}
            plate_xy, carry = found
            here = env.xyz.copy()
            # as carry_and_release: three waypoints, each an IK solve and a joint move (arm.move(nq, 1.2)), jaws shut;
            # a waypoint is refused only if its IK misses by more than 12 mm
            for pnt in ([here[0], here[1], carry], [VIA_X, here[1], carry], [plate_xy[0], plate_xy[1], carry]):
                q, _ = t.solve(np.asarray(pnt, float), None, vertical_weight=.008, seed=t.command())
                if t.position_error(q, pnt) > .012:
                    return {"ok": False, "detail": f"IK carry: waypoint {np.round(100 * np.asarray(pnt), 1)} cm out of reach"}
                q[5] = closed
                self.move_joints(t, env, q)
            self.runner.reset()
            how, steps = "script", 0
            while steps < RELEASE_STEPS and how == "script" and self.release_mode == "policy":
                acts = self.chunk(env, RELEASE_PROMPT)
                drift = False
                for x in acts[:self.horizon]:
                    t.tick(np.asarray(x, float), True)
                    steps += 1
                    if np.linalg.norm(env.xyz[:2] - plate_xy) > DRIFT:
                        drift = True
                        break
                    if env.q[5] > grasp_open - .1 and env.xyz[2] > carry - .03:
                        how = "policy"
                        break
                if drift:
                    break
            if how == "script" and self.release_mode == "policy":
                self.release_fails += 1
                if self.release_fails >= RELEASE_FAILS:
                    self.release_mode = "script"     # the learned release failed twice: script from now on
            if how == "script":                  # open over the plate's centre
                t.follow_line([plate_xy[0], plate_xy[1], carry], None, float(t.command()[5]), vertical_weight=.008)
                q = t.command()
                q[5] = SCRIPT_OPEN
                t.hold(q, 15)
            t.hold(t.command(), 30)              # let the brick come to rest
            if plate_name:
                ok = bool(env.settled_in_bin(name, plate_name))
                where = f"{'resting in' if ok else 'missed'} the plate"
            else:
                off = float(np.linalg.norm(env.brick_position(name)[:2] - plate_xy))
                ok = off < .06
                where = f"{1000 * off:.0f} mm from the plate centre"
            return {"ok": ok, "detail": f"IK carry at {100 * carry:.0f} cm, released by {self.name if how == 'policy' else 'script'}"
                                        f" after {steps} steps: {where}", "steps": steps}
        finally:
            t.record, t.watchdog = record, guard
