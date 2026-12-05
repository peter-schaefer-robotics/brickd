"""Pickup watchdog: notices that nothing was picked up and says what to try next.

It never moves the arm. The executor feeds it one ``Obs`` per control step (or per chunk) and acts on the
``Decision`` it gets back:

    wd = PickWatchdog()
    strategy = wd.start_task("B2 -> G1")           # first rung of the ladder, e.g. "policy"
    while True:
        decision = wd.update(obs)                   # every step of the running attempt
        if decision.kind == "abort":                # stop the attempt, open, go home, then:
            decision = wd.attempt_done(False, decision.reason)
        ...                                         # the attempt ended by itself: wd.attempt_done(ok, reason)
        if decision.kind == "next":                 # run the attempt again with decision.strategy
        if decision.kind in ("done", "ask_operator"): break

Rules (defaults in ``WatchdogConfig``, all in control steps at 30 Hz):
  * jaws closed on nothing for ``closed_empty_steps``         -> abort at once (do not wait for the budget);
    only after the jaws were open in this attempt (the real arm rests with the gripper shut)
  * no pickup after ``pick_budget_steps``                     -> abort
  * brick held, then not held for ``carry_loss_steps`` away from the goal -> abort ("lost during the carry")
  * ``attempt_limit_steps`` reached                           -> abort
  * unknown object in the workspace                           -> pause (the executor holds still)
  * brick outside the pick envelope                           -> ask the operator, no further attempts
A failed attempt moves one rung down the ladder (default: policy, policy again, pick-only policy, scripted IK);
past the last rung the operator is asked. A release inside the goal radius is a placement, not a loss.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class WatchdogConfig:
    pick_budget_steps: int = 250        # ~8 s at 30 Hz without a pickup
    attempt_limit_steps: int = 650      # training MAX_FRAMES
    closed_empty_steps: int = 12        # jaws at the closed stop with nothing between them
    closed_below: float = 0.08          # gripper opening (0 closed .. 1 open) counted as "closed on nothing"
    open_above: float = 0.3             # the rule above only counts once the jaws were this open in the attempt
    min_steps_before_closed_check: int = 20
    lift_mm: float = 25.0               # held and this high above the start = picked up
    carry_loss_steps: int = 6
    ladder: tuple = ("policy", "policy", "pick_only", "scripted_ik")


@dataclass
class Obs:
    step: int                           # control steps since this attempt started
    gripper: float                      # 0 = closed stop, 1 = fully open
    held: bool                          # tracker / contact check says the brick is between the jaws
    lift_mm: float = 0.0                # brick height above where it lay at the start of the task
    goal_dist_mm: float | None = None   # brick centre to goal centre (None: no goal in this task)
    goal_radius_mm: float = 60.0
    in_envelope: bool = True            # brick lies where the policy can pick it
    unknown_in_workspace: bool = False


@dataclass
class Decision:
    kind: str                           # continue | abort | pause | next | done | ask_operator
    reason: str = ""
    strategy: str | None = None         # for kind == "next": the rung to run now

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Attempt:
    n: int
    strategy: str
    outcome: str = "running"            # running | ok | failed
    reason: str = ""
    steps: int = 0
    picked_at: int | None = None


@dataclass
class PickWatchdog:
    cfg: WatchdogConfig = field(default_factory=WatchdogConfig)

    def __post_init__(self):
        self.task = None
        self.attempts: list[Attempt] = []
        self.picked = False
        self.released_at_goal = False
        self._closed_empty = 0
        self._lost = 0
        self._paused = False
        self._opened = False
        self.last: Decision = Decision("continue")

    # ---- task and attempts ------------------------------------------------------------------------------
    def start_task(self, task: str) -> str:
        self.task = task
        self.attempts = []
        return self._begin(0)

    def _begin(self, rung: int) -> str:
        strategy = self.cfg.ladder[rung]
        self.attempts.append(Attempt(len(self.attempts) + 1, strategy))
        self.picked = self.released_at_goal = self._paused = self._opened = False
        self._closed_empty = self._lost = 0
        return strategy

    @property
    def attempt(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    # ---- one control step -------------------------------------------------------------------------------
    def update(self, obs: Obs) -> Decision:
        self.last = self._update(obs)
        return self.last

    def _update(self, obs: Obs) -> Decision:
        a, c = self.attempt, self.cfg
        if a is None or a.outcome != "running":
            return Decision("continue")
        a.steps = obs.step
        if obs.unknown_in_workspace:
            self._paused = True
            return Decision("pause", "unknown object in the workspace")
        self._paused = False
        if not self.picked and not obs.in_envelope:
            return Decision("abort", "brick is outside the pick envelope")
        if obs.step >= c.attempt_limit_steps:
            return Decision("abort", f"attempt limit of {c.attempt_limit_steps} steps reached")
        if not self.picked:
            if obs.held and obs.lift_mm >= c.lift_mm:
                self.picked, a.picked_at = True, obs.step
                return Decision("continue", f"picked up at step {obs.step}")
            self._opened = self._opened or obs.gripper >= c.open_above
            if (self._opened and not obs.held and obs.gripper <= c.closed_below
                    and obs.step >= c.min_steps_before_closed_check):
                self._closed_empty += 1
                if self._closed_empty >= c.closed_empty_steps:
                    return Decision("abort", "jaws closed on nothing")
            else:
                self._closed_empty = 0
            if obs.step >= c.pick_budget_steps:
                return Decision("abort", f"no pickup within {c.pick_budget_steps} steps")
            return Decision("continue")
        if obs.held:
            self._lost = 0
            return Decision("continue")
        at_goal = obs.goal_dist_mm is not None and obs.goal_dist_mm <= obs.goal_radius_mm
        if at_goal:
            self.released_at_goal = True
            return Decision("continue", "released at the goal")
        self._lost += 1
        if self._lost >= c.carry_loss_steps and not self.released_at_goal:
            return Decision("abort", "brick lost during the carry")
        return Decision("continue")

    # ---- an attempt ended (by itself or after an abort) ---------------------------------------------------
    def attempt_done(self, ok: bool, reason: str = "") -> Decision:
        a = self.attempt
        a.outcome, a.reason = ("ok" if ok else "failed"), reason
        if ok:
            self.last = Decision("done", reason)
        elif "outside the pick envelope" in reason:
            self.last = Decision("ask_operator", reason)
        elif len(self.attempts) >= len(self.cfg.ladder):
            self.last = Decision("ask_operator", f"all {len(self.cfg.ladder)} attempts failed; last: {reason}")
        else:
            strategy = self._begin(len(self.attempts))
            self.last = Decision("next", reason, strategy)
        return self.last

    def to_json(self) -> dict:
        return {"task": self.task, "ladder": list(self.cfg.ladder), "picked": self.picked, "paused": self._paused,
                "attempts": [asdict(a) for a in self.attempts], "last": self.last.to_json(),
                "config": {k: v for k, v in asdict(self.cfg).items() if k != "ladder"}}
