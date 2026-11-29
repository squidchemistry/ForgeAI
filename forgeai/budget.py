"""Budget cap (stretch goal).

Every run must end with a report, so the core stages (intake, guard, generator,
evals, judge calibration, baseline eval) always run. The budget limits the
optional, open-ended part: optimizer iterations. Before each iteration the
pipeline asks whether the spend so far plus the projected cost of one more
iteration (measured on the baseline eval) still fits; if not, the optimizer
stops and the report says why.

Tokens count real model work only (cache hits record 0 tokens); minutes are
wall-clock time since the build started.

Independently of any cap, the optimizer stops when iterations stop paying for
themselves (`payoff_stop`): an iteration pays if its change was kept, i.e. it
raised the dev pass rate (by at least `min_gain`) without net regressions.
After `patience` non-paying iterations in a row (default 2) another iteration
is unlikely to be worth a full eval pass, so the loop ends and the report says
so, with what those iterations cost.
"""

from __future__ import annotations

import time
from typing import Callable

from .config import Budget
from .llm import Usage
from .schemas import ChangeLogEntry


def paid(e: ChangeLogEntry, min_gain: float = 0.0) -> bool:
    gain = (e.score_after or 0.0) - e.score_before
    return bool(e.accepted) and gain > 0 and gain >= min_gain


def payoff_stop(changelog: list[ChangeLogEntry], patience: int | None, min_gain: float = 0.0) -> str | None:
    """Reason to stop if the last `patience` iterations all failed to pay, else None."""
    if not patience:
        return None
    streak = []
    for e in reversed(changelog):
        if paid(e, min_gain):
            break
        streak.append(e)
    if len(streak) < patience:
        return None
    tokens = sum(e.tokens or 0 for e in streak)
    minutes = sum(e.minutes or 0.0 for e in streak)
    need = f"a kept dev gain of at least {min_gain:.0%}" if min_gain else "a kept dev gain"
    return (f"the last {len(streak)} iterations did not pay for themselves (none produced {need}; "
            f"they cost {tokens:,} model tokens and {minutes:.1f} min)")


class BudgetTracker:
    def __init__(self, budget: Budget, usage: Usage, clock: Callable[[], float] = time.monotonic):
        self.budget = budget
        self.usage = usage
        self.clock = clock
        self.start = clock()
        self.stop_reason = ""

    @property
    def limited(self) -> bool:
        return self.budget.max_tokens is not None or self.budget.max_minutes is not None

    def used(self) -> tuple[int, float]:
        return self.usage.total_tokens, (self.clock() - self.start) / 60

    def mark(self) -> tuple[int, float]:
        """Snapshot to measure the cost of a stage: cost = used() - mark."""
        return self.used()

    def would_exceed(self, next_cost: tuple[int, float] = (0, 0.0)) -> str | None:
        """Reason string if spend so far plus `next_cost` breaks a limit, else None."""
        tokens, minutes = self.used()
        b = self.budget
        if b.max_tokens is not None and tokens + next_cost[0] > b.max_tokens:
            return (f"token budget: {tokens:,} used + ~{next_cost[0]:,} for one more iteration "
                    f"> {b.max_tokens:,}")
        if b.max_minutes is not None and minutes + next_cost[1] > b.max_minutes:
            return (f"time budget: {minutes:.1f} min used + ~{next_cost[1]:.1f} min for one more iteration "
                    f"> {b.max_minutes:g} min")
        return None

    def summary(self) -> str:
        tokens, minutes = self.used()
        limits = []
        if self.budget.max_tokens is not None:
            limits.append(f"{self.budget.max_tokens:,} tokens")
        if self.budget.max_minutes is not None:
            limits.append(f"{self.budget.max_minutes:g} min")
        cap = " / ".join(limits) if limits else "none"
        s = f"Budget cap: {cap}. Used: {tokens:,} model tokens (cache hits excluded), {minutes:.1f} min."
        if self.stop_reason:
            s += f" Optimizer stopped early - {self.stop_reason}."
        return s
