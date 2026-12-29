from __future__ import annotations

from typing import Protocol

from .config import EngineConfig


class SchedulableRequest(Protocol):
    uid: int
    prompt: list[int]
    cursor: int
    admit_step: int
    next_input: int | None


class TwoClockScheduler:
    """Adaptive two-clock scheduler balancing Burst TTFT and Streaming Pressure gaps.

    - Idle clock (no active decode streams): uses a larger prefill token budget and
      shortest-remaining-prefill-first (SRPF) with bounded step aging so short prompts
      finish fast while older long prompts never starve.
    - Busy clock (active decode streams present): uses a tighter prefill token budget
      scaled by pending prefill queue depth so decode inter-token gaps stay bounded
      while prefill requests still make steady forward progress.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.cfg = config
        self.idle_steps: int = 0
        self.busy_steps: int = 0

    def plan_prefills(
        self,
        decode_count: int,
        prefill_states: list[SchedulableRequest],
        step_idx: int,
        planned_decode_tokens: int = 0,
    ) -> list[tuple[SchedulableRequest, int]]:
        if not prefill_states:
            return []

        if self.cfg.use_adaptive_budget:
            if decode_count == 0:
                budget = self.cfg.idle_prefill_budget
                self.idle_steps += 1
            else:
                self.busy_steps += 1
                decode_toks = planned_decode_tokens if planned_decode_tokens > 0 else decode_count
                budget = max(
                    self.cfg.busy_min_prefill_budget,
                    self.cfg.busy_step_token_cap - decode_toks,
                )
        else:
            budget = self.cfg.fixed_prefill_budget
            if decode_count == 0:
                self.idle_steps += 1
            else:
                self.busy_steps += 1

        if self.cfg.use_srpf_scheduling:
            w = self.cfg.aging_weight_tokens_per_step
            ordered = sorted(
                prefill_states,
                key=lambda s: (
                    (len(s.prompt) - s.cursor) - w * (step_idx - s.admit_step),
                    s.admit_step,
                    s.uid,
                ),
            )
        else:
            ordered = prefill_states

        plan: list[tuple[SchedulableRequest, int]] = []
        rem = budget
        max_reqs = self.cfg.max_prefill_reqs_per_step
        for s in ordered:
            if rem <= 0 or len(plan) >= max_reqs:
                break
            need = len(s.prompt) - s.cursor
            if need <= 0:
                continue
            take = min(rem, need)
            plan.append((s, take))
            rem -= take
        return plan
