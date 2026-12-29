from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch


@dataclass
class _BaselineState:
    request_id: str
    prompt: list[int]
    budget: int
    cursor: int = 0
    past: Any = None
    next_input: int | None = None
    emitted: int = 0


class OfficialBaselineEngine:
    """Target-only reference engine matching the organizer's specification.

    Admits FIFO up to max_active (8). Each step:
    1. Decode 1 token per already-decoding request in admission order (B=1 each).
    2. Run one 128-token prefill chunk for the oldest request still in prefill (B=1).
    3. Emit first token from final prefill chunk's logits; feed into next decode step.
    """

    CHUNK_SIZE = 128

    def __init__(self, context: Any) -> None:
        self.model = context.target
        self.device = torch.device(context.device)
        self.max_active = int(context.max_active)
        self.waiting: list[_BaselineState] = []
        self.active: list[_BaselineState] = []
        self.decode_forwards: int = 0
        self.prefill_forwards: int = 0

    @torch.inference_mode()
    def _forward(self, state: _BaselineState, token_ids: list[int]) -> int:
        x = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        res = self.model(
            input_ids=x,
            past_key_values=state.past,
            use_cache=True,
            return_dict=True,
        )
        state.past = res.past_key_values
        return int(torch.argmax(res.logits[0, -1, :]).item())

    def _admit(self) -> None:
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.pop(0))

    def step(self, arrivals: list[dict[str, Any]], emit: Callable[[str, int], None]) -> None:
        for req in arrivals:
            prompt = [int(x) for x in req["prompt_ids"]]
            if not prompt:
                raise ValueError("prompt_ids must be nonempty")
            budget = int(req["output_tokens"])
            if not 1 <= budget <= 64:
                raise ValueError("output_tokens must be in [1, 64]")
            self.waiting.append(_BaselineState(str(req["request_id"]), prompt, budget))

        self._admit()
        survivors: list[_BaselineState] = []
        for state in self.active:
            if state.next_input is None:
                survivors.append(state)
                continue
            tok = self._forward(state, [state.next_input])
            self.decode_forwards += 1
            emit(state.request_id, tok)
            state.emitted += 1
            if state.emitted < state.budget:
                state.next_input = tok
                survivors.append(state)
        self.active = survivors
        self._admit()

        prefill = next((s for s in self.active if s.cursor < len(s.prompt)), None)
        if prefill is not None:
            end = min(prefill.cursor + self.CHUNK_SIZE, len(prefill.prompt))
            tok = self._forward(prefill, prefill.prompt[prefill.cursor : end])
            self.prefill_forwards += 1
            prefill.cursor = end
            if prefill.cursor == len(prefill.prompt):
                emit(prefill.request_id, tok)
                prefill.emitted = 1
                if prefill.emitted < prefill.budget:
                    prefill.next_input = tok
                else:
                    self.active = [s for s in self.active if s is not prefill]
        self._admit()

    def stats(self) -> dict[str, int]:
        return {
            "decode_forwards": self.decode_forwards,
            "prefill_forwards": self.prefill_forwards,
        }
