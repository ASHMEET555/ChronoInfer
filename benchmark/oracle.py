from __future__ import annotations

from typing import Any

import torch


@torch.inference_mode()
def run_oracle_request(
    model: Any,
    device: str | torch.device,
    prompt_ids: list[int],
    output_tokens: int,
    chunk_size: int = 128,
) -> list[int]:
    """Independent reference oracle: B=1, FP16 SDPA, 128-token prefill chunks, greedy argmax."""
    past = None
    pos = 0
    n = len(prompt_ids)
    last_tok: int | None = None
    while pos < n:
        end = min(pos + chunk_size, n)
        x = torch.tensor([prompt_ids[pos:end]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        if end == n:
            last_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        pos = end

    assert last_tok is not None
    emitted = [last_tok]
    for _ in range(output_tokens - 1):
        x = torch.tensor([[last_tok]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        last_tok = int(torch.argmax(out.logits[0, -1, :]).item())
        emitted.append(last_tok)
    return emitted


def compute_oracle_for_workload(
    model: Any,
    device: str | torch.device,
    requests: list[dict[str, Any]],
) -> dict[str, list[int]]:
    return {
        str(r["request_id"]): run_oracle_request(
            model=model,
            device=device,
            prompt_ids=[int(x) for x in r["prompt_ids"]],
            output_tokens=int(r["output_tokens"]),
        )
        for r in requests
    }
