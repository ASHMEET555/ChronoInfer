from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submission import make_engine


class _CanaryModel:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows
        self.step_idx = 0

    def __call__(self, input_ids, past_key_values=None, use_cache=True, return_dict=True):
        row = self.rows[self.step_idx]
        self.step_idx += 1
        logits = torch.tensor(row, dtype=torch.float32).view(1, 1, -1)
        return SimpleNamespace(logits=logits, past_key_values=(self.step_idx,))


def test_adapter_canary_both_variants() -> None:
    canary = json.loads((ROOT / "adapter-canary.json").read_text(encoding="utf-8"))
    for variant in ("optimized", "ablation"):
        model = _CanaryModel(canary["next_token_logits"])
        ctx = SimpleNamespace(target=model, device="cpu", eos_id=canary["eos_id"], max_active=8)
        eng = make_engine(ctx, variant)
        emitted: list[int] = []
        sent = False
        while len(emitted) < canary["request"]["output_tokens"]:
            arr = [canary["request"]] if not sent else []
            sent = True

            def _emit(rid: str, tok: int) -> None:
                assert rid == canary["request"]["request_id"]
                assert isinstance(tok, int)
                emitted.append(tok)

            eng.step(arr, _emit)
        assert emitted == canary["expected_token_ids"], f"{variant}: {emitted} != {canary['expected_token_ids']}"
