from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chronoinfer.exact_gemv import QWEN25_15B_T4_SPECS, select_launch_config
from chronoinfer.s5_engine import ChronoInferS5Engine, S5Config


def test_gemv_specs_and_launch_configs_valid():
    for (N, K), spec in QWEN25_15B_T4_SPECS.items():
        assert K % (spec.lanes * spec.segments) == 0
        assert spec.reduce_mode in ("seq", "half")
        for B in range(2, 9):
            cfg = select_launch_config(spec, N, K, B)
            assert spec.lanes % cfg.vec_lanes == 0
            assert cfg.threads % (spec.lanes // cfg.vec_lanes) == 0


def test_s5_engine_cpu_contract_and_prefix_isolation():
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(eos_token_id=0)

        def forward(self, input_ids, past_key_values=None, use_cache=True, return_dict=True):
            b, s = input_ids.shape
            logits = torch.zeros((b, s, 32), dtype=torch.float32)
            # Deterministic next token depending on last input token
            nxt = (int(input_ids[0, -1].item()) + 1) % 31 + 1
            logits[:, :, nxt] = 10.0
            return SimpleNamespace(logits=logits, past_key_values="dummy_kv")

    ctx = SimpleNamespace(target=DummyModel(), device="cpu", eos_id=0, max_active=8)
    eng = ChronoInferS5Engine(ctx, config=S5Config(use_cuda_graphs=False, use_exact_batched_gemv=False))
    emitted: dict[str, list[int]] = {"r0": [], "r1": []}
    eng.step(
        [
            {"request_id": "r0", "prompt_ids": [1, 2, 3], "output_tokens": 4},
            {"request_id": "r1", "prompt_ids": [10, 11, 12], "output_tokens": 3},
        ],
        lambda rid, tok: emitted[rid].append(tok),
    )
    for _ in range(20):
        eng.step([], lambda rid, tok: emitted[rid].append(tok))
    assert emitted["r0"] == [4, 5, 6, 7]
    assert emitted["r1"] == [13, 14, 15]
    assert len(eng.active) == 0
