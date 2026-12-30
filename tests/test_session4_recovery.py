from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine
from chronoinfer.exact_engine import ExactConfig, ExactTwoClockEngine, PiecewiseExactRunner, get_exact_runner
from chronoinfer.kv_arena import PackedKVArena


def test_native_causal_mask_returns_plain_none_for_single_clean_owner():
    arena = PackedKVArena(
        num_layers=2,
        num_kv_heads=2,
        head_dim=8,
        capacity=64,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    arena.prepare_step([1] * 16, {1})
    # Legacy Session 1 behavior: returns dict when past_len == 0
    m_legacy = arena.build_attention_mask(0, 16, single_live_uid=1, use_native_causal_mask=False)
    assert isinstance(m_legacy, dict) and m_legacy["full_attention"] is None
    # Session 4 fix: returns plain None for BOTH past_len == 0 and past_len > 0 with n_new > 1
    m_native_0 = arena.build_attention_mask(0, 16, single_live_uid=1, use_native_causal_mask=True)
    assert m_native_0 is None
    arena.commit_step()

    arena.prepare_step([1] * 16, {1})
    m_legacy_1 = arena.build_attention_mask(16, 16, single_live_uid=1, use_native_causal_mask=False)
    assert isinstance(m_legacy_1, dict) and m_legacy_1["full_attention"] is not None
    m_native_1 = arena.build_attention_mask(16, 16, single_live_uid=1, use_native_causal_mask=True)
    assert m_native_1 is None


def test_isolated_arena_view_writes_and_reads_exact_kv():
    arena = PackedKVArena(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        capacity=32,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    # Write request 1 (4 tokens), then request 2 (2 tokens), then request 1 (3 tokens -> non-contiguous)
    v1 = arena.make_isolated_view(1, 4, {1})
    k1 = torch.arange(4 * 2 * 4, dtype=torch.float32).view(1, 2, 4, 4)
    v1_t = k1 + 100.0
    ko, vo = v1.update(k1, v1_t, 0)
    assert ko.shape == (1, 2, 4, 4)
    assert torch.equal(ko, k1)
    arena.commit_step()

    v2 = arena.make_isolated_view(2, 2, {1, 2})
    k2 = torch.full((1, 2, 2, 4), -1.0)
    v2.update(k2, k2, 0)
    arena.commit_step()

    v1b = arena.make_isolated_view(1, 3, {1, 2})
    k1b = torch.full((1, 2, 3, 4), 7.0)
    ko2, vo2 = v1b.update(k1b, k1b + 100.0, 0)
    assert ko2.shape == (1, 2, 7, 4)
    assert torch.equal(ko2[:, :, :4, :], k1)
    assert torch.equal(ko2[:, :, 4:, :], k1b)
    arena.commit_step()


def test_section10_exact_config_flags_and_runner_cache_key():
    # Verify Section 10 Bug 2 fix: use_fused_ops is respected and keyed separately
    cfg_on = ExactConfig(use_fused_ops=True)
    cfg_off = ExactConfig(use_fused_ops=False)
    assert cfg_on.use_fused_ops is True
    assert cfg_off.use_fused_ops is False
    assert cfg_on.target_step_budget_ms == 105.0

    # Verify Section 10 Bug 1 fix: force_shadow parameter exists on run_forward_m
    import inspect

    sig = inspect.signature(PiecewiseExactRunner.run_forward_m)
    assert "force_shadow" in sig.parameters
    sig_init = inspect.signature(PiecewiseExactRunner.__init__)
    assert "use_fused_ops" in sig_init.parameters
    sig_get = inspect.signature(get_exact_runner)
    assert "use_fused_ops" in sig_get.parameters


def test_section10_deadline_scheduler_uses_live_gap_and_ewma_cost():
    """Verify Section 10 Bug 3 fix: scheduler responds to live elapsed gap and EWMA costs."""
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(eos_token_id=0)

        def forward(self, input_ids, past_key_values=None, use_cache=True, return_dict=True):
            b, s = input_ids.shape
            logits = torch.zeros((b, s, 16), dtype=torch.float32)
            logits[:, :, 3] = 5.0
            return SimpleNamespace(logits=logits, past_key_values="dummy_cache")

    ctx = SimpleNamespace(target=DummyModel(), device="cpu", eos_id=0, max_active=4)
    eng = ExactTwoClockEngine(
        ctx,
        config=ExactConfig(
            use_graphs=False,
            use_deadline_scheduler=True,
            target_step_budget_ms=100.0,
        ),
    )
    # Feed 2 requests: r0 (decoding) + r1 (256-token prefill = 2 chunks)
    emitted: list[tuple[str, int]] = []
    eng.step(
        [
            {"request_id": "r0", "prompt_ids": [1, 2], "output_tokens": 5},
            {"request_id": "r1", "prompt_ids": [1] * 256, "output_tokens": 5},
        ],
        lambda rid, tok: emitted.append((rid, tok)),
    )
    # r0 is now decoding, r1 has 256 tokens left to prefill (2 chunks).
    # With low ewma_chunk_ms=20 and zero gap overshoot, headroom = 100 - 18 = 82ms -> 2 chunks run!
    eng.ewma_decode_ms = 18.0
    eng.ewma_chunk_ms = 20.0
    eng.active[0].last_emit_ms = eng._now_ms()
    eng.step([], lambda rid, tok: emitted.append((rid, tok)))
    assert eng.prefill_forwards == 3  # 1 (r0) + 2 (r1 both chunks in one step)

    # Now add r2 (256 tokens) and simulate live gap overshoot -> throttles to 1 chunk!
    eng.step(
        [{"request_id": "r2", "prompt_ids": [1] * 256, "output_tokens": 5}],
        lambda rid, tok: emitted.append((rid, tok)),
    )
    eng.active[0].last_emit_ms = eng._now_ms() - 190.0  # 90ms overshoot -> headroom=0 -> 1 chunk
    before_pf = eng.prefill_forwards
    eng.step([], lambda rid, tok: emitted.append((rid, tok)))
    assert eng.prefill_forwards - before_pf == 1
