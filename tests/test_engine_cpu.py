from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chronoinfer.config import EngineConfig
from chronoinfer.kv_arena import PackedKVArena
from chronoinfer.prefix_cache import ReplayPrefixCache
from chronoinfer.scheduler import TwoClockScheduler
from chronoinfer.speculative import propose_ngram_draft


def test_ngram_draft_basic() -> None:
    hist = [10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40]
    assert propose_ngram_draft(hist, max_draft=3, ngram_size=4) == [50, 60, 70]
    assert propose_ngram_draft(hist, max_draft=2, ngram_size=4) == [50, 60]
    assert propose_ngram_draft([1, 2, 3, 4], max_draft=4, ngram_size=4) == []


def test_prefix_cache_lru_and_alignment() -> None:
    pc = ReplayPrefixCache(block_size=4, max_tokens=12)
    kv8 = torch.zeros((2, 1, 1, 1, 8, 4))
    kv4 = torch.zeros((2, 1, 1, 1, 4, 4))
    p1 = list(range(10))
    pc.insert(p1, 8, kv8)
    hit_len, kv = pc.lookup(p1)
    assert hit_len == 8 and kv is not None
    # Strictly shorter than len(prompt)
    hit_len2, _ = pc.lookup(p1[:8])
    assert hit_len2 == 0
    # Eviction check
    pc.insert(list(range(100, 108)), 8, kv8)
    assert pc.cached_tokens <= 12
    pc.insert(list(range(200, 208)), 4, kv4)
    assert pc.cached_tokens <= 12


def test_kv_arena_rollback_and_compaction() -> None:
    arena = PackedKVArena(
        num_layers=2, num_kv_heads=1, head_dim=4, capacity=16,
        dtype=torch.float32, device=torch.device("cpu"), compact_dead_threshold=4,
    )
    arena.prepare_step([1, 1, 2, 2], {1, 2})
    for l in range(2):
        k = torch.ones((1, 1, 4, 4)) * (l + 1)
        v = torch.ones((1, 1, 4, 4)) * (l + 1)
        ko, vo = arena.update(k, v, l)
        assert ko.shape == (1, 1, 4, 4)
    arena.commit_step()
    assert arena.used == 4 and arena.live_count == 4

    # Rollback column 1 (owner 1's rejected draft)
    arena.mark_dead_range(1, 2)
    assert arena.live_count == 3 and arena.owners[1] == 0

    # Release uid 2 and compact
    arena.release_uid(2)
    assert arena.live_count == 1
    arena.compact({1})
    assert arena.used == 1 and arena.live_count == 1 and arena.owners == [1]

    # Single active request with past_len > 0 and n_new > 1 MUST build explicit causal mask
    arena.prepare_step([1, 1, 1], {1})
    mask_dict = arena.build_attention_mask(past_len=1, n_new=3, single_live_uid=1)
    assert mask_dict["full_attention"] is not None
    assert mask_dict["full_attention"].shape == (1, 1, 3, 4)
    assert mask_dict["full_attention"][0, 0, 0].tolist() == [True, True, False, False]
    assert mask_dict["full_attention"][0, 0, 1].tolist() == [True, True, True, False]
    assert mask_dict["full_attention"][0, 0, 2].tolist() == [True, True, True, True]


def test_scheduler_aging_prevents_starvation() -> None:
    class _Req:
        def __init__(self, uid, rem, admit_step):
            self.uid = uid
            self.prompt = [0] * rem
            self.cursor = 0
            self.admit_step = admit_step
            self.next_input = None

    sched = TwoClockScheduler(EngineConfig(use_srpf_scheduling=True, idle_prefill_budget=128, aging_weight_tokens_per_step=64, max_prefill_reqs_per_step=1))
    old_long = _Req(1, 512, admit_step=0)
    new_short = _Req(2, 128, admit_step=10)
    # At step 10, old_long effective = 512 - 640 = -128 < new_short effective = 128 -> old_long wins!
    plan = sched.plan_prefills(decode_count=0, prefill_states=[old_long, new_short], step_idx=10)
    assert plan[0][0].uid == 1
