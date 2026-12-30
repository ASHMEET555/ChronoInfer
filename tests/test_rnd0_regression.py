from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chronoinfer.kv_arena import PackedKVArena


def test_arena_replace_uid_kv_and_overwrite_column() -> None:
    arena = PackedKVArena(
        num_layers=2,
        num_kv_heads=1,
        head_dim=4,
        capacity=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
        compact_dead_threshold=32,
    )
    arena.prepare_step([1, 1, 2], {1, 2})
    for l in range(2):
        arena.update(torch.ones((1, 1, 3, 4)), torch.ones((1, 1, 3, 4)), l)
    arena.commit_step()
    assert arena.used == 3 and arena.live_count == 3

    # Overwrite column 2 (uid=2) with value 5.0
    k_new = torch.full((2, 1, 1, 1, 4), 5.0)
    v_new = torch.full((2, 1, 1, 1, 4), 6.0)
    arena.overwrite_column(2, k_new, v_new)
    assert float(arena.buf[0, 0, 0, 0, 2, 0]) == 5.0
    assert float(arena.buf[1, 1, 0, 0, 2, 0]) == 6.0

    # Replace uid=1 KV (2 tokens) with oracle-exact tensor filled with 9.0
    oracle_kv = torch.full((2, 2, 1, 1, 2, 4), 9.0)
    arena.replace_uid_kv(1, oracle_kv, {1, 2})
    # Old columns 0,1 dead; new columns 3,4 owned by 1
    assert arena.owners[:3] == [0, 0, 2]
    assert arena.owners[3:5] == [1, 1]
    assert arena.live_count == 3
    extracted = arena.extract_uid_kv(1)
    assert extracted.shape == (2, 2, 1, 1, 2, 4)
    assert float(extracted.min()) == 9.0 and float(extracted.max()) == 9.0
