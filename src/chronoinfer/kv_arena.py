from __future__ import annotations

from typing import Any

import torch


class _IsolatedArenaView:
    """Single-request HF DynamicCache-compatible view backed by PackedKVArena.

    Presents a contiguous [1, H_kv, seq_len, D] KV slice for one request so
    `Qwen2ForCausalLM` executes with `attention_mask=None` (oracle-identical
    SDPA kernel dispatch) while writing new KV columns back into the shared
    preallocated arena.
    """

    def __init__(self, arena: PackedKVArena, uid: int, past_indices: list[int], new_start: int, n_new: int) -> None:
        self.arena = arena
        self.uid = uid
        self.past_len = len(past_indices)
        self.new_start = new_start
        self.n_new = n_new
        self._is_contiguous = (
            self.past_len == 0
            or (past_indices[-1] - past_indices[0] + 1 == self.past_len and past_indices[-1] + 1 == new_start)
        )
        self._contig_start = past_indices[0] if (self.past_len > 0 and self._is_contiguous) else new_start
        self._past_idx_t = (
            None
            if (self._is_contiguous or self.past_len == 0)
            else torch.tensor(past_indices, dtype=torch.long, device=arena.device)
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.past_len

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.past_len

    def get_mask_sizes(self, q_length: Any, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(q_length) if isinstance(q_length, int) else int(q_length.shape[0])
        return self.past_len + q_len, 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.new_start
        end = start + self.n_new
        self.arena.buf[0, layer_idx, :, :, start:end, :].copy_(key_states)
        self.arena.buf[1, layer_idx, :, :, start:end, :].copy_(value_states)
        if self._is_contiguous:
            s0 = self._contig_start
            return (
                self.arena.buf[0, layer_idx, :, :, s0:end, :],
                self.arena.buf[1, layer_idx, :, :, s0:end, :],
            )
        past_k = self.arena.buf[0, layer_idx, :, :, self._past_idx_t, :]
        past_v = self.arena.buf[1, layer_idx, :, :, self._past_idx_t, :]
        return (
            torch.cat([past_k, key_states], dim=-2),
            torch.cat([past_v, value_states], dim=-2),
        )


class PackedKVArena:
    """Preallocated contiguous KV arena for packed B=1 multi-request forward passes.

    Tensor layout: [2, num_layers, 1, num_kv_heads, capacity, head_dim]
    Index 0 stores keys, index 1 stores values.
    Supports O(1) per-layer writes, O(1) speculative rollback by marking rejected
    columns as dead (owner = 0), GPU-resident owner tracking for fast 4D masks,
    isolated single-request reference-shaped views, and lazy compaction.
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        capacity: int,
        dtype: torch.dtype,
        device: torch.device,
        compact_dead_threshold: int = 256,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.capacity = capacity
        self.dtype = dtype
        self.device = device
        self.compact_dead_threshold = compact_dead_threshold

        self.buf = torch.empty(
            (2, num_layers, 1, num_kv_heads, capacity, head_dim),
            dtype=dtype,
            device=device,
        )
        self.owners_gpu = torch.zeros((capacity,), dtype=torch.int32, device=device)
        self.arange_gpu = torch.arange(capacity, dtype=torch.long, device=device)

        self.owners: list[int] = []
        self.used: int = 0
        self.live_count: int = 0
        self.pending_new: int = 0
        self.compactions: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.used

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.used

    def get_mask_sizes(self, q_length: Any, layer_idx: int = 0) -> tuple[int, int]:
        q_len = int(q_length) if isinstance(q_length, int) else int(q_length.shape[0])
        return self.used + q_len, 0

    def _grow(self, min_capacity: int) -> None:
        new_cap = max(self.capacity * 2, min_capacity + 512)
        new_buf = torch.empty(
            (2, self.num_layers, 1, self.num_kv_heads, new_cap, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        if self.used > 0:
            new_buf[:, :, :, :, : self.used, :].copy_(self.buf[:, :, :, :, : self.used, :])
        self.buf = new_buf

        new_owners = torch.zeros((new_cap,), dtype=torch.int32, device=self.device)
        if self.used > 0:
            new_owners[: self.used].copy_(self.owners_gpu[: self.used])
        self.owners_gpu = new_owners
        self.arange_gpu = torch.arange(new_cap, dtype=torch.long, device=self.device)
        self.capacity = new_cap

    def ensure_capacity(self, needed: int, live_uids: set[int]) -> None:
        dead = self.used - self.live_count
        if dead >= self.compact_dead_threshold or self.used + needed > self.capacity:
            self.compact(live_uids)
        if self.used + needed > self.capacity:
            self._grow(self.used + needed)

    def compact(self, live_uids: set[int]) -> None:
        if self.used == 0:
            return
        keep = [i for i, uid in enumerate(self.owners) if uid in live_uids]
        if len(keep) == self.used:
            self.live_count = self.used
            return
        self.compactions += 1
        if not keep:
            self.used = 0
            self.live_count = 0
            self.owners.clear()
            return
        idx = torch.tensor(keep, dtype=torch.long, device=self.device)
        kept = self.buf[:, :, :, :, idx, :]
        new_used = len(keep)
        self.buf[:, :, :, :, :new_used, :].copy_(kept)
        new_owners = [self.owners[i] for i in keep]
        self.owners = new_owners
        self.owners_gpu[:new_used].copy_(
            torch.tensor(new_owners, dtype=torch.int32, device=self.device)
        )
        self.used = new_used
        self.live_count = new_used

    def mark_dead_range(self, start: int, end: int) -> None:
        """Mark [start, end) columns as unowned (0) in O(1) for speculative rollback."""
        if end <= start:
            return
        for i in range(start, end):
            if self.owners[i] != 0:
                self.owners[i] = 0
                self.live_count -= 1
        self.owners_gpu[start:end].zero_()

    def release_uid(self, uid: int) -> None:
        """Mark all columns belonging to a finished request as dead."""
        dead_indices = [i for i, o in enumerate(self.owners) if o == uid]
        if not dead_indices:
            return
        for i in dead_indices:
            self.owners[i] = 0
        self.live_count -= len(dead_indices)
        idx = torch.tensor(dead_indices, dtype=torch.long, device=self.device)
        self.owners_gpu.index_fill_(0, idx, 0)

    def append_prefix(self, uid: int, prefix_kv: torch.Tensor, live_uids: set[int]) -> None:
        plen = int(prefix_kv.shape[-2])
        self.ensure_capacity(plen, live_uids)
        start = self.used
        end = start + plen
        self.buf[:, :, :, :, start:end, :].copy_(prefix_kv)
        self.owners.extend([uid] * plen)
        self.owners_gpu[start:end].fill_(uid)
        self.used = end
        self.live_count += plen

    def extract_uid_kv(self, uid: int, max_tokens: int | None = None) -> torch.Tensor:
        indices = [i for i, o in enumerate(self.owners) if o == uid]
        if max_tokens is not None:
            indices = indices[:max_tokens]
        idx = torch.tensor(indices, dtype=torch.long, device=self.device)
        return self.buf[:, :, :, :, idx, :].clone()

    def uid_indices(self, uid: int) -> list[int]:
        return [i for i, o in enumerate(self.owners[: self.used]) if o == uid]

    def make_isolated_view(self, uid: int, n_new: int, live_uids: set[int]) -> _IsolatedArenaView:
        """Reserve `n_new` columns for `uid` and return an isolated reference-shaped cache view."""
        past_indices = self.uid_indices(uid)
        self.prepare_step([uid] * n_new, live_uids)
        # Re-read past_indices if ensure_capacity compacted the arena
        past_indices = self.uid_indices(uid)
        return _IsolatedArenaView(self, uid, past_indices, self.used, n_new)

    def prepare_step(self, new_uids: list[int], live_uids: set[int]) -> None:
        n = len(new_uids)
        self.ensure_capacity(n, live_uids)
        start = self.used
        end = start + n
        self.pending_new = n
        self.owners.extend(new_uids)
        self.owners_gpu[start:end].copy_(
            torch.tensor(new_uids, dtype=torch.int32, device=self.device)
        )

    def commit_step(self) -> None:
        self.used += self.pending_new
        self.live_count += self.pending_new
        self.pending_new = 0

    def build_attention_mask(
        self,
        past_len: int,
        n_new: int,
        single_live_uid: int | None,
        use_native_causal_mask: bool = False,
    ) -> dict[str, torch.Tensor | None] | None:
        """Build 4D causal+owner boolean mask, or native causal fast-path when single clean owner.

        When `use_native_causal_mask=True` and a single active request owns every live
        column in `[0, past_len)` with zero dead columns, returns plain `None` so
        Transformers invokes the exact same `create_causal_mask` / SDPA dispatch as
        the B=1 reference oracle for all `(past_len, n_new)` shapes.
        """
        total_kv = past_len + n_new
        is_single_clean = single_live_uid is not None and self.live_count == past_len
        if use_native_causal_mask and is_single_clean:
            return None
        if is_single_clean and (past_len == 0 or n_new == 1):
            return {"full_attention": None}

        all_owners = self.owners_gpu[:total_kv]
        q_owners = all_owners[past_len:total_kv]
        q_idx = self.arange_gpu[:n_new]
        k_idx = self.arange_gpu[:total_kv]
        # Same owner (and non-zero) AND causal within the newly appended block
        mask_2d = (q_owners[:, None] == all_owners[None, :]) & (k_idx[None, :] <= (past_len + q_idx)[:, None])
        return {"full_attention": mask_2d.view(1, 1, n_new, total_kv)}

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.used
        end = start + self.pending_new
        self.buf[0, layer_idx, :, :, start:end, :].copy_(key_states)
        self.buf[1, layer_idx, :, :, start:end, :].copy_(value_states)
        return (
            self.buf[0, layer_idx, :, :, :end, :],
            self.buf[1, layer_idx, :, :, :end, :],
        )
