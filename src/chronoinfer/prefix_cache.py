from __future__ import annotations

from collections import OrderedDict

import torch


class ReplayPrefixCache:
    """Strictly replay-local, block-aligned LRU prefix KV cache.

    Created fresh on every make_engine() call; holds zero state across replays.
    """

    def __init__(self, block_size: int = 16, max_tokens: int = 4096) -> None:
        self.block_size = block_size
        self.max_tokens = max_tokens
        self._store: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self.cached_tokens: int = 0
        self.hits: int = 0
        self.hit_tokens: int = 0
        self.inserts: int = 0

    def lookup(self, prompt: list[int]) -> tuple[int, torch.Tensor | None]:
        """Return longest aligned prefix strictly shorter than len(prompt)."""
        if len(prompt) <= self.block_size:
            return 0, None
        max_prefix = len(prompt) - 1
        top_aligned = (max_prefix // self.block_size) * self.block_size
        for end in range(top_aligned, 0, -self.block_size):
            key = tuple(prompt[:end])
            kv = self._store.get(key)
            if kv is not None:
                self._store.move_to_end(key)
                self.hits += 1
                self.hit_tokens += end
                return end, kv
        return 0, None

    def insert(self, prompt: list[int], aligned_len: int, kv: torch.Tensor) -> None:
        if aligned_len <= 0 or aligned_len > self.max_tokens:
            return
        key = tuple(prompt[:aligned_len])
        if key in self._store:
            self._store.move_to_end(key)
            return
        while self.cached_tokens + aligned_len > self.max_tokens and self._store:
            _, evicted = self._store.popitem(last=False)
            self.cached_tokens -= int(evicted.shape[-2])
        self._store[key] = kv
        self.cached_tokens += aligned_len
        self.inserts += 1
