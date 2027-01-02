from __future__ import annotations

import math
from typing import Any

import torch


class RequestExactKV:
    """Preallocated per-request exact KV storage with optional FP32 decode attention shadow.

    Eliminates per-step DynamicCache `torch.cat` (56x) and `buf_k/v.clone()` (28x)
    allocations while preserving exact tensor layout and arithmetic.

    When `use_shadow=True`, maintains an incremental FP32 copy of `K * sqrt(scale)`
    and `V` expanded to `num_heads`, avoiding re-casting and re-repeating the entire
    KV cache on every decode step (matching PyTorch T4 math SDPA bit-for-bit).
    """

    __slots__ = (
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "groups",
        "head_dim",
        "cap",
        "device",
        "dtype",
        "sf",
        "kv",
        "seq_len",
        "use_shadow",
        "shadow_k",
        "shadow_v",
        "shadow_n",
    )

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        cap: int,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        scaling: float | None = None,
        use_shadow: bool = True,
    ) -> None:
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.cap = cap
        self.device = device
        self.dtype = dtype
        sc = scaling if scaling is not None else (head_dim**-0.5)
        self.sf = math.sqrt(sc)

        # Layout: [num_layers, 2, 1, num_kv_heads, cap, head_dim]
        self.kv = torch.empty(
            (num_layers, 2, 1, num_kv_heads, cap, head_dim), dtype=dtype, device=device
        )
        self.seq_len = 0
        self.use_shadow = use_shadow
        if use_shadow:
            # Layout: [num_layers, 1, num_heads, cap, head_dim] in float32
            self.shadow_k: torch.Tensor | None = torch.empty(
                (num_layers, 1, num_heads, cap, head_dim), dtype=torch.float32, device=device
            )
            self.shadow_v: torch.Tensor | None = torch.empty(
                (num_layers, 1, num_heads, cap, head_dim), dtype=torch.float32, device=device
            )
            self.shadow_n = [0] * num_layers
        else:
            self.shadow_k = None
            self.shadow_v = None
            self.shadow_n = []

    def ensure_capacity(self, needed_total: int) -> None:
        if needed_total <= self.cap:
            return
        new_cap = max(self.cap * 2, needed_total + 64)
        new_kv = torch.empty(
            (self.num_layers, 2, 1, self.num_kv_heads, new_cap, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        if self.seq_len > 0:
            new_kv[:, :, :, :, : self.seq_len, :].copy_(self.kv[:, :, :, :, : self.seq_len, :])
        self.kv = new_kv

        if self.use_shadow and self.shadow_k is not None and self.shadow_v is not None:
            new_sk = torch.empty(
                (self.num_layers, 1, self.num_heads, new_cap, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            new_sv = torch.empty(
                (self.num_layers, 1, self.num_heads, new_cap, self.head_dim),
                dtype=torch.float32,
                device=self.device,
            )
            m = max(self.shadow_n) if self.shadow_n else 0
            if m > 0:
                new_sk[:, :, :, :m, :].copy_(self.shadow_k[:, :, :, :m, :])
                new_sv[:, :, :, :m, :].copy_(self.shadow_v[:, :, :, :m, :])
            self.shadow_k = new_sk
            self.shadow_v = new_sv
        self.cap = new_cap

    def write_layer(
        self, layer_idx: int, start: int, end: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write [1, H_kv, end-start, D] directly in-place and return [:end] views."""
        self.kv[layer_idx, 0, :, :, start:end, :].copy_(k_new)
        self.kv[layer_idx, 1, :, :, start:end, :].copy_(v_new)
        return (
            self.kv[layer_idx, 0, :, :, :end, :],
            self.kv[layer_idx, 1, :, :, :end, :],
        )

    def attend_decode_f32(
        self, layer_idx: int, q: torch.Tensor, end: int
    ) -> torch.Tensor:
        """Bit-exact float32 decode attention using incremental shadow for layer_idx.

        `q` has shape [1, num_heads, 1, head_dim] in float16.
        Returns [1, 1, num_heads, head_dim] in float16.
        """
        assert self.shadow_k is not None and self.shadow_v is not None
        prev_n = self.shadow_n[layer_idx]
        if prev_n == end - 1:
            a, b = end - 1, end
        else:
            a, b = 0, end
        n = b - a
        k_slice = self.kv[layer_idx, 0, :, :, a:b, :]
        v_slice = self.kv[layer_idx, 1, :, :, a:b, :]

        sk_dst = self.shadow_k[layer_idx, :, :, a:b, :]
        sk_dst.view(1, self.num_kv_heads, self.groups, n, self.head_dim).copy_(
            k_slice.unsqueeze(2).expand(1, self.num_kv_heads, self.groups, n, self.head_dim)
        )
        sk_dst.mul_(self.sf)

        sv_dst = self.shadow_v[layer_idx, :, :, a:b, :]
        sv_dst.view(1, self.num_kv_heads, self.groups, n, self.head_dim).copy_(
            v_slice.unsqueeze(2).expand(1, self.num_kv_heads, self.groups, n, self.head_dim)
        )
        self.shadow_n[layer_idx] = end

        qf = q.to(torch.float32) * self.sf
        scores = torch.matmul(qf, self.shadow_k[layer_idx, :, :, :end, :].transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, self.shadow_v[layer_idx, :, :, :end, :])
        return out.to(self.dtype).transpose(1, 2).contiguous()

    def attend_decode_staged_f32(
        self,
        layer_idx: int,
        end: int,
        k_sf_row: torch.Tensor,
        v_row: torch.Tensor,
        q_sf: torch.Tensor,
        out_buf: torch.Tensor,
    ) -> None:
        """Fast staged FP32 decode attention writing directly into `out_buf` [1, H, 1, D] FP32."""
        assert self.shadow_k is not None and self.shadow_v is not None
        prev_n = self.shadow_n[layer_idx]
        if prev_n == end - 1:
            self.shadow_k[layer_idx, 0, :, prev_n, :].copy_(k_sf_row)
            self.shadow_v[layer_idx, 0, :, prev_n, :].copy_(v_row)
            self.shadow_n[layer_idx] = end
        else:
            k_slice = self.kv[layer_idx, 0, :, :, :end, :]
            v_slice = self.kv[layer_idx, 1, :, :, :end, :]
            sk_dst = self.shadow_k[layer_idx, :, :, :end, :]
            sk_dst.view(1, self.num_kv_heads, self.groups, end, self.head_dim).copy_(
                k_slice.unsqueeze(2).expand(1, self.num_kv_heads, self.groups, end, self.head_dim)
            )
            sk_dst.mul_(self.sf)
            sv_dst = self.shadow_v[layer_idx, :, :, :end, :]
            sv_dst.view(1, self.num_kv_heads, self.groups, end, self.head_dim).copy_(
                v_slice.unsqueeze(2).expand(1, self.num_kv_heads, self.groups, end, self.head_dim)
            )
            self.shadow_n[layer_idx] = end

        scores = torch.matmul(q_sf, self.shadow_k[layer_idx, :, :, :end, :].transpose(-2, -1))
        probs = torch.softmax(scores, dim=-1)
        torch.matmul(probs, self.shadow_v[layer_idx, :, :, :end, :], out=out_buf)

    def snapshot_fp16(self, length: int) -> torch.Tensor:
        """Clone [L, 2, 1, H_kv, length, D] for immutable replay-local prefix cache."""
        return self.kv[:, :, :, :, :length, :].clone()

    def load_snapshot(self, snap: torch.Tensor) -> None:
        length = int(snap.shape[-2])
        self.ensure_capacity(length)
        self.kv[:, :, :, :, :length, :].copy_(snap)
        self.seq_len = length
        if self.use_shadow:
            self.shadow_n = [0] * self.num_layers

    def release(self) -> None:
        self.kv = None  # type: ignore[assignment]
        self.shadow_k = None
        self.shadow_v = None
