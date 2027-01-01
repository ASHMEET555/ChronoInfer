"""ChronoInfer Session 5: Bit-Exact Multi-Request Batched Decode + 128-Chunk Prefill Runner.

Executes B in 1..8 independent decoding requests in a single pass using:
- Startup-verified custom NVRTC CUDA multi-row FP16 GEMV (`exact_gemv.py`)
  that reads each model weight matrix ONCE for all B rows while matching
  T4 cuBLAS M=1 FP16 accumulation order bit-for-bit.
- Per-row bit-exact RMSNorm (`fused_rms_norm` on `[1, 1, H]`) so normalization
  reductions are identical to B=1.
- Elementwise rotary embedding and `fused_silu_mul`.
- Per-request exact attention over each request's independent `RequestExactKV`
  using incremental FP32 decode shadow (`attend_decode_f32`), matching eager
  T4 FP16 math SDPA bit-for-bit.
- Piecewise CUDA graphs for M=128 (prefill chunk) and B=1..8 (batched decode)
  sharing a single graph memory pool.

Includes a mandatory startup bit-exactness self-check comparing both M=128
prefill and B=4 multi-request batched decode (distinct prompts & cache lengths)
against unmodified eager `Qwen2ForCausalLM`. Any failure disables graphs or
batched GEMV conservatively.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from .exact_fused import fused_rms_norm, fused_silu_mul, verify_fused_bit_exact
from .exact_gemv import ExactLinearDispatcher
from .exact_kv import RequestExactKV


class ExactBatchedRunner:
    """Bit-exact piecewise CUDA-graph runner for M=128 prefill and B=1..8 decode."""

    def __init__(
        self,
        model: Any,
        device: torch.device,
        max_batch: int = 8,
        use_graphs: bool = True,
        use_batched_gemv: bool = True,
        use_fused_ops: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.cfg = model.config
        self.num_layers = int(self.cfg.num_hidden_layers)
        self.num_heads = int(self.cfg.num_attention_heads)
        self.num_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.num_heads))
        self.hidden_size = int(self.cfg.hidden_size)
        self.vocab_size = int(self.cfg.vocab_size)
        self.scaling = float(getattr(self.model.model.layers[0].self_attn, "scaling", self.head_dim**-0.5))
        try:
            self.dtype = next(model.parameters()).dtype
        except StopIteration:
            self.dtype = torch.float16

        self.max_batch = max(1, min(8, int(max_batch)))
        self.is_cuda = device.type == "cuda"
        self.use_graphs = bool(use_graphs and self.is_cuda)
        self.use_fused_requested = bool(use_fused_ops)
        self.use_gemv_requested = bool(use_batched_gemv)

        self.fused_verified = (
            verify_fused_bit_exact(device) if (self.is_cuda and self.use_fused_requested) else False
        )
        self.dispatcher = (
            ExactLinearDispatcher(model, device, max_batch=self.max_batch)
            if (self.is_cuda and self.use_gemv_requested)
            else None
        )
        self.gemv_verified = bool(
            self.dispatcher is not None
            and self.dispatcher.enabled
            and len(self.dispatcher.failed_shapes) == 0
        )
        self.shadow_verified = False
        self.batched_verified = False

        self._cos_table: torch.Tensor | None = None
        self._sin_table: torch.Tensor | None = None
        self._mask_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._graph_pool: Any = None
        self._pinned_refs: list[Any] = []
        self._prefill_graph_128: Callable[..., int | None] | None = None
        self._decode_graphs: dict[int, Callable[..., list[int]]] = {}

        if self.is_cuda:
            self._init_tables()
            if self.use_graphs:
                self._init_graphs()
            else:
                self.shadow_verified = False

    @torch.inference_mode()
    def _init_tables(self) -> None:
        max_pos = 1024
        pos_all = torch.arange(max_pos, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy_h = torch.empty((1, max_pos, self.hidden_size), device=self.device, dtype=self.dtype)
        self._cos_table, self._sin_table = self.model.model.rotary_emb(dummy_h, pos_all)

    def _get_causal_mask(self, past_len: int, m: int) -> torch.Tensor:
        key = (past_len, m)
        cm = self._mask_cache.get(key)
        if cm is None:
            q_idx = torch.arange(m, device=self.device)
            k_idx = torch.arange(past_len + m, device=self.device)
            cm = (k_idx[None, :] <= (past_len + q_idx)[:, None]).view(1, 1, m, past_len + m)
            self._mask_cache[key] = cm
        return cm

    @torch.inference_mode()
    def _init_graphs(self) -> None:
        self._graph_pool = torch.cuda.graphs.graph_pool_handle()
        self._prefill_graph_128 = self._capture_prefill_m(128)
        self._decode_graphs[1] = self._capture_batched_decode(1)

        # 1. Verify B=1 decode + M=128 prefill + FP32 shadow bit-exactness
        if not self._self_check_single_and_shadow():
            self.use_graphs = False
            self._prefill_graph_128 = None
            self._decode_graphs.clear()
            return

        # 2. Capture B=2..max_batch batched decode graphs if GEMV is verified
        if self.gemv_verified:
            for b in range(2, self.max_batch + 1):
                self._decode_graphs[b] = self._capture_batched_decode(b)
            self.batched_verified = self._self_check_batched_bit_exact()
            if not self.batched_verified:
                for b in range(2, self.max_batch + 1):
                    self._decode_graphs.pop(b, None)
                self.gemv_verified = False

    @torch.inference_mode()
    def _self_check_single_and_shadow(self) -> bool:
        try:
            seq = [17 + (i % 13) for i in range(128)]
            x128 = torch.tensor([seq], dtype=torch.long, device=self.device)
            ref0 = self.model(input_ids=x128, use_cache=True, return_dict=True)
            ref_toks = [int(torch.argmax(ref0.logits[0, -1, :]).item())]
            past = ref0.past_key_values
            for _ in range(3):
                out = self.model(
                    input_ids=torch.tensor([[ref_toks[-1]]], dtype=torch.long, device=self.device),
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                past = out.past_key_values
                ref_toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))

            kv = RequestExactKV(
                self.num_layers,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                cap=192,
                device=self.device,
                dtype=self.dtype,
                scaling=self.scaling,
                use_shadow=True,
            )
            assert self._prefill_graph_128 is not None
            t0 = self._prefill_graph_128(x128, kv, 0, True)
            got = [t0]
            for s_i in range(3):
                toks = self._decode_graphs[1]([got[-1]], [kv], [128 + s_i], True)
                got.append(toks[0])

            # Check tokens AND all 28 layers' K/V cache equality
            ok = got == ref_toks
            if ok:
                for l_idx in range(self.num_layers):
                    rk = past.layers[l_idx].keys if hasattr(past, "layers") else past.key_cache[l_idx]
                    rv = past.layers[l_idx].values if hasattr(past, "layers") else past.value_cache[l_idx]
                    if not (torch.equal(rk, kv.kv[l_idx, 0, :, :, :131, :]) and torch.equal(rv, kv.kv[l_idx, 1, :, :, :131, :])):
                        ok = False
                        break
            kv.release()
            self.shadow_verified = ok
            return ok
        except Exception:
            return False

    @torch.inference_mode()
    def _self_check_batched_bit_exact(self) -> bool:
        """Verify B=4 batched decode with distinct prompts & distinct cache lengths matches eager B=1."""
        test_b = min(4, self.max_batch)
        if test_b < 2 or test_b not in self._decode_graphs:
            return False
        try:
            prompts = [
                [17 + (i * 7 + b * 101) % 30000 for i in range(64 + b * 23)]
                for b in range(test_b)
            ]
            ref_toks: list[list[int]] = []
            kvs: list[RequestExactKV] = []
            cur_toks: list[int] = []
            past_lens: list[int] = []

            for b, seq in enumerate(prompts):
                # Eager reference
                past = None
                for s in range(0, len(seq), 128):
                    x = torch.tensor([seq[s : s + 128]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
                    past = out.past_key_values
                t0 = int(torch.argmax(out.logits[0, -1, :]).item())
                r_seq = [t0]
                for _ in range(3):
                    out = self.model(
                        input_ids=torch.tensor([[r_seq[-1]]], dtype=torch.long, device=self.device),
                        past_key_values=past,
                        use_cache=True,
                        return_dict=True,
                    )
                    past = out.past_key_values
                    r_seq.append(int(torch.argmax(out.logits[0, -1, :]).item()))
                ref_toks.append(r_seq)

                # Candidate KV prefill
                kv = RequestExactKV(
                    self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim,
                    cap=len(seq) + 8, device=self.device, dtype=self.dtype,
                    scaling=self.scaling, use_shadow=self.shadow_verified,
                )
                pos = 0
                c0 = None
                for s in range(0, len(seq), 128):
                    ch = seq[s : s + 128]
                    wf = (s + len(ch)) == len(seq)
                    c0 = self.run_prefill_chunk(ch, kv, pos, need_logits=wf)
                    pos += len(ch)
                assert c0 == t0
                kvs.append(kv)
                cur_toks.append(t0)
                past_lens.append(pos)

            # Run 3 batched decode steps across all test_b distinct requests
            got_seqs = [[t] for t in cur_toks]
            for _ in range(3):
                nxt = self._decode_graphs[test_b](cur_toks, kvs, past_lens, self.shadow_verified)
                for b in range(test_b):
                    got_seqs[b].append(nxt[b])
                    past_lens[b] += 1
                cur_toks = nxt

            for kv in kvs:
                kv.release()
            return got_seqs == ref_toks
        except Exception:
            return False

    @torch.inference_mode()
    def _capture_prefill_m(self, m_len: int) -> Callable[..., int | None]:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        m = self.model
        L, H, H_kv, D = self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim
        device, dtype = self.device, self.dtype
        cos_table, sin_table = self._cos_table, self._sin_table
        assert cos_table is not None and sin_table is not None

        buf_ids = torch.zeros((1, m_len), dtype=torch.long, device=device)
        buf_cos = torch.zeros((1, m_len, D), dtype=dtype, device=device)
        buf_sin = torch.zeros((1, m_len, D), dtype=dtype, device=device)
        buf_h = torch.zeros((1, m_len, self.hidden_size), dtype=dtype, device=device)
        buf_res = torch.zeros((1, m_len, self.hidden_size), dtype=dtype, device=device)
        buf_q = torch.zeros((1, H, m_len, D), dtype=dtype, device=device)
        buf_k = torch.zeros((1, H_kv, m_len, D), dtype=dtype, device=device)
        buf_v = torch.zeros((1, H_kv, m_len, D), dtype=dtype, device=device)
        buf_attn_out = torch.zeros((1, m_len, H * D), dtype=dtype, device=device)
        buf_logits = torch.zeros((1, 1, self.vocab_size), dtype=dtype, device=device)
        use_fused = self.fused_verified

        def run_embed() -> None:
            buf_h.copy_(m.model.embed_tokens(buf_ids))

        def run_pre(layer: Any) -> None:
            buf_res.copy_(buf_h)
            if use_fused:
                x, _ = fused_rms_norm(buf_h, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
            else:
                x = layer.input_layernorm(buf_h)
            sa = layer.self_attn
            q = sa.q_proj(x).view(1, m_len, H, D).transpose(1, 2)
            k = sa.k_proj(x).view(1, m_len, H_kv, D).transpose(1, 2)
            v = sa.v_proj(x).view(1, m_len, H_kv, D).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, buf_cos, buf_sin)
            buf_q.copy_(q)
            buf_k.copy_(k)
            buf_v.copy_(v)

        def run_post(layer: Any) -> None:
            o_out = layer.self_attn.o_proj(buf_attn_out)
            if use_fused:
                x_mlp, res2 = fused_rms_norm(
                    o_out,
                    layer.post_attention_layernorm.weight,
                    layer.post_attention_layernorm.variance_epsilon,
                    residual=buf_res,
                )
                mlp_h = layer.mlp.down_proj(
                    fused_silu_mul(layer.mlp.gate_proj(x_mlp), layer.mlp.up_proj(x_mlp))
                )
                buf_h.copy_(res2 + mlp_h)
            else:
                h = buf_res + o_out
                res2 = h
                h = layer.mlp(layer.post_attention_layernorm(h))
                buf_h.copy_(res2 + h)

        def run_head() -> None:
            h = m.model.norm(buf_h)
            buf_logits.copy_(m.lm_head(h)[:, -1:, :])

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run_embed()
            for layer in m.model.layers:
                run_pre(layer)
                run_post(layer)
            run_head()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        pool = self._graph_pool
        g_embed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_embed, pool=pool):
            run_embed()
        g_pre, g_post = [], []
        for layer in m.model.layers:
            gp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gp, pool=pool):
                run_pre(layer)
            g_pre.append(gp)
            gq = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gq, pool=pool):
                run_post(layer)
            g_post.append(gq)
        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head, pool=pool):
            run_head()

        self._pinned_refs.append(
            (buf_ids, buf_cos, buf_sin, buf_h, buf_res, buf_q, buf_k, buf_v, buf_attn_out, buf_logits, g_embed, g_pre, g_post, g_head)
        )
        layers = m.model.layers

        def forward_prefill(ids_t: torch.Tensor, cache: RequestExactKV, past_len: int, need_logits: bool) -> int | None:
            buf_ids.copy_(ids_t)
            new_len = past_len + m_len
            buf_cos.copy_(cos_table[:, past_len:new_len, :])
            buf_sin.copy_(sin_table[:, past_len:new_len, :])
            g_embed.replay()

            cache.ensure_capacity(new_len)
            cm = self._get_causal_mask(past_len, m_len) if past_len > 0 else None
            for i in range(L):
                sa = layers[i].self_attn
                g_pre[i].replay()
                k_all, v_all = cache.write_layer(i, past_len, new_len, buf_k, buf_v)
                ao, _ = sdpa_attention_forward(sa, buf_q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling)
                buf_attn_out.copy_(ao.reshape(1, m_len, H * D))
                g_post[i].replay()
            cache.seq_len = new_len

            if need_logits:
                g_head.replay()
                return int(torch.argmax(buf_logits[0, 0, :]).item())
            return None

        return forward_prefill

    @torch.inference_mode()
    def _capture_batched_decode(self, B: int) -> Callable[..., list[int]]:
        """Capture bit-exact piecewise CUDA graphs for B simultaneous 1-token decodes."""
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        m = self.model
        L, H, H_kv, D = self.num_layers, self.num_heads, self.num_kv_heads, self.head_dim
        device, dtype = self.device, self.dtype
        cos_table, sin_table = self._cos_table, self._sin_table
        assert cos_table is not None and sin_table is not None
        use_fused = self.fused_verified
        disp = self.dispatcher

        def lin(x_2d: torch.Tensor, mod: torch.nn.Linear) -> torch.Tensor:
            if B == 1 or disp is None or not self.gemv_verified:
                if B == 1:
                    return mod(x_2d.unsqueeze(0)).squeeze(0)
                return torch.cat([mod(x_2d[b : b + 1].unsqueeze(0)).squeeze(0) for b in range(B)], dim=0)
            return disp.linear(x_2d, mod)

        def norm_per_row(norm_mod: Any, x_3d: torch.Tensor, res_3d: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            # x_3d: [B, 1, H] -> runs each row as exact [1, 1, H]
            if B == 1:
                if use_fused:
                    out, s = fused_rms_norm(x_3d, norm_mod.weight, norm_mod.variance_epsilon, residual=res_3d)
                    return out, (s if res_3d is not None else x_3d)
                s = x_3d if res_3d is None else (res_3d + x_3d)
                return norm_mod(s), s
            out = torch.empty_like(x_3d)
            s_out = x_3d if res_3d is None else torch.empty_like(x_3d)
            for b in range(B):
                xb = x_3d[b : b + 1]
                rb = None if res_3d is None else res_3d[b : b + 1]
                if use_fused:
                    ob, sb = fused_rms_norm(xb, norm_mod.weight, norm_mod.variance_epsilon, residual=rb)
                    out[b : b + 1].copy_(ob)
                    if rb is not None:
                        s_out[b : b + 1].copy_(sb)
                else:
                    sb = xb if rb is None else (rb + xb)
                    out[b : b + 1].copy_(norm_mod(sb))
                    if rb is not None:
                        s_out[b : b + 1].copy_(sb)
            return out, s_out

        buf_ids = torch.zeros((B, 1), dtype=torch.long, device=device)
        buf_pos = torch.zeros((B,), dtype=torch.long, device=device)
        buf_cos = torch.zeros((1, B, D), dtype=dtype, device=device)
        buf_sin = torch.zeros((1, B, D), dtype=dtype, device=device)
        buf_h = torch.zeros((B, 1, self.hidden_size), dtype=dtype, device=device)
        buf_res = torch.zeros((B, 1, self.hidden_size), dtype=dtype, device=device)
        # Per-request exact [1, H, 1, D] / [1, H_kv, 1, D] contiguous buffers
        buf_q = [torch.zeros((1, H, 1, D), dtype=dtype, device=device) for _ in range(B)]
        buf_k = [torch.zeros((1, H_kv, 1, D), dtype=dtype, device=device) for _ in range(B)]
        buf_v = [torch.zeros((1, H_kv, 1, D), dtype=dtype, device=device) for _ in range(B)]
        # Staged FP32 shadow buffers computed inside CUDA graphs (zero eager cast/repeat/scale)
        groups = H // H_kv
        sf = self.scaling ** 0.5
        buf_stage_k = torch.zeros((B, H, D), dtype=torch.float32, device=device)
        buf_stage_v = torch.zeros((B, H, D), dtype=torch.float32, device=device)
        buf_qf = [torch.zeros((1, H, 1, D), dtype=torch.float32, device=device) for _ in range(B)]
        buf_obuf = torch.zeros((B, H, 1, D), dtype=torch.float32, device=device)
        buf_attn_out = torch.zeros((B, H * D), dtype=dtype, device=device)
        buf_toks = torch.zeros((B,), dtype=torch.long, device=device)

        def run_embed() -> None:
            buf_h.copy_(m.model.embed_tokens(buf_ids))
            buf_cos.copy_(cos_table[0, buf_pos, :].unsqueeze(0))
            buf_sin.copy_(sin_table[0, buf_pos, :].unsqueeze(0))

        def run_pre(layer: Any) -> None:
            buf_res.copy_(buf_h)
            x_3d, _ = norm_per_row(layer.input_layernorm, buf_h)
            x_2d = x_3d.view(B, self.hidden_size)
            sa = layer.self_attn
            q_all = lin(x_2d, sa.q_proj).view(1, B, H, D).transpose(1, 2)
            k_all = lin(x_2d, sa.k_proj).view(1, B, H_kv, D).transpose(1, 2)
            v_all = lin(x_2d, sa.v_proj).view(1, B, H_kv, D).transpose(1, 2)
            q_all, k_all = apply_rotary_pos_emb(q_all, k_all, buf_cos, buf_sin)
            for b in range(B):
                buf_q[b].copy_(q_all[:, :, b : b + 1, :])
                buf_k[b].copy_(k_all[:, :, b : b + 1, :])
                buf_v[b].copy_(v_all[:, :, b : b + 1, :])
            # Stage FP32 scaled K, V (GQA-expanded) and scaled Q inside CUDA graph
            k_f32 = k_all[0].transpose(0, 1).to(torch.float32) * sf  # [B, H_kv, D]
            v_f32 = v_all[0].transpose(0, 1).to(torch.float32)       # [B, H_kv, D]
            buf_stage_k.view(B, H_kv, groups, D).copy_(k_f32.unsqueeze(2).expand(B, H_kv, groups, D))
            buf_stage_v.view(B, H_kv, groups, D).copy_(v_f32.unsqueeze(2).expand(B, H_kv, groups, D))
            q_f32 = q_all.to(torch.float32) * sf
            for b in range(B):
                buf_qf[b].copy_(q_f32[:, :, b : b + 1, :])

        def run_post(layer: Any, staged_cast: bool = True) -> None:
            if staged_cast:
                buf_attn_out.copy_(buf_obuf.transpose(1, 2).reshape(B, H * D))
            o_out = lin(buf_attn_out, layer.self_attn.o_proj).view(B, 1, self.hidden_size)
            x_mlp_3d, res2 = norm_per_row(layer.post_attention_layernorm, o_out, res_3d=buf_res)
            x_mlp = x_mlp_3d.view(B, self.hidden_size)
            g_out = lin(x_mlp, layer.mlp.gate_proj)
            u_out = lin(x_mlp, layer.mlp.up_proj)
            if use_fused:
                act = fused_silu_mul(g_out, u_out)
            else:
                act = layer.mlp.act_fn(g_out) * u_out
            mlp_h = lin(act, layer.mlp.down_proj).view(B, 1, self.hidden_size)
            buf_h.copy_(res2 + mlp_h)

        def run_head() -> None:
            h_3d, _ = norm_per_row(m.model.norm, buf_h)
            logits_2d = lin(h_3d.view(B, self.hidden_size), m.lm_head)
            buf_toks.copy_(torch.argmax(logits_2d, dim=-1))

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run_embed()
            for layer in m.model.layers:
                run_pre(layer)
                run_post(layer, staged_cast=True)
            run_head()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        pool = self._graph_pool
        g_embed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_embed, pool=pool):
            run_embed()
        g_pre, g_post = [], []
        for layer in m.model.layers:
            gp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gp, pool=pool):
                run_pre(layer)
            g_pre.append(gp)
            gq = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gq, pool=pool):
                run_post(layer, staged_cast=True)
            g_post.append(gq)
        g_head = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_head, pool=pool):
            run_head()

        self._pinned_refs.append(
            (buf_ids, buf_pos, buf_cos, buf_sin, buf_h, buf_res, buf_q, buf_k, buf_v,
             buf_stage_k, buf_stage_v, buf_qf, buf_obuf, buf_attn_out, buf_toks,
             g_embed, g_pre, g_post, g_head)
        )
        layers = m.model.layers
        ids_cpu = torch.zeros((B, 1), dtype=torch.long, pin_memory=True)
        pos_cpu = torch.zeros((B,), dtype=torch.long, pin_memory=True)

        def forward_batch(
            token_ids: list[int],
            caches: list[RequestExactKV],
            past_lens: list[int],
            use_shadow: bool,
        ) -> list[int]:
            for b in range(B):
                ids_cpu[b, 0] = token_ids[b]
                pos_cpu[b] = past_lens[b]
                caches[b].ensure_capacity(past_lens[b] + 1)
            buf_ids.copy_(ids_cpu, non_blocking=True)
            buf_pos.copy_(pos_cpu, non_blocking=True)
            g_embed.replay()

            eff_shadow = bool(use_shadow and (self.shadow_verified or B == 1))
            new_lens = [p + 1 for p in past_lens]
            for i in range(L):
                sa = layers[i].self_attn
                g_pre[i].replay()
                for b in range(B):
                    cache = caches[b]
                    p_len = past_lens[b]
                    n_len = new_lens[b]
                    k_all, v_all = cache.write_layer(i, p_len, n_len, buf_k[b], buf_v[b])
                    if eff_shadow and cache.use_shadow:
                        cache.attend_decode_staged_f32(
                            i, n_len, buf_stage_k[b], buf_stage_v[b], buf_qf[b], buf_obuf[b : b + 1]
                        )
                    else:
                        ao, _ = sdpa_attention_forward(sa, buf_q[b], k_all, v_all, None, dropout=0.0, scaling=sa.scaling)
                        buf_obuf[b : b + 1].copy_(ao.transpose(1, 2))
                g_post[i].replay()

            for b in range(B):
                caches[b].seq_len = new_lens[b]

            g_head.replay()
            return buf_toks.tolist()

        return forward_batch

    @torch.inference_mode()
    def run_prefill_chunk(
        self,
        token_ids: list[int],
        cache: RequestExactKV,
        past_len: int,
        need_logits: bool,
    ) -> int | None:
        m_len = len(token_ids)
        if self.use_graphs and m_len == 1 and 1 in self._decode_graphs:
            toks = self._decode_graphs[1](token_ids, [cache], [past_len], True)
            return toks[0] if need_logits else None

        ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        if self.use_graphs and m_len == 128 and self._prefill_graph_128 is not None:
            return self._prefill_graph_128(ids_t, cache, past_len, need_logits)

        # Fast zero-copy direct layer loop on RequestExactKV (bit-exact eq_full=True verified on T4)
        if self.is_cuda and self._cos_table is not None and self._sin_table is not None and self.use_graphs:
            from transformers.integrations.sdpa_attention import sdpa_attention_forward
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

            new_len = past_len + m_len
            cache.ensure_capacity(new_len)
            cos = self._cos_table[:, past_len:new_len, :]
            sin = self._sin_table[:, past_len:new_len, :]
            cm = self._get_causal_mask(past_len, m_len) if (m_len > 1 and past_len > 0) else None
            H, H_kv, D = self.num_heads, self.num_kv_heads, self.head_dim
            use_fused = self.fused_verified
            h = self.model.model.embed_tokens(ids_t)
            for i, layer in enumerate(self.model.model.layers):
                res = h
                if use_fused:
                    x_in, _ = fused_rms_norm(h, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
                else:
                    x_in = layer.input_layernorm(h)
                sa = layer.self_attn
                q = sa.q_proj(x_in).view(1, m_len, H, D).transpose(1, 2)
                k = sa.k_proj(x_in).view(1, m_len, H_kv, D).transpose(1, 2)
                v = sa.v_proj(x_in).view(1, m_len, H_kv, D).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_all, v_all = cache.write_layer(i, past_len, new_len, k, v)
                ao, _ = sdpa_attention_forward(sa, q, k_all, v_all, cm, dropout=0.0, scaling=sa.scaling)
                o_out = sa.o_proj(ao.reshape(1, m_len, H * D))
                if use_fused:
                    x_mlp, res2 = fused_rms_norm(
                        o_out,
                        layer.post_attention_layernorm.weight,
                        layer.post_attention_layernorm.variance_epsilon,
                        residual=res,
                    )
                    mlp_h = layer.mlp.down_proj(
                        fused_silu_mul(layer.mlp.gate_proj(x_mlp), layer.mlp.up_proj(x_mlp))
                    )
                    h = res2 + mlp_h
                else:
                    h2 = res + o_out
                    h = h2 + layer.mlp(layer.post_attention_layernorm(h2))
            cache.seq_len = new_len
            if need_logits:
                h_norm = self.model.model.norm(h)
                logits = self.model.lm_head(h_norm)
                return int(torch.argmax(logits[0, -1, :]).item())
            return None

        # Conservative eager fallback (graphs disabled / CPU)
        from transformers import DynamicCache

        dc = DynamicCache()
        if past_len > 0:
            for i in range(self.num_layers):
                dc.update(
                    cache.kv[i, 0, :, :, :past_len, :].contiguous(),
                    cache.kv[i, 1, :, :, :past_len, :].contiguous(),
                    i,
                )
        out = self.model(input_ids=ids_t, past_key_values=dc, use_cache=True, return_dict=True)
        new_len = past_len + m_len
        cache.ensure_capacity(new_len)
        for i in range(self.num_layers):
            k_l = out.past_key_values.layers[i].keys if hasattr(out.past_key_values, "layers") else out.past_key_values.key_cache[i]
            v_l = out.past_key_values.layers[i].values if hasattr(out.past_key_values, "layers") else out.past_key_values.value_cache[i]
            cache.write_layer(i, past_len, new_len, k_l[:, :, past_len:new_len, :], v_l[:, :, past_len:new_len, :])
        cache.seq_len = new_len
        return int(torch.argmax(out.logits[0, -1, :]).item()) if need_logits else None

    @torch.inference_mode()
    def run_decode_batch(
        self,
        token_ids: list[int],
        caches: list[RequestExactKV],
        past_lens: list[int],
        use_shadow: bool = True,
    ) -> list[int]:
        B = len(token_ids)
        if B == 0:
            return []
        if self.use_graphs and B in self._decode_graphs:
            return self._decode_graphs[B](token_ids, caches, past_lens, use_shadow)

        # Conservative per-request exact fallback
        out_toks: list[int] = []
        for b in range(B):
            if self.use_graphs and 1 in self._decode_graphs:
                out_toks.append(self._decode_graphs[1]([token_ids[b]], [caches[b]], [past_lens[b]], use_shadow)[0])
            else:
                t = self.run_prefill_chunk([token_ids[b]], caches[b], past_lens[b], need_logits=True)
                assert t is not None
                out_toks.append(t)
        return out_toks


_S5_RUNNER_CACHE: dict[tuple[int, str, bool, bool, bool], ExactBatchedRunner] = {}


def get_s5_runner(
    model: Any,
    device: torch.device,
    use_graphs: bool = True,
    use_batched_gemv: bool = True,
    use_fused_ops: bool = True,
) -> ExactBatchedRunner:
    key = (id(model), str(device), bool(use_graphs), bool(use_batched_gemv), bool(use_fused_ops))
    runner = _S5_RUNNER_CACHE.get(key)
    if runner is None:
        runner = ExactBatchedRunner(
            model,
            device,
            max_batch=8,
            use_graphs=use_graphs,
            use_batched_gemv=use_batched_gemv,
            use_fused_ops=use_fused_ops,
        )
        _S5_RUNNER_CACHE[key] = runner
    return runner
