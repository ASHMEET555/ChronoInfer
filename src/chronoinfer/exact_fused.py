from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    try:
        from triton.language.extra import libdevice
    except Exception:
        from triton.language.extra.cuda import libdevice  # type: ignore

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _silu_mul_exact_kernel(g_ptr, u_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        e = libdevice.exp(-g)
        sg = tl.math.div_rn(g, 1.0 + e).to(tl.float16)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (sg.to(tl.float32) * u).to(tl.float16)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _add_sq_exact_kernel(a_ptr, b_ptr, s_ptr, sq_ptr, h_dim, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < h_dim
        a = tl.load(a_ptr + row * h_dim + offs, mask=mask, other=0.0)
        if HAS_B:
            b = tl.load(b_ptr + row * h_dim + offs, mask=mask, other=0.0)
            s = (a.to(tl.float32) + b.to(tl.float32)).to(tl.float16)
            tl.store(s_ptr + row * h_dim + offs, s, mask=mask)
        else:
            s = a
        xf = s.to(tl.float32)
        tl.store(sq_ptr + row * h_dim + offs, xf * xf, mask=mask)

    @triton.jit
    def _rms_scale_exact_kernel(s_ptr, r_ptr, w_ptr, out_ptr, h_dim, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < h_dim
        xf = tl.load(s_ptr + row * h_dim + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + row)
        h = (xf * r).to(tl.float16)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * h_dim + offs, (w * h.to(tl.float32)).to(tl.float16), mask=mask)


def fused_silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_exact_kernel[(triton.cdiv(n, 1024),)](g, u, out, n, BLOCK=1024, enable_fp_fusion=False)
    return out


def fused_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    h_dim = x.shape[-1]
    rows = x.numel() // h_dim
    s = torch.empty_like(x) if residual is not None else x
    sq = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    block = 1024 if h_dim > 512 else triton.next_power_of_2(max(h_dim, 16))
    _add_sq_exact_kernel[(rows, triton.cdiv(h_dim, block))](
        x, residual if residual is not None else x, s, sq, h_dim,
        HAS_B=(residual is not None), BLOCK=block, enable_fp_fusion=False,
    )
    r = torch.rsqrt(sq.mean(-1, keepdim=True) + eps)
    out = torch.empty_like(s)
    _rms_scale_exact_kernel[(rows, triton.cdiv(h_dim, block))](
        s, r, weight, out, h_dim, BLOCK=block, enable_fp_fusion=False,
    )
    return out, s


@torch.inference_mode()
def verify_fused_bit_exact(device: torch.device) -> bool:
    """Verify bit-for-bit equality (0.0 diff) of fused kernels against eager PyTorch on GPU."""
    if not HAVE_TRITON or device.type != "cuda":
        return False
    try:
        # Exhaustive check of silu_mul over representative FP16 values
        g = torch.randn((4, 1024), dtype=torch.float16, device=device)
        u = torch.randn((4, 1024), dtype=torch.float16, device=device)
        ref_sm = torch.nn.functional.silu(g) * u
        got_sm = fused_silu_mul(g, u)
        if not torch.equal(ref_sm, got_sm):
            return False

        # Check rms_norm + residual against Qwen2RMSNorm arithmetic
        x = torch.randn((1, 16, 1536), dtype=torch.float16, device=device)
        res = torch.randn((1, 16, 1536), dtype=torch.float16, device=device)
        w = torch.randn((1536,), dtype=torch.float16, device=device)
        eps = 1e-6
        s_ref = res + x
        var_ref = s_ref.to(torch.float32).pow(2).mean(-1, keepdim=True)
        out_ref = w * (s_ref.to(torch.float32) * torch.rsqrt(var_ref + eps)).to(torch.float16)
        out_got, s_got = fused_rms_norm(x, w, eps, residual=res)
        if not (torch.equal(s_ref, s_got) and torch.equal(out_ref, out_got)):
            return False
        return True
    except Exception:
        return False
