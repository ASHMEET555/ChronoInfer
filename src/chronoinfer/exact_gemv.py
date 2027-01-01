"""ChronoInfer Independent Bit-Exact Multi-Row FP16 GEMV Kernel (NVRTC CUDA).

Computes Y[B, N] = X[B, K] @ W[N, K]^T (+ bias[N]) for B in 1..8 active decode
requests in a single kernel launch while reading each FP16 weight matrix ONCE
across all B rows via vectorized loads (uint4/uint2/uint).

Every output row b reproduces NVIDIA T4 (sm_75) cuBLAS M=1 FP16 GEMV arithmetic:
  - Interleaved lane assignment: lane l in [0, L) accumulates indices k = j*L + l.
  - Optional K-dimension segmentation into S contiguous segments (summed in order).
  - Exact FP16*FP16 -> FP32 multiply-add via `fmaf(h2f(x), h2f(w), acc)`.
  - Family-specific lane reduction: sequential left-fold (`seq`) or pairwise
    halving (`half`, stride L/2 -> 1), followed by FP32 bias add and single
    round-to-nearest-even `cvt.rn.f16.f32`.

All projection shapes are verified bit-for-bit (`torch.equal`) against PyTorch
`F.linear` on startup; any unverified shape falls back conservatively to
per-row `F.linear`.

Attribution: The T4 cuBLAS M=1 interleaved-lane / K-segment reduction taxonomy
and NVRTC PTX compilation strategy were informed by studying Reference C
(`AdityaRanjanSinha/Algorithmic-Inference-LLM-Theory-Track @ e97d88c`,
`dotc/gemv_cuda.py`, `dotc/gemv_params.json`), independently implemented and
validated for ChronoInfer.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GemvReductionSpec:
    """Exact T4 cuBLAS M=1 FP16 reduction-order specification."""

    lanes: int          # Number of interleaved lanes L (power of 2, <= 32)
    segments: int       # Number of K-segments S (>= 1)
    reduce_mode: str    # "seq" (left fold) or "half" (pairwise halving)


@dataclass(frozen=True)
class GemvLaunchConfig:
    """CUDA thread/vector launch geometry for a given (N, K, B)."""

    vec_lanes: int      # Consecutive lanes owned per thread G in {1, 2, 4, 8}
    threads: int        # Threads per CTA (multiple of 32)
    unroll: int         # K-steps prefetched per inner loop iteration


# Empirically recovered T4 (sm_75, CUDA 12.6, PyTorch 2.12.0+cu126) cuBLAS M=1
# reduction specifications for Qwen2.5-1.5B FP16 projections.
# Every entry is verified bit-for-bit on T4 before being enabled.
QWEN25_15B_T4_SPECS: dict[tuple[int, int], GemvReductionSpec] = {
    (1536, 1536): GemvReductionSpec(lanes=16, segments=3, reduce_mode="seq"),    # q_proj, o_proj
    (256, 1536): GemvReductionSpec(lanes=32, segments=1, reduce_mode="half"),    # k_proj, v_proj
    (8960, 1536): GemvReductionSpec(lanes=16, segments=3, reduce_mode="seq"),    # gate_proj, up_proj
    (1536, 8960): GemvReductionSpec(lanes=32, segments=1, reduce_mode="half"),   # down_proj
    (151936, 1536): GemvReductionSpec(lanes=8, segments=1, reduce_mode="half"),  # lm_head
}

# Default T4 launch geometries keyed by (N, K, B); falls back to heuristic if absent.
DEFAULT_T4_LAUNCH: dict[tuple[int, int, int], GemvLaunchConfig] = {
    # q_proj / o_proj (1536, 1536)
    (1536, 1536, 2): GemvLaunchConfig(4, 32, 8),
    (1536, 1536, 3): GemvLaunchConfig(4, 32, 8),
    (1536, 1536, 4): GemvLaunchConfig(2, 32, 8),
    (1536, 1536, 5): GemvLaunchConfig(2, 32, 8),
    (1536, 1536, 6): GemvLaunchConfig(2, 32, 8),
    (1536, 1536, 7): GemvLaunchConfig(2, 32, 8),
    (1536, 1536, 8): GemvLaunchConfig(2, 32, 8),
    # k_proj / v_proj (256, 1536)
    (256, 1536, 2): GemvLaunchConfig(2, 64, 8),
    (256, 1536, 3): GemvLaunchConfig(2, 64, 8),
    (256, 1536, 4): GemvLaunchConfig(2, 32, 8),
    (256, 1536, 5): GemvLaunchConfig(2, 32, 8),
    (256, 1536, 6): GemvLaunchConfig(2, 32, 8),
    (256, 1536, 7): GemvLaunchConfig(2, 32, 8),
    (256, 1536, 8): GemvLaunchConfig(2, 32, 8),
    # gate_proj / up_proj (8960, 1536)
    (8960, 1536, 2): GemvLaunchConfig(2, 32, 8),
    (8960, 1536, 3): GemvLaunchConfig(2, 32, 8),
    (8960, 1536, 4): GemvLaunchConfig(2, 32, 8),
    (8960, 1536, 5): GemvLaunchConfig(4, 32, 4),
    (8960, 1536, 6): GemvLaunchConfig(4, 32, 8),
    (8960, 1536, 7): GemvLaunchConfig(2, 32, 8),
    (8960, 1536, 8): GemvLaunchConfig(2, 32, 8),
    # down_proj (1536, 8960)
    (1536, 8960, 2): GemvLaunchConfig(4, 64, 4),
    (1536, 8960, 3): GemvLaunchConfig(4, 64, 4),
    (1536, 8960, 4): GemvLaunchConfig(4, 64, 4),
    (1536, 8960, 5): GemvLaunchConfig(4, 32, 4),
    (1536, 8960, 6): GemvLaunchConfig(4, 32, 4),
    (1536, 8960, 7): GemvLaunchConfig(4, 32, 4),
    (1536, 8960, 8): GemvLaunchConfig(4, 32, 4),
    # lm_head (151936, 1536)
    (151936, 1536, 2): GemvLaunchConfig(4, 64, 8),
    (151936, 1536, 3): GemvLaunchConfig(4, 64, 8),
    (151936, 1536, 4): GemvLaunchConfig(4, 64, 8),
    (151936, 1536, 5): GemvLaunchConfig(2, 64, 8),
    (151936, 1536, 6): GemvLaunchConfig(2, 64, 8),
    (151936, 1536, 7): GemvLaunchConfig(2, 64, 8),
    (151936, 1536, 8): GemvLaunchConfig(2, 64, 8),
}


_CUDA_GEMV_SRC = r"""
typedef unsigned short ci_u16;

__device__ __forceinline__ float ci_h2f(ci_u16 bits) {
  float out;
  asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
  return out;
}

__device__ __forceinline__ ci_u16 ci_f2h(float val) {
  ci_u16 bits;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(val));
  return bits;
}

__device__ __forceinline__ void ci_load_vec(ci_u16* dst, const ci_u16* __restrict__ ptr) {
#if CI_G == 8
  uint4 v = *reinterpret_cast<const uint4*>(ptr);
  unsigned int raw[4] = {v.x, v.y, v.z, v.w};
#elif CI_G == 4
  uint2 v = *reinterpret_cast<const uint2*>(ptr);
  unsigned int raw[2] = {v.x, v.y};
#elif CI_G == 2
  unsigned int raw[1] = {*reinterpret_cast<const unsigned int*>(ptr)};
#endif
#if CI_G == 1
  dst[0] = ptr[0];
#else
  #pragma unroll
  for (int i = 0; i < CI_G / 2; ++i) {
    dst[2 * i] = static_cast<ci_u16>(raw[i] & 0xffffu);
    dst[2 * i + 1] = static_cast<ci_u16>(raw[i] >> 16);
  }
#endif
}

#define CI_TPR   (CI_LANES / CI_G)
#define CI_RB    (CI_NT / CI_TPR)
#define CI_PITCH (CI_LANES + 1)

extern "C" __global__ void __launch_bounds__(CI_NT)
chronoinfer_exact_gemv(
    const ci_u16* __restrict__ X,
    const ci_u16* __restrict__ W,
    const ci_u16* __restrict__ bias,
    ci_u16* __restrict__ Y,
    int N,
    int K,
    int has_bias
) {
  extern __shared__ float smem[];

  const int tid = threadIdx.x;
  const int row_local = tid / CI_TPR;
  const int lane_grp = tid % CI_TPR;
  const int row_idx = blockIdx.x * CI_RB + row_local;

  float total_sum[CI_B][CI_G];
  #pragma unroll
  for (int b = 0; b < CI_B; ++b) {
    #pragma unroll
    for (int g = 0; g < CI_G; ++g) {
      total_sum[b][g] = 0.0f;
    }
  }

  if (row_idx < N) {
    const int steps_total = K / CI_LANES;
    const int steps_per_seg = steps_total / CI_SEGS;
    const ci_u16* w_base = W + static_cast<size_t>(row_idx) * K + lane_grp * CI_G;
    const ci_u16* x_base = X + lane_grp * CI_G;

    for (int seg = 0; seg < CI_SEGS; ++seg) {
      float seg_acc[CI_B][CI_G];
      #pragma unroll
      for (int b = 0; b < CI_B; ++b) {
        #pragma unroll
        for (int g = 0; g < CI_G; ++g) {
          seg_acc[b][g] = 0.0f;
        }
      }

      const int j_end = (seg + 1) * steps_per_seg;
      int j = seg * steps_per_seg;

      for (; j + CI_UNR <= j_end; j += CI_UNR) {
        ci_u16 w_tile[CI_UNR][CI_G];
        #pragma unroll
        for (int u = 0; u < CI_UNR; ++u) {
          ci_load_vec(w_tile[u], w_base + static_cast<size_t>(j + u) * CI_LANES);
        }
        #pragma unroll
        for (int u = 0; u < CI_UNR; ++u) {
          const size_t x_off = static_cast<size_t>(j + u) * CI_LANES;
          #pragma unroll
          for (int b = 0; b < CI_B; ++b) {
            ci_u16 x_tile[CI_G];
            ci_load_vec(x_tile, x_base + static_cast<size_t>(b) * K + x_off);
            #pragma unroll
            for (int g = 0; g < CI_G; ++g) {
              seg_acc[b][g] = fmaf(ci_h2f(x_tile[g]), ci_h2f(w_tile[u][g]), seg_acc[b][g]);
            }
          }
        }
      }

      for (; j < j_end; ++j) {
        ci_u16 w_tile[CI_G];
        const size_t off = static_cast<size_t>(j) * CI_LANES;
        ci_load_vec(w_tile, w_base + off);
        #pragma unroll
        for (int b = 0; b < CI_B; ++b) {
          ci_u16 x_tile[CI_G];
          ci_load_vec(x_tile, x_base + static_cast<size_t>(b) * K + off);
          #pragma unroll
          for (int g = 0; g < CI_G; ++g) {
            seg_acc[b][g] = fmaf(ci_h2f(x_tile[g]), ci_h2f(w_tile[g]), seg_acc[b][g]);
          }
        }
      }

      #pragma unroll
      for (int b = 0; b < CI_B; ++b) {
        #pragma unroll
        for (int g = 0; g < CI_G; ++g) {
          total_sum[b][g] = (CI_SEGS == 1) ? seg_acc[b][g] : (total_sum[b][g] + seg_acc[b][g]);
        }
      }
    }
  }

  #pragma unroll
  for (int b = 0; b < CI_B; ++b) {
    #pragma unroll
    for (int g = 0; g < CI_G; ++g) {
      smem[(row_local * CI_B + b) * CI_PITCH + lane_grp * CI_G + g] = total_sum[b][g];
    }
  }
  __syncthreads();

  for (int idx = tid; idx < CI_RB * CI_B; idx += CI_NT) {
    const int rl = idx / CI_B;
    const int b = idx % CI_B;
    const int n = blockIdx.x * CI_RB + rl;
    if (n >= N) continue;

    const float* lane_vals = smem + idx * CI_PITCH;
    float res;
#if CI_LRED == 0
    res = 0.0f;
    #pragma unroll
    for (int l = 0; l < CI_LANES; ++l) {
      res = res + lane_vals[l];
    }
#else
    float buf[CI_LANES];
    #pragma unroll
    for (int l = 0; l < CI_LANES; ++l) {
      buf[l] = lane_vals[l];
    }
    #define CI_HALVE(stride) \
      if (CI_LANES >= 2 * (stride)) { \
        _Pragma("unroll") \
        for (int l = 0; l < (stride); ++l) { buf[l] = buf[l] + buf[l + (stride)]; } \
      }
    CI_HALVE(16)
    CI_HALVE(8)
    CI_HALVE(4)
    CI_HALVE(2)
    CI_HALVE(1)
    #undef CI_HALVE
    res = buf[0];
#endif
    if (has_bias) {
      res = res + ci_h2f(bias[n]);
    }
    Y[static_cast<size_t>(b) * N + n] = ci_f2h(res);
  }
}
"""


_COMPILED_KERNELS: dict[tuple[int, int, int, int, int, int, int], Any] = {}


def nvrtc_available() -> bool:
    if not torch.cuda.is_available():
        return False
    from torch.cuda import _utils as cu

    return hasattr(cu, "_cuda_load_module") and hasattr(cu, "_get_gpu_rtc_library")


def _smem_bytes(spec: GemvReductionSpec, B: int, cfg: GemvLaunchConfig) -> int:
    rows_per_block = cfg.threads // (spec.lanes // cfg.vec_lanes)
    return rows_per_block * B * (spec.lanes + 1) * 4


def _compile_cubin(src: str, arch_sm: str) -> bytes:
    from torch.cuda import _utils as cu

    lib = cu._get_gpu_rtc_library()
    opts = [f"--gpu-architecture=sm_{arch_sm}", "-std=c++17", "-default-device"]
    c_opts = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    prog = ctypes.c_void_p()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"chronoinfer_exact_gemv.cu", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed (rc={rc})")
    try:
        res = lib.nvrtcCompileProgram(prog, len(opts), c_opts)
        log_sz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(log_sz.value)
        lib.nvrtcGetProgramLog(prog, log_buf)
        if res != 0:
            raise RuntimeError(f"NVRTC compile failed:\n{log_buf.value.decode(errors='replace')}")
        cubin_sz = ctypes.c_size_t()
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
        cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
        if lib.nvrtcGetCUBIN(prog, cubin_buf) != 0:
            raise RuntimeError("nvrtcGetCUBIN failed")
        return cubin_buf.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _get_kernel(spec: GemvReductionSpec, B: int, cfg: GemvLaunchConfig) -> Any:
    lred = 0 if spec.reduce_mode == "seq" else 1
    key = (spec.lanes, spec.segments, lred, B, cfg.vec_lanes, cfg.threads, cfg.unroll)
    fn = _COMPILED_KERNELS.get(key)
    if fn is None:
        from torch.cuda import _utils as cu

        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        header = (
            f"#define CI_LANES {spec.lanes}\n"
            f"#define CI_SEGS {spec.segments}\n"
            f"#define CI_LRED {lred}\n"
            f"#define CI_B {B}\n"
            f"#define CI_G {cfg.vec_lanes}\n"
            f"#define CI_NT {cfg.threads}\n"
            f"#define CI_UNR {cfg.unroll}\n"
        )
        cubin = _compile_cubin(header + _CUDA_GEMV_SRC, f"{props.major}{props.minor}")
        fn = cu._cuda_load_module(cubin, ["chronoinfer_exact_gemv"])["chronoinfer_exact_gemv"]
        _COMPILED_KERNELS[key] = fn
    return fn


def select_launch_config(spec: GemvReductionSpec, N: int, K: int, B: int) -> GemvLaunchConfig:
    cfg = DEFAULT_T4_LAUNCH.get((N, K, B))
    if cfg is not None and _smem_bytes(spec, B, cfg) <= 48 * 1024:
        return cfg
    # Safe fallback heuristic for any other valid shape
    g = min(4, spec.lanes)
    while g > 1 and (spec.lanes % g != 0 or B * g > 32):
        g //= 2
    nt = 32 if N < 32768 else 64
    while nt > 32 and _smem_bytes(spec, B, GemvLaunchConfig(g, nt, 4)) > 48 * 1024:
        nt //= 2
    return GemvLaunchConfig(vec_lanes=g, threads=nt, unroll=4)


def per_row_linear_ref(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Reference-exact B separate F.linear([1, 1, K]) products."""
    B = x.shape[0]
    return torch.cat(
        [F.linear(x[b : b + 1].unsqueeze(0), weight, bias).squeeze(0) for b in range(B)],
        dim=0,
    )


def exact_gemv_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    spec: GemvReductionSpec,
    cfg: GemvLaunchConfig | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run exact multi-row FP16 GEMV for x [B, K], weight [N, K] -> [B, N]."""
    B, K = x.shape
    N = weight.shape[0]
    if cfg is None:
        cfg = select_launch_config(spec, N, K, B)
    assert x.is_contiguous() and weight.is_contiguous()
    assert x.dtype == torch.float16 and weight.dtype == torch.float16
    assert K % (spec.lanes * spec.segments) == 0
    if out is None:
        out = torch.empty((B, N), dtype=torch.float16, device=x.device)
    fn = _get_kernel(spec, B, cfg)
    rows_per_block = cfg.threads // (spec.lanes // cfg.vec_lanes)
    grid_x = (N + rows_per_block - 1) // rows_per_block
    fn(
        grid=(grid_x, 1, 1),
        block=(cfg.threads, 1, 1),
        args=[x, weight, bias if bias is not None else weight, out, N, K, int(bias is not None)],
        shared_mem=_smem_bytes(spec, B, cfg),
    )
    return out


class ExactLinearDispatcher:
    """Startup-verified bit-exact multi-row linear dispatcher for B=1..8.

    For every (N, K) projection shape in the model, verifies bitwise equality
    (`torch.equal`) against `per_row_linear_ref` across random and adversarial
    FP16 activations before enabling the custom NVRTC GEMV kernel. Any unverified
    shape or B=1 falls back to native `F.linear` / `per_row_linear_ref`.
    """

    def __init__(self, model: Any, device: torch.device, max_batch: int = 8) -> None:
        self.device = device
        self.max_batch = max_batch
        self.verified_shapes: dict[tuple[int, int], GemvReductionSpec] = {}
        self.failed_shapes: list[tuple[int, int]] = []
        self.enabled = False
        if device.type == "cuda" and nvrtc_available():
            self._verify_model_projections(model)
            self.enabled = len(self.verified_shapes) > 0

    @torch.inference_mode()
    def _verify_model_projections(self, model: Any) -> None:
        layers = getattr(getattr(model, "model", model), "layers", None)
        if not layers:
            return
        l0 = layers[0]
        mods = [
            l0.self_attn.q_proj,
            l0.self_attn.k_proj,
            l0.self_attn.v_proj,
            l0.self_attn.o_proj,
            l0.mlp.gate_proj,
            l0.mlp.up_proj,
            l0.mlp.down_proj,
        ]
        if hasattr(model, "lm_head"):
            mods.append(model.lm_head)

        seen: set[tuple[int, int]] = set()
        gen = torch.Generator(device=self.device)
        gen.manual_seed(202605)
        for mod in mods:
            w = mod.weight
            b = mod.bias
            if w.dtype != torch.float16:
                continue
            shape = (int(w.shape[0]), int(w.shape[1]))
            if shape in seen:
                continue
            seen.add(shape)
            spec = QWEN25_15B_T4_SPECS.get(shape)
            if spec is None:
                self.failed_shapes.append(shape)
                continue
            # Test B=2 and B=max_batch with normal + adversarial high-cancellation inputs
            ok = True
            for test_b in (2, min(4, self.max_batch), self.max_batch):
                if test_b < 2:
                    continue
                x = torch.randn((test_b, shape[1]), generator=gen, device=self.device, dtype=torch.float16)
                # Inject adversarial dynamic range on row 1 to expose any rounding-order mismatch
                x[1] = x[1] * 8.0 + 0.125
                try:
                    ref = per_row_linear_ref(x, w, b)
                    got = exact_gemv_cuda(x, w, b, spec)
                    if not torch.equal(ref, got):
                        ok = False
                        break
                except Exception:
                    ok = False
                    break
            if ok:
                self.verified_shapes[shape] = spec
            else:
                self.failed_shapes.append(shape)

    def linear(self, x: torch.Tensor, mod: torch.nn.Linear) -> torch.Tensor:
        B = int(x.shape[0])
        if B == 1:
            return F.linear(x.unsqueeze(0), mod.weight, mod.bias).squeeze(0)
        shape = (int(mod.weight.shape[0]), int(mod.weight.shape[1]))
        spec = self.verified_shapes.get(shape) if self.enabled else None
        if spec is not None and x.dtype == torch.float16 and x.is_cuda:
            return exact_gemv_cuda(x.contiguous(), mod.weight, mod.bias, spec)
        return per_row_linear_ref(x, mod.weight, mod.bias)
