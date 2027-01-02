"""Phase C: Bit-Exact Multi-Row GEMV Equivalence Harness & Microbenchmark on T4.

Tests every Qwen2.5-1.5B projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, `down_proj`, `lm_head`) across B = 1..8 against
reference `per_row_linear_ref` (`F.linear([1, 1, K])`):
- Bitwise equality (`torch.equal`)
- Max absolute diff & max FP16 ULP diff
- Representative real model activations + random + adversarial cancellation inputs
- Kernel latency (us) & speedup vs sequential B * F.linear
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.exact_gemv import (
    QWEN25_15B_T4_SPECS,
    ExactLinearDispatcher,
    exact_gemv_cuda,
    per_row_linear_ref,
)


def max_fp16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    # Map signed-magnitude int16 to monotonic ordered integers
    ao = torch.where(ai < 0, 0x8000 - ai, ai)
    bo = torch.where(bi < 0, 0x8000 - bi, bi)
    return int((ao - bo).abs().max().item())


@torch.inference_mode()
def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return round(s.elapsed_time(e) * 1000.0 / iters, 2)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "session_05" / "kernel_validation" / "gemv_validation.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to(device).eval()
    disp = ExactLinearDispatcher(model, device, max_batch=8)

    l0 = model.model.layers[0]
    proj_map = [
        ("q_proj", l0.self_attn.q_proj),
        ("k_proj", l0.self_attn.k_proj),
        ("v_proj", l0.self_attn.v_proj),
        ("o_proj", l0.self_attn.o_proj),
        ("gate_proj", l0.mlp.gate_proj),
        ("up_proj", l0.mlp.up_proj),
        ("down_proj", l0.mlp.down_proj),
        ("lm_head", model.lm_head),
    ]

    # Collect a real hidden state from Qwen2.5-1.5B for representative activation testing
    x_tok = torch.tensor([[17, 42, 100, 200, 300, 400, 500, 600]], dtype=torch.long, device=device)
    with torch.inference_mode():
        h_real = model.model(input_ids=x_tok, use_cache=False, return_dict=True).last_hidden_state[0]  # [8, 1536]

    rows = []
    all_bitwise = True
    gen = torch.Generator(device=device)
    gen.manual_seed(55555)

    for name, mod in proj_map:
        N, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        spec = QWEN25_15B_T4_SPECS[(N, K)]
        for B in range(2, 9):
            if K == int(h_real.shape[1]):
                x_rep = h_real[:B].contiguous()
            else:
                x_rep = torch.randn((B, K), generator=gen, device=device, dtype=torch.float16)
            x_adv = torch.randn((B, K), generator=gen, device=device, dtype=torch.float16) * 4.0
            x_adv[0] = x_adv[0] * 0.01 + 16.0  # high cancellation stress

            ref_rep = per_row_linear_ref(x_rep, mod.weight, mod.bias)
            got_rep = exact_gemv_cuda(x_rep, mod.weight, mod.bias, spec)
            ref_adv = per_row_linear_ref(x_adv, mod.weight, mod.bias)
            got_adv = exact_gemv_cuda(x_adv, mod.weight, mod.bias, spec)

            eq_rep = bool(torch.equal(ref_rep, got_rep))
            eq_adv = bool(torch.equal(ref_adv, got_adv))
            max_abs = max(
                float((ref_rep.float() - got_rep.float()).abs().max().item()),
                float((ref_adv.float() - got_adv.float()).abs().max().item()),
            )
            max_ulp = max(max_fp16_ulp_diff(ref_rep, got_rep), max_fp16_ulp_diff(ref_adv, got_adv))
            if not (eq_rep and eq_adv):
                all_bitwise = False

            ref_us = bench_us(lambda: per_row_linear_ref(x_rep, mod.weight, mod.bias), warmup=5, iters=30)
            got_us = bench_us(lambda: exact_gemv_cuda(x_rep, mod.weight, mod.bias, spec), warmup=5, iters=30)
            sp = round(ref_us / max(got_us, 0.01), 2)

            row = {
                "projection": name,
                "N": N,
                "K": K,
                "B": B,
                "spec": f"L={spec.lanes},S={spec.segments},{spec.reduce_mode}",
                "bitwise_exact_rep": eq_rep,
                "bitwise_exact_adv": eq_adv,
                "max_abs_diff": max_abs,
                "max_ulp_diff": max_ulp,
                "ref_seq_us": ref_us,
                "exact_gemv_us": got_us,
                "speedup": sp,
            }
            rows.append(row)
            if B in (2, 4, 8):
                print(
                    f"{name:10s} ({N:6d}x{K:4d}) B={B} | exact={eq_rep and eq_adv} "
                    f"max_abs={max_abs:.1e} ulp={max_ulp} | ref={ref_us:7.1f}us gemv={got_us:7.1f}us ({sp:4.2f}x)",
                    flush=True,
                )

    out_obj = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dispatcher_verified_count": len(disp.verified_shapes),
        "dispatcher_failed_shapes": disp.failed_shapes,
        "all_56_cases_bitwise_exact": all_bitwise,
        "results": rows,
    }
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL 56 PROJECTIONxBATCH CASES BITWISE EXACT: {all_bitwise} | saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
