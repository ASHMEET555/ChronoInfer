"""Phase 3: Comprehensive Numerical Verification of ExactTwoClockEngine on T4.

Audits:
1. Piecewise CUDA graphs + Triton fused ops (`fused_rms_norm`, `fused_silu_mul`) +
   preallocated KV (`RequestExactKV`) + FP32 decode shadow (`attend_decode_f32`)
   across 10 prompt lengths (1, 16, 127, 128, 129, 255, 256, 384, 512, 768),
   including 128-token chunk boundaries and decode lengths up to 64 tokens.
2. Compares generated token IDs, final-step logits (`max_abs_logit_diff`), and
   all 28 layers' K/V cache tensors (`max_k_diff`, `max_v_diff`) against
   unmodified eager `Qwen2ForCausalLM`.
3. Prefix-cache reuse lifecycle (128-aligned prefix hit + subsequent 64-token decode).
4. Conservative fallback verification (`use_graphs=False`, `use_fused_ops=False`,
   `use_float32_shadow=False`, `use_prealloc_kv=False`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.exact_engine import ExactConfig, ExactTwoClockEngine, get_exact_runner
from chronoinfer.exact_kv import RequestExactKV


@torch.inference_mode()
def audit_prompt_length(model: Qwen2ForCausalLM, runner, prompt_len: int, decode_steps: int, device: str) -> dict:
    seq = [17 + ((i * 31 + prompt_len) % 50000) for i in range(prompt_len)]

    # 1. Unmodified eager reference (128-token prefill chunks + 1-token decode)
    past = None
    for s in range(0, len(seq), 128):
        x = torch.tensor([seq[s : s + 128]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
    ref_toks = [int(torch.argmax(out.logits[0, -1, :]).item())]
    ref_last_logits = out.logits[0, -1, :].clone()
    for _ in range(decode_steps - 1):
        x = torch.tensor([[ref_toks[-1]]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        ref_toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))
        ref_last_logits = out.logits[0, -1, :].clone()

    # 2. PiecewiseExactRunner + RequestExactKV + FP32 decode shadow + Triton fused ops
    kv = RequestExactKV(
        runner.num_layers,
        runner.num_heads,
        runner.num_kv_heads,
        runner.head_dim,
        cap=prompt_len + decode_steps,
        device=torch.device(device),
        dtype=runner.dtype,
        scaling=runner.scaling,
        use_shadow=runner.shadow_verified,
    )
    cand_toks = []
    pos = 0
    for s in range(0, len(seq), 128):
        chunk = seq[s : s + 128]
        will_finish = (s + len(chunk)) == len(seq)
        t = runner.run_forward_m(chunk, kv, pos, need_logits=will_finish, use_tail_graphs=False, use_shadow=True)
        pos += len(chunk)
        if will_finish:
            assert t is not None
            cand_toks.append(int(t))
    for _ in range(decode_steps - 1):
        t = runner.run_forward_m([cand_toks[-1]], kv, pos, need_logits=True, use_tail_graphs=False, use_shadow=True)
        pos += 1
        assert t is not None
        cand_toks.append(int(t))

    # Compare all 28 layers' K and V tensors
    max_k_diff = 0.0
    max_v_diff = 0.0
    final_len = prompt_len + decode_steps - 1
    for l_idx in range(runner.num_layers):
        rk = past.layers[l_idx].keys if hasattr(past, "layers") else past.key_cache[l_idx]
        rv = past.layers[l_idx].values if hasattr(past, "layers") else past.value_cache[l_idx]
        ck = kv.kv[l_idx, 0, :, :, :final_len, :]
        cv = kv.kv[l_idx, 1, :, :, :final_len, :]
        max_k_diff = max(max_k_diff, float((rk - ck).abs().max().item()))
        max_v_diff = max(max_v_diff, float((rv - cv).abs().max().item()))

    # Compare final-step logits via single-step eager vs runner's captured buf_logits when M=1 ran last
    # (decode_steps >= 2 guarantees last step was M=1 graph)
    max_logit_diff = 0.0
    if decode_steps >= 2 and runner._pinned_refs:
        # First entry in _pinned_refs is M=1 capture, index 9 is buf_logits
        buf_logits_m1 = runner._pinned_refs[0][9][0, 0, :]
        max_logit_diff = float((ref_last_logits - buf_logits_m1).abs().max().item())

    kv.release()
    return {
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "final_kv_len": final_len,
        "tokens_exact": cand_toks == ref_toks,
        "max_k_diff": max_k_diff,
        "max_v_diff": max_v_diff,
        "max_final_logit_diff": max_logit_diff,
    }


@torch.inference_mode()
def audit_prefix_lifecycle(model: Qwen2ForCausalLM, device: str) -> dict:
    """Verify 128-aligned prefix cache snapshot/restore + 64-token decode exactness."""
    shared = [42 + (i * 19 % 40000) for i in range(256)]
    p1 = shared + [101, 102, 103, 104, 105]
    p2 = shared + [201, 202, 203, 204, 205, 206, 207]

    def oracle(prompt: list[int], budget: int) -> list[int]:
        past = None
        for s in range(0, len(prompt), 128):
            x = torch.tensor([prompt[s : s + 128]], dtype=torch.long, device=device)
            out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
        toks = [int(torch.argmax(out.logits[0, -1, :]).item())]
        for _ in range(budget - 1):
            x = torch.tensor([[toks[-1]]], dtype=torch.long, device=device)
            out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values
            toks.append(int(torch.argmax(out.logits[0, -1, :]).item()))
        return toks

    orc1 = oracle(p1, 64)
    orc2 = oracle(p2, 64)

    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)
    eng = ExactTwoClockEngine(ctx, config=ExactConfig(use_prefix_cache=True))
    out: dict[str, list[int]] = {"r1": [], "r2": []}
    eng.step([{"request_id": "r1", "prompt_ids": p1, "output_tokens": 64}], lambda rid, t: out[rid].append(t))
    while len(out["r1"]) < 64:
        eng.step([], lambda rid, t: out[rid].append(t))
    eng.step([{"request_id": "r2", "prompt_ids": p2, "output_tokens": 64}], lambda rid, t: out[rid].append(t))
    while len(out["r2"]) < 64:
        eng.step([], lambda rid, t: out[rid].append(t))
    st = eng.stats()
    return {
        "r1_exact_64": out["r1"] == orc1,
        "r2_exact_64_after_prefix_hit": out["r2"] == orc2,
        "prefix_hits": st["prefix_hits"],
        "prefix_hit_tokens": st["prefix_hit_tokens"],
    }


@torch.inference_mode()
def audit_fallbacks(model: Qwen2ForCausalLM, device: str) -> list[dict]:
    """Verify conservative fallback configs all produce 100% exact outputs."""
    prompt = [73 + (i * 11 % 30000) for i in range(140)]
    past = None
    for s in range(0, len(prompt), 128):
        x = torch.tensor([prompt[s : s + 128]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
    orc = [int(torch.argmax(out.logits[0, -1, :]).item())]
    for _ in range(15):
        x = torch.tensor([[orc[-1]]], dtype=torch.long, device=device)
        out = model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        orc.append(int(torch.argmax(out.logits[0, -1, :]).item()))

    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)
    configs = [
        ("all_enabled", ExactConfig()),
        ("no_fused_ops", ExactConfig(use_fused_ops=False)),
        ("no_float32_shadow", ExactConfig(use_float32_shadow=False)),
        ("no_prealloc_kv", ExactConfig(use_prealloc_kv=False)),
        ("no_graphs_eager_fallback", ExactConfig(use_graphs=False)),
    ]
    res = []
    for name, cfg in configs:
        eng = ExactTwoClockEngine(ctx, config=cfg)
        got: list[int] = []
        eng.step([{"request_id": "fb", "prompt_ids": prompt, "output_tokens": 16}], lambda _r, t: got.append(t))
        while len(got) < 16:
            eng.step([], lambda _r, t: got.append(t))
        res.append({"config": name, "exact": got == orc, "stats": eng.stats()})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "session_04_validation" / "numerical_audit.json")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    runner = get_exact_runner(model, torch.device(device), use_fused_ops=True)

    prompt_cases = [
        (1, 8), (16, 8), (127, 8), (128, 16), (129, 16),
        (255, 16), (256, 32), (384, 32), (512, 32), (768, 64),
    ]
    length_rows = []
    for plen, dsteps in prompt_cases:
        row = audit_prompt_length(model, runner, plen, dsteps, device)
        length_rows.append(row)
        print(
            f"plen={plen:3d} dec={dsteps:2d} | exact={row['tokens_exact']} "
            f"max_K={row['max_k_diff']:.1e} max_V={row['max_v_diff']:.1e} max_logit={row['max_final_logit_diff']:.1e}",
            flush=True,
        )

    prefix_res = audit_prefix_lifecycle(model, device)
    print("PREFIX_LIFECYCLE:", prefix_res, flush=True)

    fallback_res = audit_fallbacks(model, device)
    for r in fallback_res:
        print(f"FALLBACK {r['config']:26s}: exact={r['exact']} stats={r['stats']}", flush=True)

    out_obj = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "runner_startup": {
            "use_graphs": runner.use_graphs,
            "shadow_verified": runner.shadow_verified,
            "fused_verified": runner.fused_verified,
        },
        "prompt_length_audit": length_rows,
        "all_lengths_exact": all(r["tokens_exact"] for r in length_rows),
        "max_k_diff_overall": max(r["max_k_diff"] for r in length_rows),
        "max_v_diff_overall": max(r["max_v_diff"] for r in length_rows),
        "max_logit_diff_overall": max(r["max_final_logit_diff"] for r in length_rows),
        "prefix_lifecycle": prefix_res,
        "fallback_audit": fallback_res,
    }
    args.out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
