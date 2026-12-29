"""Held-out stress suite testing official envelope edge cases on T4."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION
from submission import make_engine


def build_stress_traces(tokenizer, seed: int = 2026) -> dict[str, tuple[bool, list[dict]]]:
    rng = random.Random(seed)
    manifest = json.loads(PUBLIC_DATA.read_text(encoding="utf-8"))
    base_texts = [
        manifest["common"] + "\n".join(manifest["records"]),
        "In distributed systems, consensus protocols ensure fault tolerance across replicas. " * 40,
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n" * 60,
        "The quick brown fox jumps over the lazy dog. 0123456789 " * 50,
    ]
    pools = [tokenizer.encode(t, add_special_tokens=False) for t in base_texts]

    def sample_prompt(pool_idx: int, length: int, offset: int = 0) -> list[int]:
        p = pools[pool_idx % len(pools)]
        rotated = p[offset % len(p) :] + p[: offset % len(p)]
        return (rotated * ((length + len(rotated) - 1) // len(rotated)))[:length]

    traces: dict[str, tuple[bool, list[dict]]] = {}

    # 1. Edge lengths & non-aligned prompts (1, 2, 15, 16, 17, 127, 129, 768) + mixed output budgets (1..64)
    edge_lens = [1, 2, 15, 16, 17, 127, 128, 129, 255, 513, 768, 63]
    edge_outs = [1, 2, 8, 16, 24, 64, 1, 12, 32, 48, 16, 64]
    traces["edge_lengths_burst"] = (
        False,
        [
            {
                "request_id": f"edge-{i}",
                "arrival_ms": float((i // 3) * 45),
                "prompt_ids": sample_prompt(i, edge_lens[i], offset=i * 13),
                "output_tokens": edge_outs[i],
                "steady": False,
            }
            for i in range(len(edge_lens))
        ],
    )

    # 2. Max queue depth (24 requests, > 8 active) with mixed short & long prompts, irregular arrivals
    traces["max_queue_24_burst"] = (
        False,
        [
            {
                "request_id": f"q24-{i}",
                "arrival_ms": float(rng.choice([0, 0, 20, 50, 110, 250, 400])),
                "prompt_ids": sample_prompt(rng.randint(0, 3), rng.choice([32, 95, 128, 256, 512, 768]), offset=rng.randint(0, 200)),
                "output_tokens": rng.choice([4, 12, 24, 32]),
                "steady": False,
            }
            for i in range(24)
        ],
    )

    # 3. Shared prefix + identical prompt duplicates
    shared_prefix = sample_prompt(0, 256, offset=0)
    traces["shared_prefix_burst"] = (
        False,
        [
            {
                "request_id": f"sp-{i}",
                "arrival_ms": float(0 if i < 4 else 60 * (i - 3)),
                "prompt_ids": shared_prefix if i % 3 == 0 else shared_prefix[:192] + sample_prompt(i, 64, offset=i * 17),
                "output_tokens": 20,
                "steady": False,
            }
            for i in range(10)
        ],
    )

    # 4. Heavy streaming pressure (4 steady + 12 delayed long prompts, max_active=8 saturation)
    p_reqs = [
        {
            "request_id": f"ps-{i}",
            "arrival_ms": 0.0,
            "prompt_ids": sample_prompt(i, 128 + i * 17, offset=i * 29),
            "output_tokens": 48,
            "steady": True,
        }
        for i in range(4)
    ]
    for j in range(12):
        p_reqs.append(
            {
                "request_id": f"pl-{j}",
                "arrival_ms": float((j // 2) * 50),
                "prompt_ids": sample_prompt(j + 1, rng.choice([384, 512, 768]), offset=j * 37),
                "output_tokens": rng.choice([12, 16, 24]),
                "steady": False,
            }
        )
    traces["heavy_pressure_16"] = (True, p_reqs)

    # 5. Random token IDs (no natural language / zero n-gram matches / near-tie stress)
    traces["random_tokens_burst"] = (
        False,
        [
            {
                "request_id": f"rnd-{i}",
                "arrival_ms": float((i % 4) * 30),
                "prompt_ids": [rng.randint(100, 50000) for _ in range(rng.choice([37, 128, 300, 600]))],
                "output_tokens": 16,
                "steady": False,
            }
            for i in range(10)
        ],
    )

    return traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=str, default="optimized")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "stress.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = build_stress_traces(tokenizer, seed=args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    run_warmup(make_engine, ctx, args.variant)

    results = {}
    total_reqs = 0
    total_exact = 0
    for name, (is_p, reqs) in traces.items():
        oracle = compute_oracle_for_workload(model, device, reqs)
        tr = run_replay(make_engine, ctx, args.variant, reqs, is_pressure=is_p)
        ev = evaluate_trial(tr, oracle, reqs, is_pressure=is_p)
        ev["stats"] = tr.get("stats", {})
        results[name] = ev
        total_reqs += ev["total_requests"]
        total_exact += ev["exact_count"]
        gap_s = f" gap={ev['p95_worst_gap_ms']}ms" if is_p else ""
        mm = f" MISMATCH={ev['first_mismatch']}" if "first_mismatch" in ev else ""
        print(
            f"[STRESS] {name:22s}: exact={ev['exact_count']}/{ev['total_requests']} "
            f"ttft={ev['p95_ttft_ms']}ms{gap_s} makespan={ev['makespan_ms']}ms peak={ev['peak_allocated_mib']}MiB{mm}",
            flush=True,
        )

    summary = {"total_exact": total_exact, "total_requests": total_reqs, "all_exact": total_exact == total_reqs, "traces": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSTRESS TOTAL: {total_exact}/{total_reqs} exact ({'PASS' if total_exact == total_reqs else 'FAIL'})", flush=True)


if __name__ == "__main__":
    main()
