"""Phase 5: Frozen 80-Trace Independent Holdout Suite (40 Burst + 40 Pressure).

Generates a frozen, reproducible 80-trace holdout suite (seed=80808) spanning:
- English prose, source code, math, multilingual, shared-prefix, and random token IDs
- Prompt lengths 32..640, output budgets 8..48, active counts 4..16, staggered arrivals
- 40 Burst workloads + 40 Pressure workloads

Supports chunked execution (`--start-idx`, `--end-idx`, `--trials`, `--variant`)
so all 80 traces can be evaluated without hitting proxy timeouts, then merged
into the official 70-point simulated technical score:
  Total_70 = 30 * (exact_traces / 80) + mean_burst_20 + mean_pressure_20
  where each trace's 20-pt score = 20 * clip(speedup - 1.0, 0, 1) if exact & guards pass else 0.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.baseline import OfficialBaselineEngine
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine
from submission import make_engine

DOMAINS = {
    "prose": (
        "Modern inference engines coordinate memory-bandwidth-bound autoregressive decoding "
        "with compute-bound prompt ingestion on a single accelerator. Scheduling policies "
        "determine tail latency, fairness, and queue drain rate under irregular traffic bursts. "
        "Deterministic greedy execution requires strict preservation of floating-point reduction "
        "order across layers, attention kernels, and rotary embeddings."
    ),
    "code": (
        "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n"
        "    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n"
        "    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n"
        "    while i < len(left) and j < len(right):\n"
        "        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n"
        "        else:\n            out.append(right[j]); j += 1\n"
        "    return out + left[i:] + right[j:]\n"
    ),
    "math": (
        "Let H be a Hilbert space and T: H -> H a bounded self-adjoint linear operator. "
        "By the spectral theorem, the spectrum sigma(T) is a nonempty compact subset of R "
        "and ||T|| = sup {|lambda| : lambda in sigma(T)}. In binary16 arithmetic, precision "
        "is 11 significand bits, so rounding boundaries occur at powers of two."
    ),
    "multilingual": (
        "Los sistemas de inferencia eficientes equilibran la latencia inicial y la fluidez. "
        "Les moteurs modernes optimisent la gestion du cache KV sur GPU. "
        "効率的な推論エンジンは、スループットと応答性の両立を実現します。"
        "Moderne KI-Systeme benoetigen deterministische Ausgaben unter Last."
    ),
}


def build_frozen_80_holdout(tokenizer, seed: int = 80808) -> list[dict]:
    rng = random.Random(seed)
    pools = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in DOMAINS.items()}
    domain_keys = ["prose", "code", "math", "multilingual", "random", "shared_prefix"]

    def mk_prompt(kind: str, n: int, shared: list[int] | None = None) -> list[int]:
        if kind == "random":
            return [rng.randint(10, 120000) for _ in range(n)]
        if kind == "shared_prefix" and shared is not None:
            tail = [rng.randint(10, 50000) for _ in range(max(1, n - len(shared)))]
            return (shared + tail)[:n]
        base = pools[kind]
        s = rng.randint(0, max(0, len(base) - 1))
        seq = ((base[s:] + base[:s]) * ((n // max(1, len(base))) + 2))[:n]
        return seq

    traces: list[dict] = []
    # 40 Burst workloads
    for idx in range(40):
        dom = domain_keys[idx % len(domain_keys)]
        n_reqs = rng.choice([6, 8, 10, 12, 14])
        shared = mk_prompt("prose", 128) if dom == "shared_prefix" else None
        reqs = []
        for j in range(n_reqs):
            plen = rng.choice([32, 64, 96, 128, 160, 256, 384, 512])
            budget = rng.choice([8, 12, 16, 24])
            arr = 0.0 if j < min(6, n_reqs) else float((j - 5) * rng.choice([10, 20, 40]))
            reqs.append(
                {
                    "request_id": f"h80b{idx:02d}-r{j}",
                    "arrival_ms": arr,
                    "prompt_ids": mk_prompt(dom, plen, shared),
                    "output_tokens": budget,
                }
            )
        traces.append({"index": idx, "name": f"h80_burst_{idx:02d}_{dom}", "is_pressure": False, "domain": dom, "requests": reqs})

    # 40 Pressure workloads
    for idx in range(40):
        dom = domain_keys[idx % len(domain_keys)]
        n_steady = rng.choice([3, 4])
        n_burst = rng.choice([4, 6, 8])
        shared = mk_prompt("prose", 128) if dom == "shared_prefix" else None
        reqs = []
        for j in range(n_steady):
            plen = rng.choice([64, 96, 128, 192])
            reqs.append(
                {
                    "request_id": f"h80p{idx:02d}-s{j}",
                    "arrival_ms": 0.0,
                    "steady": True,
                    "prompt_ids": mk_prompt(dom, plen, shared),
                    "output_tokens": rng.choice([20, 24, 32]),
                }
            )
        for j in range(n_burst):
            plen = rng.choice([128, 192, 256, 384])
            reqs.append(
                {
                    "request_id": f"h80p{idx:02d}-b{j}",
                    "arrival_ms": float(j * rng.choice([20, 35, 50])),
                    "steady": False,
                    "prompt_ids": mk_prompt(dom, plen, shared),
                    "output_tokens": rng.choice([8, 12, 16]),
                }
            )
        traces.append({"index": 40 + idx, "name": f"h80_press_{idx:02d}_{dom}", "is_pressure": True, "domain": dom, "requests": reqs})

    return traces


def compute_official_score(records: list[dict]) -> dict:
    total = len(records)
    exact_traces = sum(1 for r in records if r["all_exact"])
    guard_failures = sum(1 for r in records if not r["guard_passed"])
    burst_recs = [r for r in records if not r["is_pressure"]]
    press_recs = [r for r in records if r["is_pressure"]]
    corr_30 = 30.0 * (exact_traces / max(1, total))
    burst_20 = sum(r["points_20"] for r in burst_recs) / max(1, len(burst_recs))
    press_20 = sum(r["points_20"] for r in press_recs) / max(1, len(press_recs))
    return {
        "total_traces": total,
        "exact_traces": exact_traces,
        "guard_failures": guard_failures,
        "total_requests": sum(r["total_requests"] for r in records),
        "exact_requests": sum(r["exact_requests"] for r in records),
        "correctness_30": round(corr_30, 4),
        "burst_20": round(burst_20, 4),
        "pressure_20": round(press_20, 4),
        "simulated_total_70": round(corr_30 + burst_20 + press_20, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=80808)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=80)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--engine", choices=["session4", "session1"], default="session4")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "session_04_validation")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = build_frozen_80_holdout(tok, seed=args.seed)

    manifest_p = args.out_dir / "holdout_80_manifest.json"
    if not manifest_p.exists():
        manifest = [
            {
                "index": t["index"],
                "name": t["name"],
                "is_pressure": t["is_pressure"],
                "domain": t["domain"],
                "n_requests": len(t["requests"]),
                "prompt_lens": [len(r["prompt_ids"]) for r in t["requests"]],
                "budgets": [r["output_tokens"] for r in t["requests"]],
            }
            for t in traces
        ]
        manifest_p.write_text(json.dumps({"seed": args.seed, "traces": manifest}, indent=2) + "\n", encoding="utf-8")

    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    base_fac = lambda c, _v: OfficialBaselineEngine(c)
    if args.engine == "session4":
        cand_fac = make_engine
    else:
        cand_fac = lambda c, _v: ChronoInferEngine(c, EngineConfig())

    run_warmup(base_fac, ctx, "baseline")
    run_warmup(cand_fac, ctx, "optimized")

    shard_p = args.out_dir / f"holdout_80_{args.engine}_{args.start_idx:02d}_{args.end_idx:02d}.json"
    records = []
    for t in traces[args.start_idx : args.end_idx]:
        reqs, is_p = t["requests"], t["is_pressure"]
        oracle = compute_oracle_for_workload(model, device, reqs)
        b_trials = [evaluate_trial(run_replay(base_fac, ctx, "baseline", reqs, is_pressure=is_p), oracle, reqs, is_pressure=is_p) for _ in range(args.trials)]
        o_trials = [evaluate_trial(run_replay(cand_fac, ctx, "optimized", reqs, is_pressure=is_p), oracle, reqs, is_pressure=is_p) for _ in range(args.trials)]

        all_exact = all(x["exact_count"] == x["total_requests"] for x in o_trials)
        exact_reqs = min(x["exact_count"] for x in o_trials)
        tot_reqs = o_trials[0]["total_requests"]
        b_mk = statistics.median([x["makespan_ms"] for x in b_trials])
        o_mk = statistics.median([x["makespan_ms"] for x in o_trials])

        if is_p:
            b_m = statistics.median([x["p95_worst_gap_ms"] for x in b_trials])
            o_m = statistics.median([x["p95_worst_gap_ms"] for x in o_trials])
            b_ttft = statistics.median([x["p95_ttft_ms"] for x in b_trials])
            o_ttft = statistics.median([x["p95_ttft_ms"] for x in o_trials])
            sp = b_m / max(o_m, 1e-6)
            guard = (o_mk <= 1.25 * b_mk) and (o_ttft <= 1.25 * b_ttft)
        else:
            b_m = statistics.median([x["p95_ttft_ms"] for x in b_trials])
            o_m = statistics.median([x["p95_ttft_ms"] for x in o_trials])
            sp = b_m / max(o_m, 1e-6)
            guard = o_mk <= 1.25 * b_mk

        pts = (20.0 * min(1.0, max(0.0, sp - 1.0))) if (all_exact and guard) else 0.0
        rec = {
            "index": t["index"],
            "name": t["name"],
            "is_pressure": is_p,
            "domain": t["domain"],
            "trials": args.trials,
            "all_exact": all_exact,
            "exact_requests": exact_reqs,
            "total_requests": tot_reqs,
            "guard_passed": guard,
            "base_metric_ms": round(b_m, 2),
            "opt_metric_ms": round(o_m, 2),
            "base_makespan_ms": round(b_mk, 2),
            "opt_makespan_ms": round(o_mk, 2),
            "speedup": round(sp, 3),
            "points_20": round(pts, 3),
        }
        records.append(rec)
        print(
            f"[{t['index']+1:2d}/80] {t['name']:28s} | exact={exact_reqs:2d}/{tot_reqs:2d} "
            f"| base={b_m:7.1f}ms opt={o_m:6.1f}ms sp={sp:4.2f}x guard={guard} pts={pts:5.2f}",
            flush=True,
        )

    summary = compute_official_score(records)
    shard_p.write_text(json.dumps({"engine": args.engine, "seed": args.seed, "trials": args.trials, "summary": summary, "traces": records}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSHARD [{args.start_idx}:{args.end_idx}] SUMMARY: {summary}", flush=True)


if __name__ == "__main__":
    main()
