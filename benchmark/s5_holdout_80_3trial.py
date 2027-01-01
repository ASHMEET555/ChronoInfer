"""Phase H Gate 3: Fresh 80-Trace (40 Burst + 40 Pressure), 3-Trial Official-Envelope Holdout.

Generates and freezes 80 brand-new holdout traces (seed=50505) covering:
- 40 Burst workloads + 40 Pressure workloads (4 designated steady streams per Pressure trace)
- Prompt lengths across [1, 768], output budgets across [1, 64]
- Domains: natural language, code, mathematics, multilingual, shared prefixes,
  near-identical prefixes, random valid token IDs, saturated queues, irregular arrivals
- 3 measured replays per scored variant (baseline + optimized) per trace

Official formula (Section 12):
  correctness_30 = 30 * mean_over_traces(min_exact_request_fraction_across_3_trials)
  trace_points_20 = 20 * min(1.0, baseline_median_ms / (2.0 * max(0.001, opt_median_ms)))
                    if (all_3_trials_100pct_exact and guards_pass) else 0.0
  total_70 = correctness_30 + mean(burst_40_pts) + mean(pressure_40_pts)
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
from submission import make_engine

DOMAINS = {
    "prose": (
        "Designing deterministic GPU inference engines requires understanding how floating-point "
        "accumulation order interacts with warp-level parallelism and tensor-core tiling. When "
        "requests arrive in unpredictable bursts, memory bandwidth limits autoregressive token "
        "generation while long prompts saturate matrix compute units. Sharing model weight reads "
        "across concurrent streams without altering single-row summation order eliminates both "
        "tail-latency spikes and 1-ULP greedy argmax divergences."
    ),
    "code": (
        "class RingBuffer:\n    def __init__(self, cap: int):\n        self.buf = [None] * cap\n"
        "        self.head = 0\n        self.tail = 0\n        self.size = 0\n"
        "    def push(self, item):\n        if self.size == len(self.buf):\n            raise OverflowError()\n"
        "        self.buf[self.tail] = item\n        self.tail = (self.tail + 1) % len(self.buf)\n"
        "        self.size += 1\n    def pop(self):\n        if self.size == 0:\n            return None\n"
        "        v = self.buf[self.head]\n        self.head = (self.head + 1) % len(self.buf)\n"
        "        self.size -= 1\n        return v\n"
    ),
    "math": (
        "Proposition 3: For any orthogonal matrix Q in O(n) and vector x in R^n, ||Qx||_2 = ||x||_2. "
        "In IEEE-754 binary16, rounding error satisfies |fl(a op b) - (a op b)| <= u * |a op b| where "
        "u = 2^-11 = 0.00048828125. Therefore summation of K=8960 terms can drift by multiple ULPs "
        "whenever partial-sum grouping changes across batch dimensions."
    ),
    "multilingual": (
        "La determinacion numerica exacta en aceleradores GPU garantiza salidas reproducibles. "
        "La planification adaptative reduit les delais de premier jeton sous forte charge. "
        "並列デコードでは重み読み出しを共有しつつ浮動小数点の加算順序を保持することが重要です。"
        "Praezise Inferenzsysteme erfordern rigorose Verifikation auf unabhaengigen Testsaetzen."
    ),
}


def build_fresh_80_holdout(tokenizer, seed: int = 50505) -> list[dict]:
    rng = random.Random(seed)
    pools = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in DOMAINS.items()}
    categories = [
        "prose",
        "code",
        "math",
        "multilingual",
        "shared_prefix",
        "near_identical_prefix",
        "random",
        "saturated_queue",
    ]

    def mk_prompt(cat: str, n: int, shared: list[int] | None = None, req_idx: int = 0) -> list[int]:
        if n <= 0:
            n = 1
        if cat == "random":
            return [rng.randint(10, 120000) for _ in range(n)]
        if cat == "shared_prefix" and shared is not None:
            tail = [rng.randint(10, 50000) for _ in range(max(1, n - len(shared)))]
            return (shared + tail)[:n]
        if cat == "near_identical_prefix" and shared is not None:
            # Diverge at a single token inside the prefix or right after 128 boundary
            p = list(shared)
            if len(p) > 64 and req_idx % 2 == 1:
                p[64] = (p[64] + req_idx * 17) % 50000 + 10
            tail = [rng.randint(10, 50000) for _ in range(max(1, n - len(p)))]
            return (p + tail)[:n]
        base = pools[cat if cat in pools else "prose"]
        s = rng.randint(0, max(0, len(base) - 1))
        return ((base[s:] + base[:s]) * ((n // max(1, len(base))) + 2))[:n]

    traces: list[dict] = []
    # 40 Burst workloads (covering official bounds: prompt 1..768, budget 1..64, queue 8..16)
    for idx in range(40):
        cat = categories[idx % len(categories)]
        n_reqs = 16 if cat == "saturated_queue" else rng.choice([8, 10, 12, 14])
        shared = mk_prompt("prose", 128) if cat in ("shared_prefix", "near_identical_prefix") else None
        reqs = []
        for j in range(n_reqs):
            if j == 0 and idx % 8 == 0:
                plen = rng.choice([1, 7, 127, 128, 129, 768])
                budget = rng.choice([1, 4, 64])
            else:
                plen = rng.choice([64, 128, 192, 256, 384, 512, 640])
                budget = rng.choice([12, 16, 24, 32])
            arr = 0.0 if j < 8 else float((j - 7) * rng.choice([0, 15, 30, 60]))
            reqs.append(
                {
                    "request_id": f"s5b{idx:02d}-r{j}",
                    "arrival_ms": arr,
                    "prompt_ids": mk_prompt(cat, plen, shared, j),
                    "output_tokens": budget,
                }
            )
        traces.append({"index": idx, "name": f"s5_burst_{idx:02d}_{cat}", "is_pressure": False, "category": cat, "requests": reqs})

    # 40 Pressure workloads (4 designated steady streams per Pressure trace)
    for idx in range(40):
        cat = categories[idx % len(categories)]
        n_burst = 10 if cat == "saturated_queue" else rng.choice([6, 8])
        shared = mk_prompt("prose", 128) if cat in ("shared_prefix", "near_identical_prefix") else None
        reqs = []
        for j in range(4):
            plen = rng.choice([64, 128, 192, 256])
            reqs.append(
                {
                    "request_id": f"s5p{idx:02d}-s{j}",
                    "arrival_ms": 0.0,
                    "steady": True,
                    "prompt_ids": mk_prompt(cat, plen, shared, j),
                    "output_tokens": rng.choice([24, 32, 48]),
                }
            )
        for j in range(n_burst):
            plen = rng.choice([128, 256, 384, 512])
            reqs.append(
                {
                    "request_id": f"s5p{idx:02d}-b{j}",
                    "arrival_ms": float(j * rng.choice([15, 30, 50])),
                    "steady": False,
                    "prompt_ids": mk_prompt(cat, plen, shared, j + 4),
                    "output_tokens": rng.choice([8, 12, 16]),
                }
            )
        traces.append({"index": 40 + idx, "name": f"s5_press_{idx:02d}_{cat}", "is_pressure": True, "category": cat, "requests": reqs})

    return traces


def score_official_70(records: list[dict]) -> dict:
    n = len(records)
    exact_traces = sum(1 for r in records if r["all_3_trials_exact"])
    guard_failures = sum(1 for r in records if not r["guard_passed"])
    corr_30 = 30.0 * (sum(r["min_exact_fraction"] for r in records) / max(1, n))
    b_recs = [r for r in records if not r["is_pressure"]]
    p_recs = [r for r in records if r["is_pressure"]]
    b20 = sum(r["points_20"] for r in b_recs) / max(1, len(b_recs))
    p20 = sum(r["points_20"] for r in p_recs) / max(1, len(p_recs))
    return {
        "total_traces": n,
        "exact_traces_all_trials": exact_traces,
        "guard_failures": guard_failures,
        "correctness_30": round(corr_30, 4),
        "burst_20": round(b20, 4),
        "pressure_20": round(p20, 4),
        "simulated_total_70": round(corr_30 + b20 + p20, 4),
        "mean_burst_speedup": round(sum(r["speedup"] for r in b_recs) / max(1, len(b_recs)), 3),
        "mean_pressure_speedup": round(sum(r["speedup"] for r in p_recs) / max(1, len(p_recs)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=50505)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=80)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "session_05" / "holdout")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = build_fresh_80_holdout(tok, seed=args.seed)

    manifest_p = args.out_dir / "holdout_80_manifest.json"
    if not manifest_p.exists():
        manifest = [
            {
                "index": t["index"],
                "name": t["name"],
                "is_pressure": t["is_pressure"],
                "category": t["category"],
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
    run_warmup(base_fac, ctx, "baseline")
    run_warmup(make_engine, ctx, "optimized")

    records = []
    for t in traces[args.start_idx : args.end_idx]:
        reqs, is_p = t["requests"], t["is_pressure"]
        oracle = compute_oracle_for_workload(model, device, reqs)

        b_trials = [
            evaluate_trial(run_replay(base_fac, ctx, "baseline", reqs, is_pressure=is_p), oracle, reqs, is_pressure=is_p)
            for _ in range(args.trials)
        ]
        o_trials = [
            evaluate_trial(run_replay(make_engine, ctx, "optimized", reqs, is_pressure=is_p), oracle, reqs, is_pressure=is_p)
            for _ in range(args.trials)
        ]

        min_ex_frac = min(x["exact_count"] / max(1, x["total_requests"]) for x in o_trials)
        all_exact = all(x["exact_count"] == x["total_requests"] for x in o_trials)
        b_mk = statistics.median([x["makespan_ms"] for x in b_trials])
        o_mk = statistics.median([x["makespan_ms"] for x in o_trials])

        if is_p:
            b_m = statistics.median([x["p95_worst_gap_ms"] for x in b_trials])
            o_m = statistics.median([x["p95_worst_gap_ms"] for x in o_trials])
            b_ttft = statistics.median([x["p95_ttft_ms"] for x in b_trials])
            o_ttft = statistics.median([x["p95_ttft_ms"] for x in o_trials])
            guard = (o_mk <= 1.25 * b_mk) and (o_ttft <= 1.25 * b_ttft)
        else:
            b_m = statistics.median([x["p95_ttft_ms"] for x in b_trials])
            o_m = statistics.median([x["p95_ttft_ms"] for x in o_trials])
            guard = o_mk <= 1.25 * b_mk

        sp = b_m / max(0.001, o_m)
        # Official Section 12 formula: 20 * min(1, baseline_ms / (2 * max(0.001, optimized_ms)))
        pts = (20.0 * min(1.0, b_m / (2.0 * max(0.001, o_m)))) if (all_exact and guard) else 0.0

        rec = {
            "index": t["index"],
            "name": t["name"],
            "is_pressure": is_p,
            "category": t["category"],
            "trials": args.trials,
            "all_3_trials_exact": all_exact,
            "min_exact_fraction": round(min_ex_frac, 6),
            "guard_passed": guard,
            "base_median_ms": round(b_m, 2),
            "opt_median_ms": round(o_m, 2),
            "base_makespan_ms": round(b_mk, 2),
            "opt_makespan_ms": round(o_mk, 2),
            "peak_mib": round(max(x["peak_allocated_mib"] for x in o_trials), 1),
            "speedup": round(sp, 3),
            "points_20": round(pts, 4),
            "opt_trial_metrics": [
                round(x["p95_worst_gap_ms"] if is_p else x["p95_ttft_ms"], 2) for x in o_trials
            ],
        }
        records.append(rec)
        print(
            f"[{t['index']+1:2d}/80] {t['name']:32s} | ex={all_exact} "
            f"| base={b_m:7.1f}ms opt={o_m:6.1f}ms sp={sp:4.2f}x guard={guard} pts={pts:5.2f}",
            flush=True,
        )

    shard_p = args.out_dir / f"holdout_80_3t_{args.start_idx:02d}_{args.end_idx:02d}.json"
    summary = score_official_70(records)
    shard_p.write_text(
        json.dumps({"seed": args.seed, "trials": args.trials, "summary": summary, "traces": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSHARD [{args.start_idx}:{args.end_idx}] SUMMARY: {summary}", flush=True)


if __name__ == "__main__":
    main()
