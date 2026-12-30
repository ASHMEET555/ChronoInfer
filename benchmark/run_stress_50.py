"""Phase 4: Expanded 50-trace diverse stress suite on Colab T4."""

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
from benchmark.prepare_inputs import TARGET, TARGET_REVISION
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine
from submission import make_engine


# Diverse non-repetitive text pools across domains (English prose, code, math, multilingual)
DOMAIN_TEXTS = {
    "prose": (
        "Modern operating systems separate mechanism from policy so that schedulers can evolve "
        "independently of low-level context switching. When I/O-bound interactive tasks share a "
        "processor with CPU-bound batch jobs, priority inversion and tail-latency spikes emerge "
        "unless preemption quanta remain tightly bounded. Historical time-sharing systems solved "
        "this with multilevel feedback queues, aging counters, and dynamic quantum allocation. "
        "In GPU inference servers, the exact same tension reappears between prompt prefill and "
        "autoregressive token generation. Memory bandwidth limits single-token decode while "
        "tensor cores saturate during long prompt ingestion. A poorly timed 768-token prompt can "
        "freeze every active user stream for hundreds of milliseconds if the runtime lacks "
        "chunked prefill or hybrid batching. Conversely, prioritizing decode unconditionally "
        "starves newly arrived queries and explodes time-to-first-token percentiles. Careful "
        "empirical profiling on the actual target accelerator reveals where kernel launch overhead "
        "crosses over into compute saturation, guiding adaptive step budgets that protect both "
        "responsiveness and total throughput without sacrificing deterministic greedy outputs."
    ),
    "code": (
        "import asyncio\nfrom dataclasses import dataclass\nfrom typing import Dict, List, Optional\n\n"
        "@dataclass\nclass Node:\n    key: int\n    value: str\n    prev: Optional['Node'] = None\n"
        "    nxt: Optional['Node'] = None\n\nclass LRUCache:\n    def __init__(self, cap: int):\n"
        "        self.cap = cap\n        self.map: Dict[int, Node] = {}\n        self.head = Node(0, '')\n"
        "        self.tail = Node(0, '')\n        self.head.nxt = self.tail\n        self.tail.prev = self.head\n\n"
        "    def _remove(self, node: Node) -> None:\n        p, n = node.prev, node.nxt\n"
        "        p.nxt = n\n        n.prev = p\n\n    def _add_front(self, node: Node) -> None:\n"
        "        node.nxt = self.head.nxt\n        node.prev = self.head\n"
        "        self.head.nxt.prev = node\n        self.head.nxt = node\n\n"
        "    def get(self, key: int) -> Optional[str]:\n        if key not in self.map:\n            return None\n"
        "        node = self.map[key]\n        self._remove(node)\n        self._add_front(node)\n"
        "        return node.value\n"
    ),
    "math": (
        "Theorem 1 (Cauchy-Schwarz Inequality): For any vectors u, v in a real inner product space V, "
        "|<u, v>|^2 <= <u, u> <v, v>, with equality if and only if u and v are linearly dependent. "
        "Proof: Consider the quadratic polynomial p(t) = <u + t*v, u + t*v> = ||u||^2 + 2*t*<u, v> + t^2*||v||^2 >= 0 "
        "for all real t. Its discriminant must satisfy 4*<u, v>^2 - 4*||u||^2*||v||^2 <= 0. "
        "Lemma 2: Let A be an n x n symmetric positive definite matrix with eigenvalues lambda_1 >= ... >= lambda_n > 0. "
        "Then the condition number kappa(A) = lambda_1 / lambda_n governs the convergence rate of conjugate gradient "
        "iterations: ||x_k - x*||_A <= 2 * ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k * ||x_0 - x*||_A. "
        "In IEEE-754 half precision (binary16), the significand has 10 explicit bits (11 bits of precision), "
        "so unit in the last place for values in [8, 16) is 2^-7 = 0.0078125 and in [16, 32) is 2^-6 = 0.015625."
    ),
    "multilingual": (
        "La inteligencia artificial moderna transforma la manera en que procesamos lenguaje natural, "
        "codigo fuente y datos cientificos en tiempo real. Les systemes d'inference efficaces doivent "
        "equilibrer la latence du premier jeton et la fluidite de la generation continue. "
        "Moderne Sprachmodelle nutzen Aufmerksamkeitsmechanismen und KV-Caches, um lange Kontexte "
        "schnell zu verarbeiten. 効率的な推論エンジンは、プリフィルとデコードのバランスを動的に調整します。"
        "現代的推論系統必須在單張 GPU 上同時管理記憶體頻寬與計算吞吐量。"
        "Sistemi distribuiti affidabili richiedono test approfonditi su carichi eterogenei e semi indipendenti."
    ),
}


def build_50_diverse_traces(tokenizer, seed: int = 9001, n_traces: int = 50) -> list[dict]:
    rng = random.Random(seed)
    domain_pools = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in DOMAIN_TEXTS.items()}
    domain_keys = list(domain_pools.keys())
    eos_id = int(tokenizer.eos_token_id)

    def make_prompt(kind: str, length: int) -> list[int]:
        if kind == "random":
            return [rng.randint(10, 120000) for _ in range(length)]
        if kind == "eos_heavy":
            base = domain_pools[rng.choice(domain_keys)]
            start = rng.randint(0, max(0, len(base) - 1))
            seq = ((base[start:] + base[:start]) * ((length // max(1, len(base))) + 2))[:length]
            # Inject EOS tokens into prompt to verify EOS is treated as an ordinary token
            if length >= 4:
                seq[length // 2] = eos_id
            return seq
        base = domain_pools[kind]
        start = rng.randint(0, max(0, len(base) - 1))
        # Slice without repeating if possible; pad with another domain to avoid artificial repetition
        seq = base[start:] + base[:start]
        while len(seq) < length:
            other = domain_pools[rng.choice(domain_keys)]
            o_start = rng.randint(0, max(0, len(other) - 1))
            seq = seq + other[o_start:] + other[:o_start]
        return seq[:length]

    categories = [
        "natural_burst",
        "code_burst",
        "math_burst",
        "multilingual_burst",
        "random_burst",
        "shared_prefix_burst",
        "edge_bounds_burst",
        "max_queue_24_burst",
        "pressure_standard",
        "pressure_varied_steady",
    ]

    traces = []
    for idx in range(n_traces):
        cat = categories[idx % len(categories)]
        t_name = f"t{idx:02d}_{cat}"
        is_pressure = cat.startswith("pressure")

        if cat == "edge_bounds_burst":
            lens = [1, 2, 15, 16, 17, 127, 128, 129, 255, 513, 768]
            reqs = [
                {
                    "request_id": f"{t_name}-r{i}",
                    "arrival_ms": float(rng.choice([0, 0, 10, 35, 120, 400])),
                    "prompt_ids": make_prompt(rng.choice(domain_keys + ["eos_heavy"]), ln),
                    "output_tokens": rng.choice([1, 2, 8, 16, 32, 64]),
                    "steady": False,
                }
                for i, ln in enumerate(lens)
            ]
        elif cat == "max_queue_24_burst":
            reqs = [
                {
                    "request_id": f"{t_name}-r{i}",
                    "arrival_ms": float(rng.choice([0, 0, 0, 25, 60, 150, 350, 800])),
                    "prompt_ids": make_prompt(rng.choice(domain_keys), rng.choice([16, 64, 128, 256, 384, 512, 768])),
                    "output_tokens": rng.choice([4, 8, 16, 24]),
                    "steady": False,
                }
                for i in range(24)
            ]
        elif cat == "shared_prefix_burst":
            prefix = make_prompt(rng.choice(domain_keys), rng.choice([128, 192, 256]))
            reqs = []
            for i in range(10):
                if i % 3 == 0:
                    p = list(prefix)
                elif i % 3 == 1:
                    p = list(prefix) + make_prompt(rng.choice(domain_keys), rng.choice([32, 96, 160]))
                else:
                    # Near-matching prefix (1 token mutated near middle)
                    p = list(prefix)
                    p[len(p) // 2] = (p[len(p) // 2] + 7) % 50000
                    p += make_prompt(rng.choice(domain_keys), 48)
                reqs.append(
                    {
                        "request_id": f"{t_name}-r{i}",
                        "arrival_ms": float(0 if i < 3 else 40 * (i - 2)),
                        "prompt_ids": p[:768],
                        "output_tokens": rng.choice([8, 16, 24]),
                        "steady": False,
                    }
                )
        elif is_pressure:
            n_delayed = rng.randint(4, 10)
            reqs = [
                {
                    "request_id": f"{t_name}-s{i}",
                    "arrival_ms": 0.0,
                    "prompt_ids": make_prompt(
                        rng.choice(domain_keys),
                        128 if cat == "pressure_standard" else rng.choice([48, 96, 128, 192, 256]),
                    ),
                    "output_tokens": rng.choice([16, 24, 36, 48]),
                    "steady": True,
                }
                for i in range(4)
            ]
            for j in range(n_delayed):
                reqs.append(
                    {
                        "request_id": f"{t_name}-p{j}",
                        "arrival_ms": float(0 if j == 0 else rng.choice([0, 30, 60, 120, 200, 400])),
                        "prompt_ids": make_prompt(rng.choice(domain_keys + ["random"]), rng.choice([256, 384, 512, 768])),
                        "output_tokens": rng.choice([8, 16, 24]),
                        "steady": False,
                    }
                )
        else:
            dom = {
                "natural_burst": "prose",
                "code_burst": "code",
                "math_burst": "math",
                "multilingual_burst": "multilingual",
                "random_burst": "random",
            }[cat]
            n_reqs = rng.randint(6, 14)
            reqs = [
                {
                    "request_id": f"{t_name}-r{i}",
                    "arrival_ms": float(rng.choice([0, 0, 20, 50, 100, 250, 600, 1200])),
                    "prompt_ids": make_prompt(dom, rng.randint(8, 768)),
                    "output_tokens": rng.choice([4, 8, 16, 24, 32]),
                    "steady": False,
                }
                for i in range(n_reqs)
            ]

        traces.append({"name": t_name, "category": cat, "is_pressure": is_pressure, "requests": reqs})
    return traces


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--n-traces", type=int, default=50)
    ap.add_argument("--variant", type=str, default="optimized")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stress_50.json")
    ap.add_argument("--mismatch-dir", type=Path, default=ROOT / "results" / "mismatches")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    traces = build_50_diverse_traces(tokenizer, seed=args.seed, n_traces=args.n_traces)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=dtype).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    run_warmup(make_engine, ctx, args.variant)

    total_reqs = 0
    total_exact = 0
    exact_traces = 0
    trace_results = []
    mismatches = []

    for idx, t in enumerate(traces):
        reqs = t["requests"]
        is_p = t["is_pressure"]
        oracle = compute_oracle_for_workload(model, device, reqs)
        tr = run_replay(make_engine, ctx, args.variant, reqs, is_pressure=is_p)
        ev = evaluate_trial(tr, oracle, reqs, is_pressure=is_p)
        ev["name"] = t["name"]
        ev["category"] = t["category"]
        ev["stats"] = tr.get("stats", {})
        trace_results.append(ev)

        total_reqs += ev["total_requests"]
        total_exact += ev["exact_count"]
        if ev["exact_count"] == ev["total_requests"]:
            exact_traces += 1
        else:
            mm_record = {
                "trace": t["name"],
                "category": t["category"],
                "first_mismatch": ev.get("first_mismatch"),
                "requests": reqs,
            }
            mismatches.append({"trace": t["name"], "first_mismatch": ev.get("first_mismatch")})
            args.mismatch_dir.mkdir(parents=True, exist_ok=True)
            (args.mismatch_dir / f"{t['name']}.json").write_text(
                json.dumps(mm_record, indent=2) + "\n", encoding="utf-8"
            )

        gap_s = f" gap={ev['p95_worst_gap_ms']:5.1f}ms" if is_p else ""
        mm_s = f" MISMATCH={ev['first_mismatch']}" if "first_mismatch" in ev else ""
        st = ev["stats"]
        g_s = f" g={st.get('margin_guard_triggers', 0)}/{st.get('margin_guard_flips', 0)}"
        print(
            f"[{idx+1:2d}/{len(traces)}] {t['name']:28s}: {ev['exact_count']:2d}/{ev['total_requests']:2d} "
            f"ttft={ev['p95_ttft_ms']:6.1f}ms{gap_s} peak={ev['peak_allocated_mib']:6.1f}MiB{g_s}{mm_s}",
            flush=True,
        )

    summary = {
        "seed": args.seed,
        "n_traces": len(traces),
        "exact_traces": exact_traces,
        "total_exact_requests": total_exact,
        "total_requests": total_reqs,
        "request_exact_rate": round(total_exact / max(1, total_reqs), 6),
        "trace_exact_rate": round(exact_traces / max(1, len(traces)), 6),
        "mismatches": mismatches,
        "traces": trace_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n50-TRACE STRESS SUMMARY (seed={args.seed}): "
        f"traces={exact_traces}/{len(traces)} ({summary['trace_exact_rate']*100:.2f}%), "
        f"requests={total_exact}/{total_reqs} ({summary['request_exact_rate']*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
