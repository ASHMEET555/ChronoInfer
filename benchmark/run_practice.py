"""One-command official practice reproduction script -> results/practice.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from benchmark.driver import run_replay, run_warmup
from benchmark.metrics import aggregate_trials, compute_guards_and_speedup, evaluate_trial
from benchmark.oracle import compute_oracle_for_workload
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from chronoinfer.baseline import OfficialBaselineEngine
from submission import make_engine


def _strip_trial_for_schema(trial: dict) -> dict:
    return {
        "peak_allocated_mib": trial["peak_allocated_mib"],
        "token_ids": trial["token_ids"],
        "scheduled_arrival_ms": trial["scheduled_arrival_ms"],
        "commit_ms": trial["commit_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--inputs", type=Path, default=None)
    args = parser.parse_args()

    if args.inputs is not None and args.inputs.exists():
        workloads = json.loads(args.inputs.read_text(encoding="utf-8"))
    else:
        tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        manifest = json.loads(PUBLIC_DATA.read_text(encoding="utf-8"))
        workloads = prepare(manifest, tokenizer)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=TARGET_REVISION, dtype=dtype
    ).to(device).eval()

    ctx = SimpleNamespace(
        target=model,
        device=device,
        eos_id=int(model.config.eos_token_id),
        max_active=8,
    )

    print("Computing independent B=1 128-chunk oracle...", flush=True)
    oracles = {
        fam: compute_oracle_for_workload(model, device, workloads[fam])
        for fam in ("burst", "pressure")
    }

    variant_factories = {
        "baseline": lambda c, _v: OfficialBaselineEngine(c),
        "optimized": make_engine,
        "ablation": make_engine,
    }

    output: dict = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": TARGET_REVISION,
        },
        "workloads": {"burst": {}, "pressure": {}},
        "summary": {"burst": {}, "pressure": {}},
    }

    for fam in ("burst", "pressure"):
        is_pressure = fam == "pressure"
        reqs = workloads[fam]
        for variant in ("baseline", "optimized", "ablation"):
            factory = variant_factories[variant]
            print(f"[{fam}] Warming up {variant}...", flush=True)
            run_warmup(factory, ctx, variant)
            trials_raw = []
            trials_eval = []
            trials_stats = []
            for t_idx in range(args.trials):
                tr = run_replay(factory, ctx, variant, reqs, is_pressure=is_pressure)
                ev = evaluate_trial(tr, oracles[fam], reqs, is_pressure=is_pressure)
                trials_raw.append(_strip_trial_for_schema(tr))
                trials_eval.append(ev)
                trials_stats.append(tr.get("stats", {}))
                print(
                    f"  [{fam}/{variant}] trial {t_idx+1}/{args.trials}: "
                    f"exact={ev['exact_count']}/{ev['total_requests']} "
                    f"p95_ttft={ev['p95_ttft_ms']}ms "
                    + (f"p95_gap={ev['p95_worst_gap_ms']}ms " if is_pressure else "")
                    + f"makespan={ev['makespan_ms']}ms peak={ev['peak_allocated_mib']}MiB",
                    flush=True,
                )
            output["workloads"][fam][variant] = {"trials": trials_raw}
            agg = aggregate_trials(trials_eval, is_pressure=is_pressure)
            output["summary"][fam][variant] = {
                **agg,
                "trial_metrics": trials_eval,
                "trial_stats": trials_stats,
            }

        base_agg = output["summary"][fam]["baseline"]
        for variant in ("optimized", "ablation"):
            output["summary"][fam][variant]["vs_baseline"] = compute_guards_and_speedup(
                base_agg, output["summary"][fam][variant], is_pressure=is_pressure
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out}", flush=True)
    print("\n=== SUMMARY ===", flush=True)
    for fam in ("burst", "pressure"):
        for variant in ("baseline", "optimized", "ablation"):
            s = output["summary"][fam][variant]
            extra = f" | vs_base={s['vs_baseline']}" if "vs_baseline" in s else ""
            gap_s = f" gap={s['median_p95_worst_gap_ms']}ms" if "median_p95_worst_gap_ms" in s else ""
            print(
                f"{fam:8s} {variant:9s}: exact={s['all_exact']} "
                f"ttft={s['median_p95_ttft_ms']}ms{gap_s} "
                f"makespan={s['median_makespan_ms']}ms peak={s['median_peak_mib']}MiB{extra}",
                flush=True,
            )


if __name__ == "__main__":
    main()
