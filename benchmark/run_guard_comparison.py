"""Phase 3: Compare aggressive vs numerical safeguard configurations on Colab T4."""

from __future__ import annotations

import json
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
from benchmark.prepare_inputs import PUBLIC_DATA, TARGET, TARGET_REVISION, prepare
from benchmark.run_stress import build_stress_traces
from chronoinfer.config import EngineConfig
from chronoinfer.engine import ChronoInferEngine


GUARD_CONFIGS: dict[str, EngineConfig] = {
    "aggressive_v1": EngineConfig(),
    "prefill_guard_005": EngineConfig(guard_final_prefill=True, prefill_margin_threshold=0.05),
    "prefill_guard_008": EngineConfig(guard_final_prefill=True, prefill_margin_threshold=0.08),
    "decode_guard_fast_004": EngineConfig(guard_decode=True, guard_mode="fast_b1", margin_guard_threshold=0.04),
    "prefill_decode_spec_fast_004": EngineConfig(
        guard_final_prefill=True,
        guard_decode=True,
        guard_speculative=True,
        guard_mode="fast_b1",
        prefill_margin_threshold=0.05,
        margin_guard_threshold=0.04,
    ),
    "prefill_decode_spec_fast_006": EngineConfig(
        guard_final_prefill=True,
        guard_decode=True,
        guard_speculative=True,
        guard_mode="fast_b1",
        prefill_margin_threshold=0.06,
        margin_guard_threshold=0.06,
    ),
    "prefill_decode_full_oracle_003": EngineConfig(
        guard_final_prefill=True,
        guard_decode=True,
        guard_speculative=True,
        guard_mode="full_oracle",
        prefill_margin_threshold=0.05,
        margin_guard_threshold=0.035,
    ),
    "conservative_no_spec_prefill_guard": EngineConfig(
        use_speculative=False,
        guard_final_prefill=True,
        guard_decode=True,
        guard_mode="fast_b1",
        prefill_margin_threshold=0.06,
        margin_guard_threshold=0.04,
    ),
}


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    pub = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
    stress7777 = build_stress_traces(tokenizer, seed=7777)["random_tokens_burst"][1]

    device = "cuda"
    model = Qwen2ForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16).to(device).eval()
    ctx = SimpleNamespace(target=model, device=device, eos_id=int(model.config.eos_token_id), max_active=8)

    oracles = {
        "burst": compute_oracle_for_workload(model, device, pub["burst"]),
        "pressure": compute_oracle_for_workload(model, device, pub["pressure"]),
        "rnd7777": compute_oracle_for_workload(model, device, stress7777),
    }

    results = {}
    for name, cfg in GUARD_CONFIGS.items():
        factory = lambda c, _v, _cfg=cfg: ChronoInferEngine(c, _cfg)
        run_warmup(factory, ctx, name)
        tb = run_replay(factory, ctx, name, pub["burst"], is_pressure=False)
        eb = evaluate_trial(tb, oracles["burst"], pub["burst"], is_pressure=False)
        tp = run_replay(factory, ctx, name, pub["pressure"], is_pressure=True)
        ep = evaluate_trial(tp, oracles["pressure"], pub["pressure"], is_pressure=True)
        tr = run_replay(factory, ctx, name, stress7777, is_pressure=False)
        er = evaluate_trial(tr, oracles["rnd7777"], stress7777, is_pressure=False)

        results[name] = {
            "config": cfg.to_dict(),
            "burst": {**eb, "stats": tb["stats"]},
            "pressure": {**ep, "stats": tp["stats"]},
            "rnd7777": {**er, "stats": tr["stats"]},
        }
        sb, sp, sr = tb["stats"], tp["stats"], tr["stats"]
        print(
            f"{name:34s} | Burst:{eb['exact_count']:2d}/12 {eb['p95_ttft_ms']:6.1f}ms (g={sb['margin_guard_triggers']}/{sb['margin_guard_flips']} {sb['guard_overhead_ms']:4.0f}ms) | "
            f"Press:{ep['exact_count']:2d}/12 gap={ep['p95_worst_gap_ms']:5.1f}ms ttft={ep['p95_ttft_ms']:6.1f}ms (g={sp['margin_guard_triggers']}/{sp['margin_guard_flips']} {sp['guard_overhead_ms']:4.0f}ms) | "
            f"rnd7777:{er['exact_count']:2d}/10 (pf={sr['prefill_guard_triggers']}/{sr['prefill_guard_flips']})",
            flush=True,
        )

    out_path = ROOT / "results" / "guard_comparison.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
