from __future__ import annotations

import gc
import time
from typing import Any, Callable

import torch


def run_warmup(make_engine_fn: Callable[[Any, str], Any], context: Any, variant: str) -> None:
    """Official brief warmup: 32 copies of token 17 + 160 copies of token 21, 3 tokens each."""
    warm_reqs = [
        {"request_id": "warmup-0", "arrival_ms": 0.0, "prompt_ids": [17] * 32, "output_tokens": 3},
        {"request_id": "warmup-1", "arrival_ms": 0.0, "prompt_ids": [21] * 160, "output_tokens": 3},
    ]
    eng = make_engine_fn(context, variant)
    rem = {r["request_id"]: r["output_tokens"] for r in warm_reqs}
    sent = False
    while any(v > 0 for v in rem.values()):
        arr = warm_reqs if not sent else []
        sent = True

        def _emit(rid: str, tok: int) -> None:
            if not isinstance(tok, int):
                raise TypeError(f"emit received non-int token: {type(tok)}")
            rem[rid] -= 1

        eng.step(arr, _emit)
    del eng
    gc.collect()
    if str(context.device).startswith("cuda"):
        torch.cuda.synchronize()


def run_replay(
    make_engine_fn: Callable[[Any, str], Any],
    context: Any,
    variant: str,
    requests: list[dict[str, Any]],
    is_pressure: bool,
    deadline_ms: float = 90000.0,
) -> dict[str, Any]:
    """Run one fresh timed replay following the official organizer contract."""
    is_cuda = str(context.device).startswith("cuda")
    if is_cuda:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    eng = make_engine_fn(context, variant)
    indexed = [(i, dict(r)) for i, r in enumerate(requests)]

    if is_pressure:
        pending_ready = [(i, r) for i, r in indexed if r.get("steady", False)]
        held_back = [(i, r) for i, r in indexed if not r.get("steady", False)]
        steady_ids = {str(r["request_id"]) for _, r in pending_ready}
    else:
        pending_ready = indexed
        held_back = []
        steady_ids = set()

    pending_ready.sort(key=lambda x: (float(x[1]["arrival_ms"]), x[0]))

    token_ids: dict[str, list[int]] = {str(r["request_id"]): [] for _, r in indexed}
    commit_ms: dict[str, list[float]] = {str(r["request_id"]): [] for _, r in indexed}
    sched_ms: dict[str, float] = {}
    budgets: dict[str, int] = {str(r["request_id"]): int(r["output_tokens"]) for _, r in indexed}

    done = 0
    total = len(indexed)
    trigger_ms: float | None = None
    step_commits: dict[str, int] = {}

    t0 = time.perf_counter()

    def now_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    def emit(rid: str, tok: int) -> None:
        nonlocal trigger_ms, done
        if not isinstance(tok, int):
            raise TypeError(f"emit received non-int token {tok!r} ({type(tok)})")
        if rid not in budgets:
            raise ValueError(f"emit received unknown request_id {rid!r}")
        step_commits[rid] = step_commits.get(rid, 0) + 1
        if step_commits[rid] > 8:
            raise RuntimeError(f"Contract violation: >8 commits in one step for {rid}")
        ts = now_ms()
        token_ids[rid].append(tok)
        commit_ms[rid].append(ts)
        if len(token_ids[rid]) > budgets[rid]:
            raise RuntimeError(f"Contract violation: emitted >{budgets[rid]} tokens for {rid}")
        if len(token_ids[rid]) == budgets[rid]:
            done += 1
        if is_pressure and trigger_ms is None and rid in steady_ids and len(token_ids[rid]) == 4:
            trigger_ms = ts
            for idx, r in held_back:
                r2 = dict(r)
                r2["arrival_ms"] = trigger_ms + float(r["arrival_ms"])
                pending_ready.append((idx, r2))
            held_back.clear()
            pending_ready.sort(key=lambda x: (float(x[1]["arrival_ms"]), x[0]))

    while done < total:
        t_cur = now_ms()
        if t_cur > deadline_ms:
            raise TimeoutError(f"Replay exceeded {deadline_ms:.0f} ms deadline")

        due: list[dict[str, Any]] = []
        while pending_ready and float(pending_ready[0][1]["arrival_ms"]) <= t_cur:
            _, r = pending_ready.pop(0)
            rid = str(r["request_id"])
            arr_ms = float(r["arrival_ms"])
            sched_ms[rid] = arr_ms
            due.append(
                {
                    "request_id": rid,
                    "arrival_ms": arr_ms,
                    "prompt_ids": list(r["prompt_ids"]),
                    "output_tokens": int(r["output_tokens"]),
                }
            )

        if not due and len(sched_ms) == done and pending_ready:
            wait_s = (float(pending_ready[0][1]["arrival_ms"]) - now_ms()) / 1000.0
            if wait_s > 0:
                time.sleep(min(wait_s, 0.002))
            continue

        step_commits.clear()
        eng.step(due, emit)

    if is_cuda:
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
    else:
        peak_mib = 0.0

    stats = eng.stats() if hasattr(eng, "stats") else {}
    del eng
    gc.collect()

    return {
        "peak_allocated_mib": round(peak_mib, 2),
        "token_ids": token_ids,
        "scheduled_arrival_ms": sched_ms,
        "commit_ms": commit_ms,
        "stats": stats,
    }
