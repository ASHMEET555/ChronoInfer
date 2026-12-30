from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chronoinfer.exact_engine import ExactConfig, ExactTwoClockEngine

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Create a fresh bit-exact ChronoInfer engine for the requested variant.

    - "optimized": Bit-exact Piecewise CUDA-Graph engine + Triton fused elementwise ops +
      preallocated KV with FP32 decode shadow + general age/cost-aware two-clock scheduler +
      128-aligned replay-local KV prefix reuse (no identical-prompt output caching).
    - "ablation": Identical bit-exact execution engine with reference FIFO scheduling
      (isolates the two-clock scheduler).
    """
    if variant == "optimized":
        return ExactTwoClockEngine(context, config=ExactConfig(use_two_clock_scheduler=True))
    if variant == "ablation":
        return ExactTwoClockEngine(context, config=ExactConfig(use_two_clock_scheduler=False))
    raise ValueError(f"Unsupported variant: {variant!r}")
