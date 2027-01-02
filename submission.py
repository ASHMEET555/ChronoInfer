from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chronoinfer.s5_engine import ChronoInferS5Engine, S5Config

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
    """Create a fresh bit-exact Session 5 ChronoInfer engine for the requested variant.

    - "optimized": Bit-exact multi-row CUDA GEMV (B=1..8) + piecewise CUDA graphs +
      preallocated KV with FP32 decode shadow + Triton fused elementwise ops +
      cost-aware starvation-free two-clock scheduler + 128-aligned replay-local prefix cache.
    - "ablation": Identical engine with `use_exact_batched_gemv=False` (sequential B=1 decode
      graphs), isolating the custom bit-exact multi-row CUDA GEMV kernel.
    """
    if variant == "optimized":
        return ChronoInferS5Engine(context, config=S5Config(use_exact_batched_gemv=True))
    if variant == "ablation":
        return ChronoInferS5Engine(context, config=S5Config(use_exact_batched_gemv=False))
    raise ValueError(f"Unsupported variant: {variant!r}")
