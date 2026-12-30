from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from chronoinfer.exact_engine import ExactTwoClockEngine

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

    - "optimized": Bit-exact Piecewise CUDA-Graph engine + Two-Clock Scheduler + exact prefix reuse.
    - "ablation": Same bit-exact Piecewise CUDA-Graph engine + exact prefix reuse, with
      reference FIFO scheduling (isolates the Two-Clock Scheduler).
    """
    if variant == "optimized":
        return ExactTwoClockEngine(context, use_two_clock_scheduler=True, use_graphs=True)
    if variant == "ablation":
        return ExactTwoClockEngine(context, use_two_clock_scheduler=False, use_graphs=True)
    raise ValueError(f"Unsupported variant: {variant!r}")
