from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EngineConfig:
    """Configuration flags for ChronoInfer optimizations and ablations."""

    # Core execution architecture
    use_packed_hybrid: bool = True
    use_selective_lm_head: bool = True

    # Two-clock adaptive scheduler
    use_adaptive_budget: bool = True
    idle_prefill_budget: int = 512
    busy_step_token_cap: int = 160
    busy_min_prefill_budget: int = 96
    fixed_prefill_budget: int = 128
    use_srpf_scheduling: bool = True
    aging_weight_tokens_per_step: int = 32
    max_prefill_reqs_per_step: int = 8

    # Prefix KV-cache reuse (strictly replay-local)
    use_prefix_cache: bool = True
    prefix_block_size: int = 16
    prefix_max_tokens: int = 4096
    prefix_store_when_decoding: bool = False
    prefix_store_on_finish_max_len: int = 512

    # Verified n-gram speculative decoding
    use_speculative: bool = True
    spec_max_draft: int = 7
    spec_ngram_size: int = 4
    spec_only_when_no_prefill: bool = False

    # KV arena management
    arena_initial_capacity: int = 8192
    compact_dead_threshold: int = 1536

    # Numerical safety safeguards
    use_margin_guard: bool = False
    guard_final_prefill: bool = False
    guard_decode: bool = False
    guard_speculative: bool = False
    guard_mode: str = "fast_b1"  # "fast_b1" or "full_oracle"
    margin_guard_threshold: float = 0.05
    prefill_margin_threshold: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)


def default_optimized_config() -> EngineConfig:
    """Default optimized ChronoInfer configuration."""
    return EngineConfig()


def default_ablation_config() -> EngineConfig:
    """Official ablation: disables unified packed hybrid decode+prefill forwarding.

    Runs decode and prefill as separate forward passes while keeping the preallocated
    KV arena, adaptive two-clock scheduler, selective LM head, prefix cache, and
    verified n-gram speculation intact, isolating the hybrid packing mechanism.
    """
    return EngineConfig(use_packed_hybrid=False)
