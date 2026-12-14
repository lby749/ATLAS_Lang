"""ATLAS v1.1 Unified Intermediate Representation (7-Layer LLM & DiT Control Taxonomy).

Unifies mainstream LLM/DiT control mechanisms with zero-gradient white-box primitives:
  Layer 1: Decode / Sampling (temperature, top_p, top_k, min_p, repetition/frequency/presence penalties, stop, seed, spec)
  Layer 2: Logit / Grammar / Guidance (logit_bias, ban/allow masks, JSON/GBNF/regex grammar, CFG/CFGNorm, DoLa, W_U depollution)
  Layer 3: Context / KV-Cache / Tools (system guard, KV sink pin, sliding/H2O eviction, KV quant, tool allow/deny & retry policy)
  Layer 4: Representation & Activation Steering (CAA/ActAdd, directional ablation, norm-preserving steering, dual-axis deadzone, subneuron clamp)
  Layer 5: Attention, MoE Routing & Recurrent State (head scale/ablate, RoPE/YaRN, CONNECT 256E valve, STATE_FILTER WBSF0001)
  Layer 6: Weight, Adapter & Precision (LoRA/DoRA mount, ROME/MEMIT/TIES, zero-bloat dormant expert forge, singularity guard, Fluid-Mantissa upcast)
  Layer 7: Runtime Search, Memory & Stateful Policies (Best-of-N, self-consistency, FORK_VERIFY, BUDGET_CLOCK, STATEFUL_GATE+MTD, SEQ_MEM_EMIT, EXACT_REPLAY)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Protected singularity modules verified on Qwen4-35B-A3B (Guard-105) and FLUX Krea 2 DiT
QWEN4_35B_SINGULARITY_LAYERS = frozenset({0, 1, 11, 34, 38})
DIT_KREA2_SINGULARITY_BLOCKS = frozenset(range(10, 18))  # B10..B17
DEFAULT_SUBCRITICAL_GAIN_CAP = 0.085


@dataclass
class DecodeConfig:
    """Layer 1: Standard & deterministic decoding controls."""
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    typical_p: float = 1.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    penalty_last_n: int = 64
    no_repeat_ngram: int = 0
    seed: int | None = 42
    stop_tokens: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    speculative_drafter: str = "none"  # none | dflash2 | mtp | eagle
    spec_window: int = 0


@dataclass
class LogitRule:
    """Layer 2: Logit bias, vocabulary masks, grammar constraints, CFG & W_U depollution."""
    kind: str  # logit_bias | ban_tokens | allow_tokens | grammar | cfg | contrastive_decode | wu_depollute
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextRule:
    """Layer 3: Prompt boundary, KV-cache tier/pin/eviction & tool-calling guardrails."""
    kind: str  # system_guard | kv_pin | kv_evict | kv_quant | prefix_cache | tool_policy
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SteeringOp:
    """Layer 4: Mainstream activation steering (CAA, ActAdd, ablate_dir) + white-box RESIDUAL/ACTIVATION."""
    kind: str  # caa_add | ablate_dir | residual_orth | dual_axis_gate | subneuron_pullback | activation_clamp
    layers: list[int] = field(default_factory=list)
    gain: float = 0.0
    direction_ref: str = ""
    norm_preserving: bool = True
    orth_protected_ref: str = ""
    box_clamp_amax: float = 2.0
    deadzone_tau: float = 0.0
    unsafe_override: bool = False
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TopologyOp:
    """Layer 5: Attention heads, MoE router CONNECT, and GDN/SSM STATE_FILTER (WBSF0001)."""
    kind: str  # attn_head_scale | attn_head_ablate | rope_scale | connect_route | state_filter
    layers: list[int] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class WeightPrecisionOp:
    """Layer 6: LoRA/DoRA, ROME/MEMIT, zero-bloat expert forge, singularity guard & Fluid-Mantissa upcast."""
    kind: str  # lora_mount | task_merge | rank_r_edit | forge_expert | singularity_guard | precision_upcast | dc_safe_finetune
    layers: list[int] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuntimePolicy:
    """Layer 7: Search, verification, budget clocks, stateful security gates, sequence memory & replay contract."""
    kind: str  # best_of_n | self_consistency | fork_verify | budget_clock | post_close_commit | stateful_gate | seq_mem_emit | exact_replay
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AtlasProgram:
    """Complete compiled/parsed AST of an ATLAS (.atl) control program."""
    name: str
    target_model: str = "generic-llm"
    arch_family: str = "transformer-moe"  # transformer-dense | transformer-moe | hybrid-gdn | dit
    version: str = "1.1"
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    logit_rules: list[LogitRule] = field(default_factory=list)
    context_rules: list[ContextRule] = field(default_factory=list)
    steering_ops: list[SteeringOp] = field(default_factory=list)
    topology_ops: list[TopologyOp] = field(default_factory=list)
    weight_precision_ops: list[WeightPrecisionOp] = field(default_factory=list)
    runtime_policies: list[RuntimePolicy] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Diagnostic:
    level: str  # ERROR | WARN | INFO
    code: str
    message: str


@dataclass
class CompiledBundle:
    program: AtlasProgram
    ok: bool
    diagnostics: list[Diagnostic]
    complexity_summary: dict[str, Any]
    basalt_atlas_plan: dict[str, Any]
    openai_api_payload: dict[str, Any]
    pytorch_hook_plan: dict[str, Any]
    certificates: dict[str, Any] = field(default_factory=dict)
