"""ATLAS v1.1 Static Verification Compiler & 3-Backend Lowering Engine.

Enforces 7 compile-time safety, mathematical & conflict-resolution gates derived from
the ATLAS Lean 4 proof corpus and empirical audits:
  G1. SINGULARITY_SHIELD         - Protects Guard-105 (L0,L1,L11,L34,L38) / DiT B10-B17
  G2. SUBCRITICAL_GAIN_CAP       - Caps residual/activation gain <= 0.085 unless explicit unsafe_override
  G3. BUDGET_RESERVE_FEASIBILITY - Enforces T81 / AdaptiveClock: w2_step + answer_reserve <= max_tokens
  G4. STATE_FILTER_CONTRACT      - Enforces WBSF0001 orthogonality (Q_P^T U = 0), 0 < rho_cap < 1, 0 < gamma <= 1
  G5. EXACT_MQFR_QUANT_GATE      - Enforces m > F (MQFR > 1.0) for quantization-crossing programs
  G6. CROSS_LAYER_CONFLICT_AUDIT - Detects conflicts across all 7 layers (decode vs replay, ban vs grammar/think_close,
                                   unpinned speculative replay, unguarded CONNECT+RESIDUAL stacking, space-unsafe paths)
  G7. MULTI_BACKEND_LOWERING     - Lowers cleanly into:
                                   (a) Basalt-ATLAS native CLI/GEN/binary plan (with space-safe path sanitization)
                                   (b) Standard OpenAI-compatible API payload (vLLM / llama.cpp / OpenAI)
                                   (c) PyTorch / HuggingFace runtime hook specification
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .parser import parse_atlas
from .validation import validate
from .spec import (
    AtlasProgram,
    CompiledBundle,
    DEFAULT_SUBCRITICAL_GAIN_CAP,
    Diagnostic,
    DIT_KREA2_SINGULARITY_BLOCKS,
    QWEN4_35B_SINGULARITY_LAYERS,
)

THINK_CLOSE_TOKEN_ID = 248069


def sanitize_cli_path(raw_path: str, work_dir: Path | None = None) -> str:
    """Ensure runtime GEN file arguments contain zero spaces (prevents whitespace field splitting)."""
    if not isinstance(raw_path,str) or not raw_path or any(ch in raw_path for ch in "\0\r\n\t"):
        raise ValueError("Unsafe path")
    if work_dir is not None:
        try:
            resolved = Path(raw_path)
            if not resolved.is_absolute():
                resolved = Path(work_dir)/resolved
            rel = os.path.relpath(resolved.resolve(),Path(work_dir).resolve())
            if not any(c.isspace() for c in rel):
                return rel
        except (OSError,ValueError):
            pass
    if any(c.isspace() for c in raw_path):
        raise ValueError("Path has whitespace after relativization, stage the file in the server cwd")
    return raw_path


def compile_program(prog: AtlasProgram, *, work_dir: Path | None = None) -> CompiledBundle:
    diags: list[Diagnostic] = []

    def err(code: str, msg: str) -> None:
        diags.append(Diagnostic("ERROR", code, msg))

    def warn(code: str, msg: str) -> None:
        diags.append(Diagnostic("WARN", code, msg))

    def info(code: str, msg: str) -> None:
        diags.append(Diagnostic("INFO", code, msg))

    try:
        certificates = validate(prog,err,warn)
    except (ValueError,TypeError,KeyError,ArithmeticError,AttributeError) as exc:
        err("INVALID_PARAMETERS",str(exc))
        return CompiledBundle(prog,False,diags,{}, {}, {}, {})

    # --- Decode sanity (Layer 1) ---
    d = prog.decode
    if d.max_tokens <= 0:
        err("DECODE_MAX_TOKENS", f"max_tokens must be positive, got {d.max_tokens}")
    if d.temperature < 0.0:
        err("DECODE_TEMP", f"temperature must be >= 0, got {d.temperature}")
    if not (0.0 < d.top_p <= 1.0):
        err("DECODE_TOP_P", f"top_p must be in (0, 1], got {d.top_p}")
    if not (0.0 <= d.min_p <= 1.0):
        err("DECODE_MIN_P", f"min_p must be in [0, 1], got {d.min_p}")
    if d.repetition_penalty <= 0.0:
        err("DECODE_REP_PENALTY", f"repetition_penalty must be > 0, got {d.repetition_penalty}")

    # Collect flags for cross-layer checks
    has_singularity_guard = any(op.kind == "singularity_guard" for op in prog.weight_precision_ops)
    has_exact_replay = any(p.kind == "exact_replay" for p in prog.runtime_policies)
    has_residual = any(op.kind in ("residual_orth", "caa_add", "dual_axis_gate", "subneuron_pullback") for op in prog.steering_ops)
    has_connect = any(op.kind == "connect_route" for op in prog.topology_ops)

    # --- G1 & G2: Steering (Layer 4) ---
    if prog.arch_family == "dit":
        singularity_set = DIT_KREA2_SINGULARITY_BLOCKS
    elif prog.arch_family == "hybrid-gdn" or "qwen4-35b" in prog.target_model.lower():
        singularity_set = QWEN4_35B_SINGULARITY_LAYERS
    else:
        singularity_set = frozenset({0})  # generic models: protect embedding boundary L0 unless custom guard set
    for op in prog.steering_ops:
        hit_sing = sorted(set(op.layers) & singularity_set)
        if hit_sing and not has_singularity_guard and not op.unsafe_override:
            err(
                "G1_SINGULARITY_SHIELD",
                f"steer.{op.kind} touches singularity layers {hit_sing} without weight.singularity_guard (or unsafe_override=true)",
            )
        if op.kind in ("residual_orth", "caa_add", "dual_axis_gate", "subneuron_pullback","activation_clamp"):
            if abs(op.gain) > DEFAULT_SUBCRITICAL_GAIN_CAP and not op.unsafe_override:
                err(
                    "G2_SUBCRITICAL_GAIN_CAP",
                    f"steer.{op.kind} gain={op.gain} exceeds subcritical cap {DEFAULT_SUBCRITICAL_GAIN_CAP} (set unsafe_override=true to bypass)",
                )
        if op.kind == "dual_axis_gate" and op.deadzone_tau <= 0.0:
            err("G2_DEADZONE_TAU", "steer.dual_axis_gate requires deadzone_tau > 0 (e.g. 0.20) to guarantee benign dormancy")
        if op.kind == "subneuron_pullback" and op.box_clamp_amax <= 0.0:
            err("G2_BOX_CLAMP", "steer.subneuron_pullback requires positive box_clamp_amax (default 2.0)")

    # --- G4: Topology & STATE_FILTER (Layer 5) ---
    for op in prog.topology_ops:
        if op.kind == "state_filter":
            p = op.params
            rho_cap = float(p.get("rho_cap", 1.0))
            if not (0.0 < rho_cap < 1.0):
                err("G4_STATE_FILTER_RHO", f"topo.state_filter requires 0 < rho_cap < 1 for contraction certificate, got {rho_cap}")
            has_pin = bool(p.get("pin_ref"))
            has_erase = bool(p.get("erase_ref"))
            if not (has_pin or has_erase):
                err("G4_STATE_FILTER_EMPTY", "topo.state_filter requires at least one of pin_ref or erase_ref")
            if has_pin and has_erase and not bool(p.get("ortho_verified", False)):
                err("G4_STATE_FILTER_ORTHO", "topo.state_filter combining pin_ref and erase_ref requires ortho_verified=true (Q_P^T U = 0)")
            if has_erase:
                gamma = float(p.get("gamma", 1.0))
                if not (0.0 < gamma <= 1.0):
                    err("G4_STATE_FILTER_GAMMA", f"topo.state_filter erase gamma must be in (0, 1], got {gamma}")
        elif op.kind == "connect_route":
            if has_residual and not op.params.get("gentle_verified", False):
                warn(
                    "G6_CONNECT_RESIDUAL_STACK",
                    "Combining topo.connect_route with residual steering can interact non-additively; verify paired 2x2 factorial or set gentle_verified=true",
                )

    # --- G1 (DiT/Weight) & G5 (Quantization MQFR) (Layer 6) ---
    for op in prog.weight_precision_ops:
        if op.kind in ("lora_mount", "rank_r_edit", "forge_expert", "task_merge"):
            hit_sing = sorted(set(op.layers) & singularity_set)
            if hit_sing and not has_singularity_guard and not op.params.get("unsafe_override", False):
                err(
                    "G1_WEIGHT_SINGULARITY",
                    f"weight.{op.kind} touches singularity layers/blocks {hit_sing} without singularity_guard",
                )
        if op.kind == "precision_upcast":
            mqfr_min = op.params.get("mqfr_min")
            if mqfr_min is not None and float(mqfr_min) <= 1.0:
                err("G5_EXACT_MQFR_FAIL", f"precision_upcast requires Exact MQFR > 1.0 (m > F), got {mqfr_min}")
        if op.kind == "dc_safe_finetune":
            lam_dc = float(op.params.get("lambda_dc", 0.0))
            if lam_dc < 0.0 or lam_dc > 0.25:
                warn("G1_DC_LAMBDA_HIGH", f"dc_safe_finetune lambda_dc={lam_dc} should stay small (<=0.25) to suppress pastel white-wash drift")

    # --- G3 & G6: Runtime Policies (Layer 7) ---
    banned_ids: set[int] = set()
    for r in prog.logit_rules:
        if r.kind == "ban_tokens":
            for tid in r.params.get("token_ids", []):
                banned_ids.add(int(tid))

    for pol in prog.runtime_policies:
        p = pol.params
        if pol.kind == "budget_clock":
            w1 = float(p.get("w1_frac", 0.56))
            w2 = float(p.get("w2_frac", 0.76))
            if not (0.0 < w1 < w2 < 1.0):
                err("G3_CLOCK_ORDER", f"runtime.budget_clock requires 0 < w1_frac < w2_frac < 1, got ({w1}, {w2})")
            if THINK_CLOSE_TOKEN_ID in banned_ids:
                err("G6_BAN_THINK_CLOSE", "logit.ban_tokens bans THINK_CLOSE_ID (248069), conflicting with runtime.budget_clock")
        elif pol.kind == "stateful_gate":
            rho = float(p.get("rho", 0.85))
            theta_arm = float(p.get("theta_arm", 0.35))
            theta_fire = float(p.get("theta_fire", 0.70))
            if not (0.0 < rho < 1.0):
                err("G6_GATE_RHO", f"runtime.stateful_gate requires 0 < rho < 1, got {rho}")
            if not (0.0 < theta_arm < theta_fire):
                err("G6_GATE_THRESHOLDS", f"runtime.stateful_gate requires 0 < theta_arm < theta_fire, got ({theta_arm}, {theta_fire})")
            if not bool(p.get("external_reset_cert", True)):
                err("G6_GATE_RESET_CERT", "runtime.stateful_gate must reject model-text self-reset and require external_reset_cert=true")
        elif pol.kind == "exact_replay":
            if d.temperature > 0.0:
                err("G6_REPLAY_TEMP", f"runtime.exact_replay requires temperature=0.0, got {d.temperature}")
            if d.seed is None:
                err("G6_REPLAY_SEED", "runtime.exact_replay requires explicit integer seed")
            if p.get("expert_cache") in (None, "auto", 0):
                err("G6_REPLAY_CACHE", "runtime.exact_replay requires explicit integer expert_cache (never 'auto') to prevent GPU/CPU rounding drift")
            if float(p.get("prefill_cpu_share", 0.6)) != 0.0:
                err("G6_REPLAY_PREFILL", "runtime.exact_replay requires prefill_cpu_share=0.0")
            if int(p.get("short_read", 1)) != 0:
                err("G6_REPLAY_SHORT_READ", "runtime.exact_replay requires short_read=0")
            if d.speculative_drafter != "none" and bool(p.get("strict_bit_exact_repeat", False)):
                warn(
                    "G6_REPLAY_SPEC_WARN",
                    f"speculative_drafter={d.speculative_drafter} can exhibit rare self-repeat ULP flips; use speculative_drafter='none' and spec_window=0 for 100% bit-exact repeatability",
                )
        elif pol.kind == "seq_mem_emit":
            if int(p.get("key_layer", -1)) < 0 or int(p.get("write_layer", -1)) < 0:
                err("G6_SEQ_MEM_LAYERS", "runtime.seq_mem_emit requires explicit non-negative key_layer and write_layer")

    # Cross-layer logit checks (Layer 2)
    for r in prog.logit_rules:
        if r.kind == "grammar" and banned_ids:
            warn("G6_GRAMMAR_BAN_INTERACTION", "Combining logit.grammar with logit.ban_tokens can over-constrain valid grammar transitions; verify zero dead-ends")
        if r.kind == "cfg" and float(r.params.get("scale", 1.0)) > 4.0 and not r.params.get("spatial_norm", False):
            warn("G1_CFG_OVERSAT", f"High CFG scale={r.params.get('scale')} without spatial_norm=true risks oversaturation (DiT B10-B17 wall)")

    if prog.steering_ops or prog.topology_ops or prog.weight_precision_ops or prog.runtime_policies:
        info("G7_PARTIAL_API", "API projection alone does not implement the complete program")
    # --- Complexity & overhead estimate ---
    edited_layers = sorted(
        set(
            [l for op in prog.steering_ops for l in op.layers]
            + [l for op in prog.topology_ops for l in op.layers]
            + [l for op in prog.weight_precision_ops for l in op.layers]
        )
    )
    n_state_filters = sum(1 for op in prog.topology_ops if op.kind == "state_filter")
    complexity = {
        "per_token_time": "O(L_edit * K * d)" + (" + O(r*(d_k+d_v))" if n_state_filters else ""),
        "context_length_scaling": "Control dispatch only, excludes model attention, search and tool calls",
        "edited_layer_count": len(edited_layers),
        "edited_layers": edited_layers,
        "zero_parameter_bloat": None if any(op.kind in ("lora_mount","rank_r_edit","task_merge") for op in prog.weight_precision_ops) else True,
        "has_exact_replay_contract": has_exact_replay,
    }

    # --- Lowering Target 1: Basalt-ATLAS native runtime plan ---
    replay_pol = next((p.params for p in prog.runtime_policies if p.kind == "exact_replay"), {})
    basalt_cli = [
        "--kv", next((r.params.get("format", "nvfp4") for r in prog.context_rules if r.kind == "kv_quant"), "nvfp4"),
        "--max-context", str(max(8192, d.max_tokens + 2048)),
    ]
    if has_exact_replay:
        basalt_cli += [
            "--reproducible",
            "--adapt-swaps", "0",
            "--short-read", str(int(replay_pol.get("short_read", 0))),
            "--prefill-cpu-share", str(replay_pol.get("prefill_cpu_share", 0)),
            "--expert-cache", str(replay_pol.get("expert_cache", 3072)),
            "--resident-budget-gib", str(replay_pol.get("resident_budget_gib", 4)),
            "--pool-workers", "12",
            "--prompt-cache", "0",
            "--prompt-cache-root", "0",
        ]
    if d.speculative_drafter != "none":
        if d.speculative_drafter == "eagle":
            warn("G7_DRAFTER_UNSUPPORTED","Native profile does not support eagle")
        else:
            basalt_cli += ["--drafter", d.speculative_drafter, "--spec", str(d.spec_window)]
    elif d.spec_window == 0 and has_exact_replay:
        basalt_cli += ["--spec", "0", "--suffix-draft", "0"]

    gen_fields = [f"temperature={d.temperature}", f"top_p={d.top_p}"]
    if d.seed is not None:
        gen_fields.append(f"seed={d.seed}")
    if d.top_k > 0:
        gen_fields.append(f"top_k={d.top_k}")
    if d.min_p > 0.0:
        gen_fields.append(f"min_p={d.min_p}")
    if d.repetition_penalty != 1.0:
        gen_fields.append(f"penalty_repeat={d.repetition_penalty}")
    if d.frequency_penalty:
        gen_fields.append(f"penalty_freq={d.frequency_penalty}")
    if d.presence_penalty:
        gen_fields.append(f"penalty_present={d.presence_penalty}")
    if d.repetition_penalty != 1 or d.frequency_penalty or d.presence_penalty:
        gen_fields.append(f"penalty_last_n={d.penalty_last_n}")
    if d.typical_p < 1.0:
        gen_fields.append(f"typ={d.typical_p}")
    isa_path = prog.metadata.get("wb_isa_path")
    if isa_path:
        try:
            gen_fields.append(f"wb_isa={sanitize_cli_path(isa_path, work_dir)}")
        except ValueError as exc:
            err("G6_UNSAFE_PATH",str(exc))

    basalt_plan = {
        "target": "basalt-atlas",
        "kind": "plan_only",
        "native_unsupported": (["no_repeat_ngram"] if d.no_repeat_ngram else []) +
                              (["stop_tokens"] if d.stop_tokens or d.stop_token_ids else []),
        "certificates": certificates,
        "model": prog.target_model,
        "cli_flags": basalt_cli,
        "gen_fields": gen_fields,
        "binary_artifacts_required": {
            "WBISABK1": bool(prog.steering_ops or any(p.kind in ("budget_clock", "post_close_commit", "seq_mem_emit") for p in prog.runtime_policies)),
            "WBWP0001": any(op.kind in ("forge_expert", "rank_r_edit") for op in prog.weight_precision_ops),
            "WBRB0001": has_connect,
            "WBSF0001": n_state_filters > 0,
        },
        "runtime_policies": [{"kind": p.kind, "params": p.params} for p in prog.runtime_policies],
    }

    # --- Lowering Target 2: Standard OpenAI-compatible API payload ---
    openai_payload: dict[str, Any] = {
        "model": prog.target_model,
        "max_tokens": d.max_tokens,
        "temperature": d.temperature,
        "top_p": d.top_p,
        "frequency_penalty": d.frequency_penalty,
        "presence_penalty": d.presence_penalty,
    }
    if d.seed is not None:
        openai_payload["seed"] = d.seed
    if d.stop_tokens:
        openai_payload["stop"] = d.stop_tokens
    extra_body: dict[str, Any] = {}
    if d.top_k > 0:
        extra_body["top_k"] = d.top_k
    if d.typical_p < 1:
        extra_body["typical_p"] = d.typical_p
    if d.stop_token_ids:
        extra_body["stop_token_ids"] = d.stop_token_ids
    if d.no_repeat_ngram:
        extra_body["no_repeat_ngram_size"] = d.no_repeat_ngram
    if d.min_p > 0.0:
        extra_body["min_p"] = d.min_p
    if d.repetition_penalty != 1.0:
        extra_body["repetition_penalty"] = d.repetition_penalty
    logit_bias: dict[str, float] = {}
    for r in prog.logit_rules:
        if r.kind == "logit_bias":
            for tid, val in (r.params.get("bias_map") or {}).items():
                logit_bias[str(tid)] = float(val)
        elif r.kind == "ban_tokens":
            for tid in r.params.get("token_ids", []):
                logit_bias[str(tid)] = -100.0
        elif r.kind == "grammar":
            fmt = r.params.get("format", "json_schema")
            if fmt == "json_schema":
                openai_payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": r.params.get("name", prog.name), "schema_ref": r.params.get("schema_ref", "")},
                }
            else:
                extra_body["guided_grammar"] = r.params
    if logit_bias:
        openai_payload["logit_bias"] = logit_bias
    for r in prog.context_rules:
        if r.kind == "tool_policy":
            extra_body["atlas_tool_policy"] = r.params
    for pol in prog.runtime_policies:
        if pol.kind == "best_of_n":
            openai_payload["n"] = int(pol.params.get("n", 1))
    if extra_body:
        openai_payload["extra_body"] = extra_body

    # --- Lowering Target 3: PyTorch / HuggingFace hook plan ---
    pytorch_hooks = {
        "target": "pytorch-hf-hooks",
        "runtime_policies": basalt_plan["runtime_policies"],
        "arch_family": prog.arch_family,
        "forward_hooks": [
            {
                "kind": op.kind,
                "layers": op.layers,
                "gain": op.gain,
                "direction_ref": op.direction_ref,
                "norm_preserving": op.norm_preserving,
                "deadzone_tau": op.deadzone_tau,
                "orth_protected_ref": op.orth_protected_ref,
                "box_clamp_amax": op.box_clamp_amax,
                "params": op.params,
            }
            for op in prog.steering_ops
        ],
        "topology_hooks": [{"kind": op.kind, "layers": op.layers, "params": op.params} for op in prog.topology_ops],
        "weight_and_precision_hooks": [{"kind": op.kind, "layers": op.layers, "params": op.params} for op in prog.weight_precision_ops],
        "logit_processors": [{"kind": r.kind, "params": r.params} for r in prog.logit_rules],
        "kv_and_context_hooks": [{"kind": r.kind, "params": r.params} for r in prog.context_rules],
    }

    ok = not any(dg.level == "ERROR" for dg in diags)
    if ok:
        info("COMPILE_OK", f"ATLAS program '{prog.name}' compiled cleanly with {len(diags)} warnings/notes")
    if not ok:
        basalt_plan, openai_payload, pytorch_hooks = {}, {}, {}
    return CompiledBundle(
        program=prog,
        certificates=certificates,
        ok=ok,
        diagnostics=diags,
        complexity_summary=complexity,
        basalt_atlas_plan=basalt_plan,
        openai_api_payload=openai_payload,
        pytorch_hook_plan=pytorch_hooks,
    )


def compile_source(source: str, *, work_dir: Path | None = None) -> CompiledBundle:
    try:
        prog = parse_atlas(source)
    except (ValueError,TypeError,OverflowError,RecursionError) as exc:
        return CompiledBundle(AtlasProgram("Invalid"), False, [Diagnostic("ERROR","PARSE_ERROR",str(exc))], {}, {}, {}, {})
    return compile_program(prog, work_dir=work_dir)
