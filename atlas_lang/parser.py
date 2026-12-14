"""ATLAS v1.1 (.atl) DSL Parser with legacy WB-Lang (.wbl) compatibility.

Clean, human-readable declarative syntax supporting all 7 control layers:
  program MyController {
      target "Qwen4-35B-A3B" arch="hybrid-gdn";
      decode { max_tokens=5120; temperature=0.0; min_p=0.0; repetition_penalty=1.0; seed=42; }
      logit.grammar { format="json_schema"; schema_ref="answer.schema.json"; }
      logit.wu_depollute { layers=[39]; targets=["or","或"]; }
      context.kv_pin { sink_tokens=4; system_pin=true; }
      context.tool_policy { allow=["read_file","search"]; max_dup=0; }
      steer.caa_add { layers=[18,19,20]; dir="std.atlas/concise"; gain=0.05; norm_preserving=true; }
      steer.ablate_dir { layers=[15..25]; dir="std.atlas/sycophancy"; }
      steer.dual_axis_gate { layers=[25,31]; concept="harm"; intent="bypass"; tau=0.20; gain=0.075; }
      topo.connect_route { layers=[25]; expert=224; bias=1.2; }
      topo.state_filter { layers=[25]; head=0; pin_ref="PK"; erase_ref="UK"; ortho_verified=true; rho_cap=0.999999; gamma=1.0; }
      weight.lora_mount { path="adapters/domain.safetensors"; scale=0.8; layers=[4..28]; }
      weight.singularity_guard { profile="guard_105"; }
      weight.precision_upcast { mode="fluid_mantissa_q8"; mqfr_min=1.15; }
      runtime.budget_clock { budget=5120; w1_frac=0.56; w2_frac=0.76; answer_reserve=640; }
      runtime.stateful_gate { rho=0.85; delta=0.05; theta_arm=0.35; theta_fire=0.70; mtd_rotate=true; }
      runtime.exact_replay { expert_cache=3072; prefill_cpu_share=0.0; short_read=0; require_zero_noop_drift=true; }
  }
"""
from __future__ import annotations

import ast
import re
from typing import Any

from .spec import (
    AtlasProgram,
    ContextRule,
    DecodeConfig,
    LogitRule,
    RuntimePolicy,
    SteeringOp,
    TopologyOp,
    WeightPrecisionOp,
)

def _strip_comments(src: str) -> str:
    # Keep strings intact while stripping // and # line comments outside quotes
    out_lines: list[str] = []
    for ln in src.splitlines():
        in_str = False
        qchar = ""
        cut = len(ln)
        i = 0
        while i < len(ln):
            ch = ln[i]
            if in_str:
                if ch == "\\" and i + 1 < len(ln):
                    i += 2
                    continue
                if ch == qchar:
                    in_str = False
            else:
                if ch in ('"', "'"):
                    in_str = True
                    qchar = ch
                elif ch == "#" or (ch == "/" and i + 1 < len(ln) and ln[i + 1] == "/"):
                    cut = i
                    break
            i += 1
        out_lines.append(ln[:cut])
    return "\n".join(out_lines)


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ALIASES = {
    "RESIDUAL":"steer.residual_orth", "ACTIVATION":"steer.activation_clamp",
    "CONNECT":"topo.connect_route", "STATE_FILTER":"topo.state_filter",
    "WEIGHT":"weight.forge_expert", "PRECISION":"precision.precision_upcast",
    "BUDGET_CLOCK":"runtime.budget_clock", "POST_CLOSE_COMMIT":"runtime.post_close_commit",
    "STATEFUL_GATE":"runtime.stateful_gate", "SEQ_MEM_EMIT":"runtime.seq_mem_emit",
    "EXACT_REPLAY":"runtime.exact_replay", "steer.actadd":"steer.caa_add",
    "steer.caa":"steer.caa_add", "weight.rome":"weight.rank_r_edit",
    "weight.memit":"weight.rank_r_edit", "weight.lora":"weight.lora_mount",
    "precision.upcast":"precision.precision_upcast"
}
_KINDS = {
    "logit":"logit_bias ban_tokens allow_tokens grammar cfg contrastive_decode wu_depollute",
    "context":"system_guard kv_pin kv_evict kv_quant prefix_cache tool_policy",
    "steer":"caa_add ablate_dir residual_orth dual_axis_gate subneuron_pullback activation_clamp",
    "topo":"attn_head_scale attn_head_ablate rope_scale connect_route state_filter",
    "weight":"lora_mount task_merge rank_r_edit forge_expert singularity_guard precision_upcast dc_safe_finetune",
    "precision":"precision_upcast",
    "runtime":"best_of_n self_consistency fork_verify budget_clock post_close_commit stateful_gate seq_mem_emit exact_replay so_composition",
}


def _segments(text, separators):
    """Split only at balanced depth zero. Match bracket types, not just depth."""
    quote = None
    escape = False
    stack = []
    start = 0
    for i,ch in enumerate(text):
        if quote:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
        elif ch in ("'",'"'):
            quote = ch
        elif ch in "([{":
            stack.append({"(":")","[":"]","{":"}"}[ch])
        elif ch in ")]}":
            if not stack or ch != stack.pop():
                raise ValueError(f"Mismatched delimiter at offset {i}")
            if not stack and ch == "}" and "}" in separators:
                yield text[start:i+1].strip()
                start = i+1
        elif not stack and ch in separators:
            yield text[start:i].strip()
            start = i+1
    if stack or quote:
        raise ValueError("Unclosed string or block")
    yield text[start:].strip()


def _expand_range(raw):
    m=re.fullmatch(r"(\d+)\s*\.\.\s*(\d+)",raw)
    if not m:
        raise ValueError(f"Malformed range {raw}")
    a,b=map(int,m.groups())
    if not 0<=a<=b<65536:
        raise ValueError("Layer range out of bounds")
    return list(range(a,b+1))


def _parse_layers(v):
    if isinstance(v,str):
        v=_expand_range(v)
    if type(v) is int:
        v=[v]
    if not isinstance(v,list) or not v or any(type(x) is not int or not 0<=x<65536 for x in v):
        raise ValueError("Expected a nonempty list of nonnegative layer IDs")
    if len(set(v))!=len(v):
        raise ValueError("Duplicate layer ID")
    return v


def _parse_value(s):
    import math
    s=s.strip()
    if not s:
        raise ValueError("Missing assignment value")
    choices={"true":True,"false":False,"none":None,"null":None}
    if s.lower() in choices:
        return choices[s.lower()]
    if s.startswith("[") and s.endswith("]"):
        if not s[1:-1].strip():
            return []
        res=[]
        for part in _segments(s[1:-1],","):
            if re.fullmatch(r"\d+\s*\.\.\s*\d+",part):
                res.extend(_expand_range(part))
            else:
                res.append(_parse_value(part))
            if len(res)>65536:
                raise ValueError("List exceeds static limit")
        return res
    if re.fullmatch(r"\d+\s*\.\.\s*\d+",s):
        return _expand_range(s)
    if re.fullmatch(_NAME,s) and s.lower() not in ("nan","inf","infinity"):
        return s
    if s.startswith("{") and s.endswith("}"):
        obj={}
        if s[1:-1].strip():
            for part in _segments(s[1:-1],","):
                pair=list(_segments(part,":"))
                if len(pair)!=2:
                    raise ValueError("Invalid map entry")
                k=_parse_value(pair[0])
                if type(k) not in (str,int) or k in obj:
                    raise ValueError("Duplicate or invalid map key")
                obj[k]=_parse_value(pair[1])
        return obj
    try:
        val=ast.literal_eval(s)
    except (ValueError,SyntaxError) as exc:
        raise ValueError(f"Invalid ATLAS literal: {s[:90]}") from exc
    if type(val) not in (int,float,str) or type(val) is float and not math.isfinite(val):
        raise ValueError("Expected a finite number or string")
    if isinstance(val,str) and not re.fullmatch(r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')''',s):
        raise ValueError("Only single string literals are supported")
    return val


def _body(text):
    result={}
    for s in _segments(text,";\n"):
        if not s:
            continue
        k,sep,raw=s.partition("=")
        k=k.strip()
        if not sep or not re.fullmatch(_NAME,k) or k in result:
            raise ValueError(f"Duplicate or invalid field: {k}")
        result[k]=_parse_value(raw)
    return result


def _alias(d,k,other):
    if other in d:
        if k in d:
            raise ValueError(f"Conflicting fields: {k} and {other}")
        d[k]=d.pop(other)


def parse_atlas(source: str) -> AtlasProgram:
    clean=_strip_comments(source.lstrip("\ufeff")).strip()
    chunks=[x for x in _segments(clean,";\n}") if x]
    if not chunks:
        raise ValueError("Empty ATLAS source")
    match=re.fullmatch(r"(?:program|atlas)\s+([A-Za-z_][A-Za-z0-9_-]*)\s*\{(.*)\}",chunks[0],re.S)
    prog=AtlasProgram(name=match[1] if match else "UnnamedAtlasProgram")
    if match:
        if len(chunks)!=1:
            raise ValueError("Trailing text after program")
        chunks=[x for x in _segments(match[2],";\n}") if x]
    if not chunks:
        raise ValueError("Empty ATLAS program")
    singles=set()
    for chunk in chunks:
        if chunk.startswith("target "):
            m=re.fullmatch(r'target\s+"([^"\n]+)"(?:\s+arch\s*=\s*"([^"\n]+)")?',chunk)
            if not m or "target" in singles:
                raise ValueError("Duplicate or invalid target")
            singles.add("target")
            prog.target_model=m[1]
            if m[2]:
                prog.arch_family=m[2]
            continue
        name,sep,tail=chunk.partition("{")
        if not sep or not tail.endswith("}"):
            raise ValueError(f"Expected a block: {chunk[:64]}")
        original=name.strip()
        head=_ALIASES.get(original,original)
        kv=_body(tail[:-1])
        if head in ("decode","meta","runtime.budget_clock","runtime.exact_replay",
                    "runtime.post_close_commit","runtime.stateful_gate","weight.singularity_guard",
                    "logit.grammar","context.kv_quant","context.tool_policy"):
            if head in singles:
                raise ValueError(f"Duplicate block {head}")
            singles.add(head)
        if head=="decode":
            if set(kv)-set(DecodeConfig.__dataclass_fields__):
                raise ValueError("Unknown decode field")
            prog.decode=DecodeConfig(**kv)
            continue
        if head=="meta":
            prog.metadata.update(kv)
            continue
        layer,_,kind=head.partition(".")
        if layer not in _KINDS or kind not in _KINDS[layer].split():
            raise ValueError(f"Unknown ATLAS operation {head}")
        if layer=="logit":
            prog.logit_rules.append(LogitRule(kind,kv))
        elif layer=="context":
            prog.context_rules.append(ContextRule(kind,kv))
        elif layer=="runtime":
            prog.runtime_policies.append(RuntimePolicy(kind,kv))
        else:
            _alias(kv,"layers","layer")
            if "blocks" in kv and kind!="singularity_guard":
                _alias(kv,"layers","blocks")
            layers=_parse_layers(kv.pop("layers")) if "layers" in kv else []
            if layer=="steer":
                for k,other in (("gain","alpha"),("dir","direction"),("tau","deadzone_tau")):
                    _alias(kv,k,other)
                prog.steering_ops.append(SteeringOp(kind,layers,kv.pop("gain",0.0),
                    kv.pop("dir",""),kv.pop("norm_preserving",True),kv.pop("orth_protected",""),
                    kv.pop("box_clamp_amax",2.0),kv.pop("tau",0.0),kv.pop("unsafe_override",False),kv))
            elif layer=="topo":
                prog.topology_ops.append(TopologyOp(kind,layers,kv))
            else:
                if original in ("weight.rome","weight.memit"):
                    kv["method"]=original.split(".")[1]
                prog.weight_precision_ops.append(WeightPrecisionOp(kind,layers,kv))
    return prog
