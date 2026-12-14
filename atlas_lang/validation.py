"""Typed input guards and compositional numeric checks for the ATLAS IR."""
from dataclasses import asdict
from fractions import Fraction
import math
from . import analyzers
from .parser import _KINDS


def int_at_least(v, n=0):
    return type(v) is int and n<=v<=2147483647


def number(v):
    return type(v) in (int,float) and math.isfinite(v)


def ids(a):
    return type(a) is list and all(int_at_least(t) for t in a) and len(set(a))==len(a)


def validate(prog,err,warn):
    d=prog.decode
    cert={}
    def need(value,message):
        if not value:
            raise ValueError(message)
    def walk(value):
        if isinstance(value,dict):
            for x in value.values():
                walk(x)
        elif isinstance(value,list):
            for x in value:
                walk(x)
        elif type(value) is float:
            need(math.isfinite(value),"Nonfinite parameter")
        else:
            need(value is None or type(value) in (int,str,bool),"Invalid parameter type")
    walk(asdict(prog))
    for key in ("max_tokens","top_k","no_repeat_ngram","spec_window"):
        need(int_at_least(getattr(d,key),int(key=="max_tokens")),key)
    for key in ("temperature","top_p","min_p","typical_p","repetition_penalty",
                "frequency_penalty","presence_penalty"):
        need(number(getattr(d,key)),key)
    need(0<d.typical_p<=1 and max(abs(d.frequency_penalty),abs(d.presence_penalty))<=2,
         "Invalid typical_p or penalty")
    need(int_at_least(d.penalty_last_n,1) and d.penalty_last_n<=4096,"penalty_last_n must lie in 1..4096")
    if d.typical_p < 1.0:
        need(1<=d.top_k<=64,"typical sampling requires a top_k between 1 and 64")
    need(d.seed is None or int_at_least(d.seed),"seed")
    need(ids(d.stop_token_ids) and type(d.stop_tokens) is list and
         all(type(t) is str and t for t in d.stop_tokens),"stop tokens")
    need(d.speculative_drafter in ("none","mtp","dflash2","eagle"),"unknown drafter")
    need((d.spec_window==0 and d.speculative_drafter=="none") or
         (d.spec_window>=2 and d.speculative_drafter!="none"),"inconsistent drafter/window")
    need(prog.arch_family in ("transformer-dense","transformer-moe","hybrid-gdn","dit"),"unknown architecture")
    limit=28 if prog.arch_family=="dit" else 40 if "qwen4-35b" in prog.target_model.lower() else 65536
    groups=(("steer",prog.steering_ops),("topo",prog.topology_ops),("weight",prog.weight_precision_ops),
            ("runtime",prog.runtime_policies),("context",prog.context_rules),("logit",prog.logit_rules))
    for group,ops in groups:
        for op in ops:
            need(op.kind in _KINDS[group].split(),"unknown "+group+" operation")
            layers=getattr(op,"layers",[])
            need(ids(layers) and all(t<limit for t in layers),"invalid layer list")
            if group=="steer":
                need(layers and all(number(x) for x in (op.gain,op.deadzone_tau,op.box_clamp_amax)),
                     "steering requires layers and finite numeric parameters")
                need(type(op.unsafe_override) is bool and type(op.norm_preserving) is bool,
                     "invalid steering boolean")
            p=op.params
            for k in ("unsafe_override","ortho_verified","external_reset_cert","gentle_verified",
                      "spatial_norm","trigger_after_think_close","strict_bit_exact_repeat","mtd_rotate"):
                if k in p:
                    need(type(p[k]) is bool,"expected boolean "+k)
            for k in ("rho","theta_arm","theta_fire","gamma","rho_cap","mqfr_min","scale","lambda_dc",
                      "prefill_cpu_share","w1_frac","w2_frac","tolerance"):
                if k in p:
                    need(number(p[k]),"expected finite number "+k)
            for k in ("latency","answer_reserve","think_upper","min_think","short_read","spec_window","vm_delay"):
                if k in p:
                    need(int_at_least(p[k]),"bad "+k)
            if op.kind=="state_filter":
                need(not set(p)-{"pin_ref","erase_ref","head","heads","ortho_verified","rho_cap",
                     "epsilon","gamma","sensor","mode","key","value"},"unknown state filter field")
            if op.kind=="stateful_gate":
                need(not set(p)-{"rho","theta_arm","theta_fire","delta","mtd_rotate","external_reset_cert"},
                     "unknown gate field")
            if op.kind=="state_filter" and (not layers or any(not isinstance(p[k],str) or
                    not p[k].strip() for k in ("pin_ref","erase_ref") if k in p)):
                err("G4_STATE_FILTER_INPUT","state_filter requires explicit layers and valid references")
            if op.kind=="singularity_guard":
                expected="dit_b10_b17_rmsnorm_shield" if prog.arch_family=="dit" else "guard_105"
                need(p.get("profile")==expected,"missing or incompatible guard profile")
                if "blocks" in p:
                    need(ids(p["blocks"]) and set(p["blocks"])==set(range(10,18)) and
                         prog.arch_family=="dit","incomplete or invalid DiT guard")
            if op.kind in ("rank_r_edit","forge_expert","lora_mount","task_merge"):
                need(layers,"missing write layers")
            if op.kind=="precision_upcast":
                if "margins" in p or "bounds" in p:
                    result=analyzers.exact_mqfr(p.get("margins"),p.get("bounds"))
                    cert.setdefault("mqfr",[]).append(result)
                    if not result["ok"]:
                        err("G5_EXACT_MQFR_FAIL",result["reason"])
                    elif "mqfr_min" in p and result["min_ratio_exact"] is not None and (
                            Fraction(str(p["mqfr_min"]))>Fraction(result["min_ratio_exact"])):
                        err("G5_EXACT_MQFR_FAIL","declared MQFR exceeds computed margin")
                elif "mqfr_min" in p:
                    warn("G5_DECLARATION_ONLY","Declared ratio only, no numeric certificate")
                else:
                    err("G5_EXACT_MQFR_FAIL","missing margins and bounds")
            if op.kind=="budget_clock":
                allowed={"budget","w1_frac","w2_frac","answer_reserve","think_upper","min_think","latency","conformal"}
                need(not set(p)-allowed,"unknown clock field")
                B=p.get("budget",d.max_tokens)
                need(int_at_least(B,1) and B<=d.max_tokens,"clock budget exceeds decode limit")
                kwargs=dict(latency=p.get("latency",0),min_think=p.get("min_think",0))
                t,o=p.get("think_upper",0),p.get("answer_reserve",0)
                if "conformal" in p:
                    cfg=p["conformal"]
                    need(isinstance(cfg,dict) and set(cfg)<={"prediction","calibration_actual",
                         "calibration_predictions","scale","coverage"},"bad conformal config")
                    cal=analyzers.conformal_joint_horizon(B,**cfg,**kwargs)
                    cert["conformal"]=cal
                    if not cal["ok"]:
                        err("G3_RESERVE_INFEASIBLE",cal["reason"])
                    else:
                        t=max(t,cal["think_upper"])
                        o=max(o,cal["answer_required"])
                window=analyzers.reserve_window(B,t,o,**kwargs)
                cert["reserve_window"]=window
                gates=[round(Fraction(str(p.get(k,f)))*B) for k,f in (("w1_frac",.56),("w2_frac",.76))]
                cert["vm_gates"]=gates
                if not window["ok"] or not (window["vm_window"][0]<=gates[0]<gates[1]<=window["vm_window"][1]):
                    err("G3_RESERVE_INFEASIBLE","clock gates outside joint window or coincident")
            if op.kind=="so_composition":
                need(not set(p)-{"operators","protected","tolerance","require_commuting"},"unknown rotation field")
                out=analyzers.check_so_composition(**p)
                cert.setdefault("rotations",[]).append(out)
                if not out["ok"]:
                    err("G6_INTERFERENCE",out["reason"])
                elif out["protected_fixed"] is None:
                    warn("G6_PROTECTION_UNSPECIFIED","No protected directions supplied")
            if op.kind=="post_close_commit":
                need(not set(p)-{"commit_steps","trigger_after_think_close","gate_step","slot"},"unknown commit field")
                steps=p.get("commit_steps",16)
                gate=p.get("gate_step",0)
                need(int_at_least(steps,1) and int_at_least(gate) and gate+steps+2<=d.max_tokens and
                     p.get("trigger_after_think_close",True) and int_at_least(p.get("slot",0)) and
                     p.get("slot",0)<5,"post-close clock or slot infeasible")
            if op.kind=="exact_replay":
                allowed={"expert_cache","resident_budget_gib","prefill_cpu_share","short_read",
                         "strict_bit_exact_repeat","require_zero_noop_drift","pool_workers","adapt_swaps",
                         "prompt_cache","prompt_cache_root","spec"}
                need(not set(p)-allowed,"unknown replay field")
                pins={"expert_cache":3072,"resident_budget_gib":4,"pool_workers":12,"adapt_swaps":0,
                      "prompt_cache":0,"prompt_cache_root":0,"spec":0}
                if any(not int_at_least(p.get(k,x)) or p.get(k,x)!=x for k,x in pins.items()):
                    err("G6_REPLAY_CACHE","invalid frozen scalar replay profile")
                if d.spec_window or d.speculative_drafter!="none":
                    err("G6_REPLAY_SPEC","exact replay requires scalar decoding")
                if any(q.kind=="prefix_cache" and q.params.get("enabled",True) for q in prog.context_rules):
                    err("G6_REPLAY_CACHE","prefix cache conflicts with exact replay")
            if op.kind=="seq_mem_emit":
                need(not set(p)-{"key_layer","write_layer","vm_delay","max_steps","slot","bank_ref","values_ref","sequence_ref"},
                     "unknown sequence field")
                if not all(int_at_least(p.get(k)) and p[k]<limit for k in ("key_layer","write_layer")) or p.get("vm_delay",2)!=2:
                    err("G6_SEQ_MEM_LAYERS","require valid key/write layers and two-step VM delay")
                if "slot" in p:
                    need(int_at_least(p["slot"]) and p["slot"]<5,"invalid sequence slot")
                if "max_steps" in p:
                    need(int_at_least(p["max_steps"],1) and p["max_steps"]<=d.max_tokens-2,"bad sequence length")
            if op.kind in ("best_of_n","self_consistency"):
                need(int_at_least(p.get("n"),1),"bad sample count")
            if op.kind in ("ban_tokens","allow_tokens"):
                need(ids(p.get("token_ids")) and p["token_ids"],"bad token set")
            if op.kind=="logit_bias":
                m=p.get("bias_map")
                need(isinstance(m,dict) and m and all(str(k).isdigit() and str(int(k))==str(k) and
                     number(x) and abs(x)<=100 for k,x in m.items()) and len(set(map(str,m)))==len(m),
                     "bad logit_bias")
            if op.kind=="tool_policy":
                for k in ("allow","deny"):
                    need(type(p.get(k,[])) is list and all(type(x) is str and x for x in p.get(k,[])),"bad tool list")
                need(not set(p.get("allow",[])) & set(p.get("deny",[])),"tool in both allow and deny")
    needs_close=any(q.kind in ("budget_clock","post_close_commit") for q in prog.runtime_policies)
    for r in prog.logit_rules:
        if needs_close and ((r.kind=="allow_tokens" and 248069 not in r.params["token_ids"]) or
                            (r.kind=="ban_tokens" and 248069 in r.params["token_ids"])):
            err("G6_BAN_THINK_CLOSE","think-close token masked")
    if needs_close and (248069 in d.stop_token_ids or "</think>" in d.stop_tokens):
        err("G6_BAN_THINK_CLOSE","stop condition precludes an answer")
    denied=set()
    allowed=None
    for r in prog.logit_rules:
        if r.kind=="ban_tokens":
            denied.update(r.params["token_ids"])
        if r.kind=="allow_tokens":
            mask=set(r.params["token_ids"])
            allowed=mask if allowed is None else allowed & mask
    if allowed is not None and not (allowed-denied):
        err("G6_EMPTY_SUPPORT","token masks exclude every allowed token")
    if any(r.kind=="logit_bias" and any(int(k) in denied for k in r.params["bias_map"]) for r in prog.logit_rules):
        err("G6_MASK_BIAS_CONFLICT","explicit bias also assigned to banned token")
    slots=[op.params.get("slot",0) for op in prog.runtime_policies if op.kind in ("seq_mem_emit","post_close_commit")]
    if len(slots)!=len(set(slots)):
        err("G6_SLOT_COLLISION","use distinct slots for commit and sequence memory")
    return cert
