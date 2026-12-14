"""Numerical oracles, hostile parser cases and end-to-end CLI tests."""
from __future__ import annotations
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import atlas_lang as at

R=[[0,-1,0],[1,0,0],[0,0,1]]
S=[[1,0,0],[0,0,-1],[0,1,0]]
E=[[1,0,0],[0,1,0],[0,0,1]]
REPLAY="EXACT_REPLAY { expert_cache=3072; prefill_cpu_share=0; short_read=0; }"


class TestNumeric(unittest.TestCase):
    def test_mqfr_strict_boundary_and_zero_bound(self):
        self.assertFalse(at.exact_mqfr([1],[1])["ok"])
        self.assertFalse(at.exact_mqfr([0],[0])["ok"])
        self.assertTrue(at.exact_mqfr([1],[0])["ok"])
        self.assertTrue(at.exact_mqfr([2**60+1],[2**60])["ok"])
        self.assertEqual(at.exact_mqfr([.4,.3],[.1,.2])["min_ratio_exact"],"3/2")

    def test_mqfr_adversarial_inputs(self):
        for m,f in (([1],[-1]),([True],[0]),([],[]),([1],[0,2]),([math.inf],[0]),
                    ([1],[math.nan]),("12",[3]),(None,[]),([1e300],[1e300])):
            self.assertFalse(at.exact_mqfr(m,f)["ok"])

    def test_mqfr_bruteforce_integers(self):
        for m,f in itertools.product(range(-3,9),range(9)):
            exact=all(m+e>0 for e in range(-f,f+1))
            self.assertEqual(exact,at.exact_mqfr([m],[f])["ok"])

    def test_window_bruteforce(self):
        for B,T,O,L in itertools.product(range(1,14),range(10),range(9),range(4)):
            legal=[j for j in range(B) if T<=j+3 and j+3+L+O<=B]
            cert=at.reserve_window(B,T,O,L)
            self.assertEqual(cert["ok"],bool(legal))
            if legal:
                self.assertEqual(cert["vm_window"],[min(legal),max(legal)])
                self.assertEqual(cert["think_cap"],[min(legal)+3,max(legal)+3])
            else:
                self.assertEqual(cert["status"],"INFEASIBLE")

    def test_infeasible_reference_windows_and_closed_endpoint(self):
        self.assertEqual(at.reserve_window(5120,4178,1337)["deficit"],395)
        self.assertEqual(at.reserve_window(5120,4662,1492)["deficit"],1034)
        self.assertEqual(at.reserve_window(6144,2400,3359,200)["vm_window"],[2397,2582])
        self.assertEqual(at.reserve_window(8,3,4,1)["vm_window"],[0,0])
        for b in (False,None,-1,0,1.4):
            self.assertFalse(at.reserve_window(b,1,0)["ok"])

    def test_joint_conformal_rank_and_censoring(self):
        f=at.conformal_joint_horizon
        obs=[[10+i,20+2*i] for i in range(18)]+[None]
        z=f(100,[10,20],[[10,20]]*19,obs,[1,2],.90)
        self.assertEqual((z["rank"],z["finite"],z["quantile"]),(18,18,"17"))
        self.assertEqual(z["think_cap"],[27,46])
        self.assertFalse(f(100,[10,20],[[10,20]]*19,obs,[1,2],.95)["ok"])
        self.assertFalse(f(100,[10,20],[[10,20]],[[1,2]],coverage=.9)["ok"])

    def test_joint_conformal_max_not_two_separate_quantiles(self):
        z=at.conformal_joint_horizon(100,[10,10],[[10,10]]*3,[[15,10],[10,19],[11,11]],coverage=.5)
        self.assertEqual(z["quantile"],"5")
        for scale in ((1,0),[None,1],(-1,1),[1]):
            self.assertFalse(at.conformal_joint_horizon(12,[1,1],[[0,0]],[[1,2]],scale,.5)["ok"])

    def test_so_order_and_protected_span_are_distinct(self):
        result=at.check_so_composition([R,S])
        self.assertTrue(result["so_valid"])
        self.assertFalse(result["commute"])
        self.assertTrue(at.check_so_composition([R,S],require_commuting=False)["ok"])
        self.assertTrue(at.check_so_composition([R,E],[[0,0,2]])["ok"])
        self.assertFalse(at.check_so_composition([R,E],[[1,0,0]])["ok"])
        # A cancelled final rotation still moves a protected axis in the prefix.
        self.assertFalse(at.check_so_composition([R,np.transpose(R)],[[1,0,0]])["ok"])

    def test_rotations_reject_shear_reflection_nan_and_degenerate(self):
        for op in ([[1,2],[0,1]],[[1,0],[0,-1]],[[1,0],[0,math.nan]],[],[[1],[1]]):
            self.assertFalse(at.check_so_composition([op])["ok"])
        self.assertFalse(at.check_so_composition([R],[[0,0,0]])["ok"])
        self.assertFalse(at.check_so_composition([R],tolerance=1)["ok"])


class TestHardening(unittest.TestCase):
    def rejects(self,source):
        result=at.compile_source(source)
        self.assertFalse(result.ok,source)
        self.assertEqual((result.basalt_atlas_plan,result.openai_api_payload,result.pytorch_hook_plan),({},{},{}))
        self.assertTrue(any(x.level=="ERROR" for x in result.diagnostics))

    def test_bad_syntax(self):
        for s in ('', 'program P {}','program P { decode {temperature=0; }',
                  'decode { max_tokens=[2); }','decode { seed=42;seed=43; }',
                  'target "abc" broken;', 'program P {decode{}} program Q{decode{}}',
                  'decode{max_tokens=9} decode{max_tokens=10}', 'runtime.typo{}',
                  'decode{temprature=0}', 'decode{max_tokens=10 seed=1}',
                  'logit.logit_bias {bias_map={1:7,1:9}}',
                  'RESIDUAL{layer=10;layers=[10]}','meta{url="bad}'):
            self.rejects(s)

    def test_ranges_and_literals(self):
        for n in ('[7..1]','[1..99999999]','[-1]','[true]','[1,1]','[1.5]','[1,,2]'):
            self.rejects("RESIDUAL{layers="+n+"}")
        for val in ("1e400","nan","false",'"0.1"'):
            self.rejects("RESIDUAL{layer=2;gain="+val+"}")
        self.rejects('RESIDUAL{layer=2;unsafe_override="false";gain=3}')
        self.rejects('decode{max_tokens=true}')
        self.rejects('decode{top_k=-1}')
        self.rejects('decode{typical_p=0}')

    def test_nested_literals_and_comment_quotes(self):
        s='program P { meta { url="https://example/#t;{x}"; obj={"a":[true,false,null]}; } // x\n RESIDUAL {layers=[2..4,8]}}'
        prog=at.parse_atlas(s)
        self.assertEqual(prog.metadata["obj"]["a"],[True,False,None])
        self.assertEqual(prog.metadata["url"],"https://example/#t;{x}")
        self.assertEqual(prog.steering_ops[0].layers,[2,3,4,8])

    def test_numeric_checks_reach_compiler(self):
        self.rejects("PRECISION{margins=[1];bounds=[1];mqfr_min=9}")
        self.rejects("PRECISION{margins=[2];bounds=[1];mqfr_min=3}")
        self.rejects("runtime.so_composition {operators="+json.dumps([R,S])+"}")
        self.rejects("BUDGET_CLOCK{budget=4096;think_upper=3500;answer_reserve=900}")
        prog='BUDGET_CLOCK { conformal={"prediction":[100,50],"calibration_predictions":[[1,1]],"calibration_actual":[[2,2]],"coverage":0.5}; }'
        b=at.compile_source(prog)
        self.assertTrue(b.ok,b.diagnostics)
        self.assertEqual(b.certificates["conformal"]["quantile"],"1")

    def test_replay_conflicts(self):
        self.rejects("decode{speculative_drafter=dflash2;spec_window=8}"+REPLAY)
        self.rejects(REPLAY.replace("3072","4096"))
        self.rejects(REPLAY.replace("short_read","short_reed"))
        self.rejects("context.prefix_cache{enabled=true}"+REPLAY)
        self.rejects("runtime.budget_clock{} logit.allow_tokens{token_ids=[1,2]}")
        self.rejects('decode{stop_tokens=["</think>"]} BUDGET_CLOCK{}')
        self.rejects('POST_CLOSE_COMMIT{slot=1} SEQ_MEM_EMIT{key_layer=2;write_layer=3;slot=1}')
        self.rejects("context.tool_policy{allow=['a'];deny=['a']}")
        self.rejects('target "Qwen4-35B-A3B"; RESIDUAL{layers=[40]}')
        self.rejects('target "FLUX" arch="dit";logit.cfg{spatial_norm=true}weight.lora_mount{layers=[11]}')

    def test_plans_and_legacy_aliases(self):
        obj=at.compile_source("steer.actadd{layer=5}weight.rome{layer=4}"+REPLAY)
        self.assertTrue(obj.ok,obj.diagnostics)
        self.assertEqual(obj.program.version,"1.1")
        cli=obj.basalt_atlas_plan["cli_flags"]
        self.assertEqual(cli[cli.index("--pool-workers")+1],"12")
        self.assertIn("temperature=0.0",obj.basalt_atlas_plan["gen_fields"])

    def test_no_silent_path_retarget(self):
        self.rejects('meta{wb_isa_path="missing folder/prog.json"}')
        self.rejects('meta{wb_isa_path="ab\\tcd"}')
        with self.assertRaises(ValueError):
            at.sanitize_cli_path("foo dir/file name.json",ROOT)

    def test_native_penalty_spelling(self):
        d='decode{repetition_penalty=1.1;frequency_penalty=0.25;presence_penalty=0.4;top_k=20;typical_p=0.8}'
        b=at.compile_source(d)
        self.assertTrue(b.ok,b.diagnostics)
        fields=b.basalt_atlas_plan["gen_fields"]
        for item in ("penalty_repeat=1.1","penalty_freq=0.25","penalty_present=0.4","penalty_last_n=64","typ=0.8"):
            self.assertIn(item,fields)
        self.rejects("decode{penalty_last_n=4097}")
        self.rejects("decode{top_k=0;typical_p=0.5}")
        self.rejects("logit.allow_tokens{token_ids=[3]}logit.ban_tokens{token_ids=[3]}")
        self.rejects("logit.logit_bias{bias_map={2:5}}logit.ban_tokens{token_ids=[2]}")
        self.assertFalse(at.check_so_composition([[[True,0],[0,1]]])["ok"])

    def test_cli_compile_and_validate(self):
        def call(*args):
            return subprocess.run([sys.executable,"-B","-X","utf8","-m","atlas_lang",*args],
                                  capture_output=True,encoding="utf8",cwd=ROOT,timeout=30)
        with tempfile.TemporaryDirectory(dir=ROOT,prefix="test atlas ") as td:
            tmp=Path(td)
            self.assertNotEqual(call("validate",td).returncode,0)
            out=tmp/"plan.json"
            result=call("compile",next((ROOT/"examples").glob("05_*atl")),"--emit-json",out)
            self.assertEqual(result.returncode,0,result.stderr)
            x=json.loads(out.read_bytes())
            self.assertEqual(x["version"],"1.1.0")
            self.assertEqual(x["certificates"]["mqfr"][0]["min_ratio_exact"],"4/3")
            self.assertTrue(x["certificates"]["rotations"][0]["protected_fixed"])
            result=call("validate","examples")
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(len(result.stdout.splitlines()),5)
            bad=tmp/"bad.atl"
            bad.write_text("PRECISION {margins=[0];bounds=[1]}",encoding="utf8")
            self.assertEqual(call("compile",bad,"--emit-json",out).returncode,1)
            self.assertEqual(json.loads(out.read_bytes()),x)
            self.assertEqual(call("validate",tmp).returncode,1)


if __name__=="__main__":
    unittest.main()
