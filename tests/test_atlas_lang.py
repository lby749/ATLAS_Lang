"""Comprehensive CPU unit tests for ATLAS v1.0 parser, 7-layer IR, 7 compile-time safety gates, and 3 backends."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_lang import compile_source, parse_atlas, sanitize_cli_path  # noqa: E402


class TestAtlasLangV1(unittest.TestCase):
    def test_01_all_four_example_programs_compile_cleanly(self) -> None:
        ex_dir = ROOT / "examples"
        files = sorted(ex_dir.glob("*.atl"))
        self.assertEqual(len(files), 5)
        self.assertEqual({p.name[:2] for p in files}, {"01","02","03","04","05"})
        for fp in files:
            bundle = compile_source(fp.read_text(encoding="utf-8"))
            errs = [d for d in bundle.diagnostics if d.level == "ERROR"]
            self.assertTrue(bundle.ok, f"{fp.name} failed with errors: {errs}")

    def test_02_standard_llm_controls_lower_to_openai_and_pytorch(self) -> None:
        src = (ROOT / "examples" / "01_standard_llm_structured_control.atl").read_text(encoding="utf-8")
        bundle = compile_source(src)
        self.assertTrue(bundle.ok)
        oa = bundle.openai_api_payload
        self.assertEqual(oa["max_tokens"], 2048)
        self.assertAlmostEqual(oa["temperature"], 0.2)
        self.assertEqual(oa["n"], 4)
        self.assertEqual(oa["response_format"]["type"], "json_schema")
        self.assertEqual(oa["logit_bias"]["198"], -0.3)
        self.assertEqual(oa["extra_body"]["min_p"], 0.05)
        self.assertIn("atlas_tool_policy", oa["extra_body"])

        pt = bundle.pytorch_hook_plan
        kinds = [h["kind"] for h in pt["forward_hooks"]]
        self.assertIn("caa_add", kinds)
        self.assertIn("ablate_dir", kinds)
        self.assertEqual(pt["weight_and_precision_hooks"][0]["kind"], "lora_mount")

    def test_03_g1_singularity_shield_rejects_unprotected_l11_and_dit_b11(self) -> None:
        bad_llm = """
        program BadL11 {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            steer.caa_add { layers=[11]; dir="d"; gain=0.05; }
        }
        """
        b1 = compile_source(bad_llm)
        self.assertFalse(b1.ok)
        self.assertIn("G1_SINGULARITY_SHIELD", [d.code for d in b1.diagnostics])

        bad_dit = """
        program BadDiT {
            target "FLUX-Krea-2-DiT" arch="dit";
            weight.lora_mount { path="a.safetensors"; layers=[10..12]; }
        }
        """
        b2 = compile_source(bad_dit)
        self.assertFalse(b2.ok)
        self.assertIn("G1_WEIGHT_SINGULARITY", [d.code for d in b2.diagnostics])

    def test_04_g2_subcritical_gain_cap_and_deadzone_tau(self) -> None:
        bad_gain = """
        program TooStrong {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            steer.residual_orth { layers=[25]; dir="d"; gain=0.25; }
        }
        """
        b = compile_source(bad_gain)
        self.assertFalse(b.ok)
        self.assertIn("G2_SUBCRITICAL_GAIN_CAP", [d.code for d in b.diagnostics])

        bad_tau = """
        program MissingTau {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            steer.dual_axis_gate { layers=[25]; dir="d"; gain=0.05; tau=0.0; }
        }
        """
        b2 = compile_source(bad_tau)
        self.assertFalse(b2.ok)
        self.assertIn("G2_DEADZONE_TAU", [d.code for d in b2.diagnostics])

    def test_05_g3_budget_clock_reserve_infeasible_fail_closed(self) -> None:
        infeasible = """
        program BadReserve {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            decode { max_tokens=5120; }
            runtime.budget_clock { budget=5120; w1_frac=0.56; w2_frac=0.76; answer_reserve=1500; }
        }
        """
        b = compile_source(infeasible)
        self.assertFalse(b.ok)
        self.assertIn("G3_RESERVE_INFEASIBLE", [d.code for d in b.diagnostics])

    def test_06_g4_state_filter_ortho_and_contraction_gates(self) -> None:
        bad_sf = """
        program BadSF {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            topo.state_filter { layers=[25]; pin_ref="PK"; erase_ref="UK"; ortho_verified=false; rho_cap=1.01; }
        }
        """
        b = compile_source(bad_sf)
        self.assertFalse(b.ok)
        codes = {d.code for d in b.diagnostics}
        self.assertIn("G4_STATE_FILTER_RHO", codes)
        self.assertIn("G4_STATE_FILTER_ORTHO", codes)

    def test_07_g5_exact_mqfr_and_g6_exact_replay_conflicts(self) -> None:
        bad_replay = """
        program BadReplay {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            decode { max_tokens=5120; temperature=0.7; seed=42; }
            weight.precision_upcast { mode="fluid_mantissa_q8"; mqfr_min=0.95; }
            runtime.exact_replay { expert_cache="auto"; prefill_cpu_share=0.6; short_read=1; }
        }
        """
        b = compile_source(bad_replay)
        self.assertFalse(b.ok)
        codes = {d.code for d in b.diagnostics}
        self.assertIn("G5_EXACT_MQFR_FAIL", codes)
        self.assertIn("G6_REPLAY_TEMP", codes)
        self.assertIn("G6_REPLAY_CACHE", codes)
        self.assertIn("G6_REPLAY_PREFILL", codes)
        self.assertIn("G6_REPLAY_SHORT_READ", codes)

    def test_08_ban_think_close_conflict_and_space_path_sanitization(self) -> None:
        bad_ban = """
        program BanThinkClose {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            decode { max_tokens=5120; }
            logit.ban_tokens { token_ids=[248069]; }
            runtime.budget_clock { budget=5120; w1_frac=0.56; w2_frac=0.76; answer_reserve=640; }
        }
        """
        b = compile_source(bad_ban)
        self.assertFalse(b.ok)
        self.assertIn("G6_BAN_THINK_CLOSE", [d.code for d in b.diagnostics])

        with tempfile.TemporaryDirectory(dir=ROOT, prefix="New folder (8) test ") as td:
            base = pathlib.Path(td)
            prog = base / "v3k.wbisa.json"
            prog.write_text("{}", encoding="utf-8")
            work = base / "session" / "run1"
            work.mkdir(parents=True)
            safe = sanitize_cli_path(str(prog), work)
            self.assertNotIn(" ", safe)
            self.assertEqual((work / safe).resolve(), prog.resolve())

    def test_09_legacy_wblang_primitive_aliases_and_stateful_gate_checks(self) -> None:
        legacy = """
        program LegacyV3Compat {
            target "Qwen4-35B-A3B" arch="hybrid-gdn";
            weight.singularity_guard { profile="guard_105"; }
            RESIDUAL { layers=[25, 31]; dir="std.atlas/closure"; gain=0.06; }
            CONNECT { layers=[25]; expert=224; gentle_verified=true; }
            STATE_FILTER { layers=[25]; pin_ref="PK"; rho_cap=0.999; }
            runtime.stateful_gate { rho=0.85; theta_arm=0.3; theta_fire=0.7; external_reset_cert=true; }
            runtime.seq_mem_emit { key_layer=25; write_layer=39; vm_delay=2; }
        }
        """
        b = compile_source(legacy)
        self.assertTrue(b.ok, b.diagnostics)
        arts = b.basalt_atlas_plan["binary_artifacts_required"]
        self.assertTrue(arts["WBISABK1"])
        self.assertTrue(arts["WBRB0001"])
        self.assertTrue(arts["WBSF0001"])
        self.assertIn("O(r*(d_k+d_v))", b.complexity_summary["per_token_time"])

    def test_10_zero_exclamation_marks_in_readme_and_examples(self) -> None:
        for fp in [ROOT / "README.md", *sorted((ROOT / "examples").glob("*.atl"))]:
            txt = fp.read_text(encoding="utf-8")
            self.assertEqual(txt.count("!") + txt.count("！"), 0, f"Exclamation mark in {fp}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
