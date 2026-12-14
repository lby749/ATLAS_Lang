"""ATLAS v1.1: A Training-Free Language Architecture for Steering.

Unified 7-layer control language combining mainstream LLM/DiT controls
with zero-gradient white-box neural programming primitives.
"""
from .analyzers import exact_mqfr, reserve_window, conformal_joint_horizon, check_so_composition
from .compiler import compile_program, compile_source, sanitize_cli_path
from .parser import parse_atlas
from .spec import AtlasProgram, CompiledBundle, DecodeConfig, Diagnostic

__all__ = [
    "exact_mqfr", "reserve_window", "conformal_joint_horizon", "check_so_composition",
    "AtlasProgram",
    "CompiledBundle",
    "DecodeConfig",
    "Diagnostic",
    "parse_atlas",
    "compile_program",
    "compile_source",
    "sanitize_cli_path",
]
__version__ = "1.1.0"
