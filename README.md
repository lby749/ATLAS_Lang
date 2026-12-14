# ATLAS_Lang

[中文说明](README.zh-CN.md) · [Compiler](atlas_lang/compiler.py) · [Examples](examples/) · [Tests](tests/) · [ABI](wb_isa_v4_abi.h)

ATLAS v1.1 is a declarative language for steering language and diffusion models. The CLI validates programs and compiles execution plans without loading a model.

## Try the compiler

~~~sh
python -B -X utf8 -m atlas_lang --version
python -B -X utf8 -m atlas_lang validate examples
python -B -X utf8 -m atlas_lang compile examples/05_post_close_commit_and_seq_mem.atl --emit-json build/05.plan.json
python -B -X utf8 -m unittest discover -s tests -v
~~~

Examples 01–05 cover a basic request, a budget clock, state policies, diffusion calibration and sequence emission. The matrices in example 05 are illustrative.

## Read the output

The certificates record numerical checks. The Basalt plan lists native parameters and binary dependencies. The PyTorch plan describes hooks. The OpenAI payload contains compatible request fields only. External schemas and extensions require an adapter.
