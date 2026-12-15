# ATLAS_Lang

[GitHub Release / 版本发布页](https://github.com/lby749/ATLAS_Lang/releases/tag/engineering-2026-12-14) · [ATLAS bilingual papers / ATLAS 双语论文](https://github.com/lby749/ATLAS/releases/tag/preprint-2026-12-14) · [中文使用说明](README.zh-CN.md)

ATLAS_Lang is the declarative compiler in the ATLAS research toolkit. It turns intervention descriptions into checked execution plans before a model is loaded. Examples cover budget clocks, state policies, diffusion calibration and sequence emission. The compiler reports numerical checks and emits backend-specific plans; executing a plan still requires a compatible runtime.

ATLAS_Lang 是 ATLAS 的声明式编译器，把干预规则转成经过静态检查的执行计划，编译时无需加载模型。示例涵盖词元预算、状态策略、扩散校准和序列输出。编译器会输出数值检查与后端计划，实际运行需由兼容的后端执行。

[Compiler source / 编译器源码](atlas_lang/compiler.py) · [Example programs / 示例](examples/) · [Verification tests / 测试](tests/) · [Shared ABI / 接口定义](wb_isa_v4_abi.h)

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
