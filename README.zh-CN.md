# ATLAS v1.1（A Training-Free Language Architecture for Steering）

**`ATLAS`**（源码后缀 `.atl`，运行期指令集 `ATLAS-ISA`，兼容旧内部代号 `WB-Lang` 原语）是一门统一大模型与扩散模型控制手段的**七层声明式白盒编程语言**。它将七层控制编译成结构化计划。CLI 只做静态检查，不加载模型，不进行采样。

## 一、七层统一调控全谱系（常规调控 + 深度白盒原语一体化）

| 层级 | 模块命名 | 已纳入的常规大模型调控手段 | 已纳入的深度白盒原语与机制 |
| :--- | :--- | :--- | :--- |
| **第 1 层** | `decode` | 温度 `temperature`、`top_p`、`top_k`、`min_p`、`typical_p`、重复/频率/存在惩罚、n-gram 去重、停止词、`max_tokens`、固定随机种子、投机解码配置 | 确定性重放参数（`--reproducible`、`--spec 0`） |
| **第 2 层** | `logit.*` | 词表偏置 `logit_bias`、禁用/白名单词元 `ban_tokens`/`allow_tokens`、结构化语法约束（JSON Schema / GBNF / Regex）、分类器无引导 `CFG`、对比解码 DoLa | 空间归一化 `CFGNorm`（压制 DiT 过饱和炸图）、输出头词表正交去污 `wu_depollute`（清除尾层连词劫持） |
| **第 3 层** | `context.*` | 系统提示词边界保护 `system_guard`、Attention Sink 与系统前缀 KV 钉住 `kv_pin`、滑动窗/H2O KV 淘汰 `kv_evict`、KV 量化、工具白名单/黑名单与去重重试 `tool_policy` | 离线确定性禁用前缀缓存漂移、零污染沙盒隔离 |
| **第 4 层** | `steer.*` | 主流激活转向 `caa_add`（CAA / ActAdd / RepE）、方向正交消融 `ablate_dir`、保范转向 | 正交保护投影 `residual_orth`、双轴乘积死区门控 `dual_axis_gate`（$p<\tau \Rightarrow 0$）、盒截断闭式拉回 `subneuron_pullback` |
| **第 5 层** | `topo.*` | 注意力头缩放与消融 `attn_head_scale`/`attn_head_ablate`、RoPE/YaRN 上下文缩放、MoE 专家偏置 | `CONNECT`（`WBRB0001` 256 专家纯路由阀）、第五原语 `STATE_FILTER`（`WBSF0001` Householder-QR 常驻递归状态钉住与擦除，$O(r(d_k+d_v))$） |
| **第 6 层** | `weight.*` / `precision.*` | LoRA/DoRA 适配器挂载 `lora_mount`、Task Arithmetic/TIES 合并、ROME/MEMIT 低秩权重编辑 | 休眠专家零膨胀原位锻造 `forge_expert`、奇点护栏 `singularity_guard`（`Guard-105` / DiT `B10–B17`）、`dc_safe_finetune` 少步防泛白、`Fluid-Mantissa` 动态升精 `precision_upcast` |
| **第 7 层** | `runtime.*` | Best-of-N、自洽多数投票 `self_consistency`、外部验证器门控 | 等比预算双时钟 `budget_clock`（`T81`）、闭合后交卷保护 `post_close_commit`、三态滞回状态门与正交移动靶 `stateful_gate`、序列记忆写出 `seq_mem_emit`、分叉验证 `fork_verify`、同路径逐词元重放契约 `exact_replay` |

## 从本目录运行

使用 Python 3.11 或更新版本。矩阵数值检查需要 NumPy。命令在 ATLAS_Lang 目录执行。

```powershell
python -B -X utf8 -m atlas_lang --version
python -B -X utf8 -m atlas_lang validate examples
python -B -X utf8 -m atlas_lang compile examples/05_post_close_commit_and_seq_mem.atl --emit-json build/05.plan.json
python -B -X utf8 -m unittest discover -s tests -v
```

compile 默认把 JSON 写至标准输出。输出路径必须以 .json 结尾，只有编译成功才原子替换。validate 递归检查目录下所有 .atl 文件。返回码 0 表示成功，1 表示源程序未通过，2 表示调用、文件或输入目录错误。

## 数值证书

- **G5，A05**　precision.precision_upcast 接受 margins 和 bounds 两个等长向量。对每个约束要求 m 大于 F，平局拒绝。正裕量且零误差无需相除。精确可达、对称闭区间下是充要判据，使用误差外包时只能给出充分保证。旧 mqfr_min 只记录声明并发出警告。
- **G3，A03**　预算 B、所需思考上界 T、答文上界 O、延迟 L 均按词元计。执行步 j 满足 T ≤ j+3 且 j+3+L+O ≤ B。可行区间为 [max(0,T−3), B−O−L−3]。所返回的思考和预留上界不能独立同时取最大。两次时钟必须落在可行窗口内。V3k 用最接近的整数，恰好居中取偶数。
- **联合校准**　runtime.budget_clock 中的 conformal 对象可含 prediction、calibration_predictions、calibration_actual、scale、coverage。每项按思考和答文两维给出。每个校准样本取两个正向标准化残差与零的最大值，再取向上取整的 (n+1)×coverage 阶统计量。缺失真值仍占总样本名额，有限值不足时拒绝。划分拟合、校准和评测集并保证交换性由调用方负责。
- **G6**　runtime.so_composition 接受同维方阵列表，按书写顺序作用在列向量上。protected 每行是一条非零保护方向。检查各因子的正交性、行列式、所有两两交换子以及每个因子与每个前缀对保护方向的漂移。未给保护方向时该项为 null。显式 require_commuting=false 表示保留给定顺序，不允许据此任意重排。默认为双精度、容差 1e−8。
- **精确重放**　拒绝不兼容的采样、投机、提示缓存与未固定配置。传入 work_dir 时按引擎工作目录计算相对路径。无法去除空白的路径需要先把文件放到服务目录。
- **其余静态检查**　包括奇点层、增益、死区、第五原语参数、终止词与时钟冲突、序列与提交槽位冲突。ortho_verified 等外部标记属于调用方声明，不能替代算子矩阵检查。

## 如何读输出

certificates 记录数值结果。basalt_atlas_plan 是原生参数和二进制依赖清单，pytorch_hook_plan 描述待挂载的钩子。openai_api_payload 仅表达可投影的请求字段，外部 schema_ref 和扩展字段仍需适配器。没有执行后端支持时，不应把白盒程序静默降级成普通生成。编译失败时不提供可执行计划。

示例 01 覆盖常规调用，02 对应预算时钟，03 展示状态策略，04 为扩散模型校准，05 展示闭合后提交和序列写出两个独立槽位及数值证书。示例 05 的矩阵和裕量是演示值，不能用作实际模型参数。
