# LLM_infer 实验总览

日常启停和接入见[根 README](../README.md)。Qwen 测试复用本地 FP8 权重、Conda `infer` 和
vLLM 0.34.0。服务器有 8 张 A100-SXM4 80 GB，卡间 NVLink。A100 使用 Marlin 权重量化、
BF16 全注意力 KV、FP32 Gated DeltaNet 状态和 `FULL_DECODE_ONLY`。
K 按 1024 计，延迟口径、工具验证和各批环境见[测量口径](experiments/inference-optimization.md#环境与测量口径)。

## 采用配置

- 单机为 TP2，共享为 TP2×2（GPU 2、3 和 4、5）。每副本 4 个执行席位，混跑长分块为 1664。
- 总窗口 262144。新配置的服务端输出上限为 16384，DSH 日常保留 8192，普通子任务 4096。
  长报告与大型独立子任务可用 16384，Fork 仍用 8192。
- 共享网关维持个人 3 条、全局 18 条在途、45 秒排队限时和 600 秒推理限时。

## 256K 与推理优化

TP2 Graph 的冷 8K 单请求在同一基准中从 Eager 的 66.02 降到 13.15 ms/token。
满窗口 261888 输入 + 256 输出的冷 TTFT 为 88.28 秒，前中尾证据均取到。
Graph + MTP3 在 8K 达到 6.44 ms/token，满窗口则为 58.19 ms/token。
TP4 Graph 将满窗口冷 TTFT 降至 48.03 秒，需四张卡。日常保留 TP2 Graph。
初次 256K、Graph 捕获、调度分块、草稿接受率与 DSH 结果见[推理优化报告](experiments/inference-optimization.md)。

## 单用户 Turbo

`serve_qwen.sh start turbo` 使用 GPU 0、1、6、7 和 TP4 `FULL_DECODE_ONLY`。
8K / 2048 的冷 Decode 中位数是 113.10 tokens/s，日常 TP2 为 76.04，八卡纯 Graph 为 135.34。
同口径最快的短任务对照为八卡加 MTP3，三次中位数 218.82 tokens/s。
近满窗的冷 TTFT，四卡三次中位数为 48.00 秒，八卡为 28.14 秒。四卡通过了 245760 输入加
16384 实际输出。同四卡经相同网关测试，TP4 通过三次主 Agent 加三子 Agent 流程，中位数
89.86 秒。两个 TP2 副本通过两次，耗时 117.72、150.44 秒。四卡保留了日常长窗口所需的
纯 Graph 路径，四卡 MTP3 在 8K 有收益，32K 和 128K 已出现退化。
相同的 192K 自然审计用例中，TP4 两次均为 223/224，两卡对照为 224/224。
[单用户完整对照](experiments/inference-optimization.md#单用户-turbo-性能上限) ·
[本轮 JSONL](experiments/single-user-turbo-20261123.jsonl)

## Qwen 四卡引擎对照

同一组 A100、权重和请求下，TP4 的 8K 输入、2K 输出冷测中位数为 vLLM 112.64 tokens/s，
SGLang 92.94 tokens/s。近 256K 冷 TTFT 分别为 48.14 和 48.34 秒。SGLang 0.5.19 保留两位
内部预算，名义满窗请求少生成两个 tokens。共享日常继续用 vLLM TP2×2，双副本长短混跑时
短任务首字更早，满载取消已通过。SGLang TP4 MTP3 是单用户加速实验档，8K 冷解码中位数
208.15 tokens/s，128K 冷 TPOT 5.61 ms，三子 Agent 和 128K Fork 均通过。
[环境、配对实测与复现](experiments/qwen-engine-comparison.md) · [本轮 335 行 JSONL](experiments/qwen-engine-comparison-20261130.jsonl)

## Qwen 引擎算子级剖析

8K 输入、2K 输出复测中，TP4 默认路径为 vLLM 112.71、SGLang 92.70 tokens/s。通信消融
确认本机 SGLang 的 CUDA IPC JIT 曾因 `-lcuda` 链接失败回退至 NCCL。恢复自定义归约后，
8K 输入、512 输出的中位 TPOT 从 10.75 降到 8.11 ms/token。相同测试中 vLLM 的默认
自定义归约为 8.86 ms/token，切到 NCCL 后为 11.13 ms/token。

128K 输入、4096 输出的 TP4 MTP3，vLLM 和 SGLang 的默认后端分别为 33.00 和
5.36 ms/token。实际接受率都约为 83%。两边都实际重放了宽度为 4 的验证图，主要差异
集中在 vLLM 的 FA2 Verify 及 Draft Extend。vLLM 切换 Triton 后，同组实测 E2E 从
153.84 降到 65.76 秒，SGLang FlashInfer 为 40.71 秒。Nsight Systems 有完整 Rank 和内核
证据，Nsight Compute 硬件计数受权限限制。
 [算子级报告、消融和复现](experiments/qwen-engine-profiling.md) · [数据清单](experiments/qwen-engine-profiling/manifest.json)

## Qwen 百万上下文

独立 TP4 YaRN 实例覆盖 256K、512K、768K、900K 和满窗口。满窗口实测为 999,744 输入和 256
输出，前中尾取证通过。冷、热首字分别为 434.60 和 3.08 秒，冷 TPOT 约 20.21 ms。
TP8 把同一冷首字降至 240.63 秒。独立日常入口采用 TP4。983,616 输入的关联台账自然输出
4415 tokens，准确核算了余额。服务器 DSH 的真实工具、两个子 Agent、Fork 和 928,748-token
会话的自动压缩续接均已通过。
[资源、实测与限制](experiments/inference-optimization.md#qwen-百万上下文) ·
[JSONL](experiments/qwen-million-20261123.jsonl)

## DeepSeek V4.1 Flash

候选权重固定为官方 1017，模型原生窗口 1,048,576。独立 vLLM nightly 已通过本机 SM80 稀疏注意力、
索引、Marlin、双卡 NCCL、24 GiB pinned UVA 和 tokenizer/parser 检查。TP8 假权重预检
已启动 API 并分配约 188.8 GiB pinned Engram。48 片真实权重及 7 个配套文件已通过 SHA-256。
真实权重 TP8 Eager 实测每卡 71,850 MiB、进程组 PSS 283.34 GiB，基础 API、工具、思考及
请求取消已通过。原生满窗口 1,048,320 输入和 256 输出已通过冷、热前中尾取证，冷 TTFT
58.52 秒、热 TTFT 3.06 秒，冷 TPOT 106.42 毫秒。512K 阶段单卡最高 80,530 MiB。
1,032,192 输入的跨位置核算通过，冷测实际输出 5,300 tokens，其中 3,991 是思考内容，
总耗时 627.12 秒。服务器 DSH 代码工作流通过，含两子 Agent、836,336-token Fork、修复后单测
及约 5K 输出的交接报告，全流程 1,306.94 秒。长会话在 973,301 输入后自动压缩并正确续接。
纯 Decode CUDA Graph 在同样的满窗冷请求达到 7.78 ms/token、128.54 tokens/s，TTFT 59.40 秒。
8K 输入、2K 实际输出达到 143.82 tokens/s，DSpark 提升至 425.08 tokens/s，草稿接受率 62.16%。
原生满窗 DSpark 冷测为 146.62 tokens/s，观察到接近 1 秒的 SSE 停顿。同一 DSH 任务在 Turbo
完成长历史 Fork、单测及 4,775-token 报告，耗时 96.10 秒。独立实验输出上限设为 32K 时实际
生成 32,768 tokens。共享两序列支持四人短任务、满窗加三短请求和 DSH 混合工作，建议先以两位
持续用户为主。四序列通过短批，四人组为 4.13 秒，两序列为 6.19 秒。
[真实权重 JSONL](experiments/deepseek-v41-20261124.jsonl)
[版本、内核与验收状态](experiments/deepseek-v41-flash.md)

## 共享拓扑与短输出

TP2×2 的四人、六人普通批次分别在 6.3 和 12.1 秒完成。六人模拟 Agent 批次 18.1 秒，
TP2×3 为 11.6 秒。15 人突发受 18 条在途上限约束，额外请求返回 503。
近 256K 混跑，TP2×2 的冷 TTFT 为 95.6 秒，TP4×2 为 58.9 秒。
各拓扑的队列、KV、分流、失败恢复和复测命令见[共享拓扑报告](experiments/gpu-topology.md)。

## 16K 预算下的正式拓扑

日常选 TP2×2，六卡 TP2×3 用于频繁排队、双多 Agent 或长短混跑的高峰。
两轮六人持续任务的批次中位数为四卡 92.40 秒、六卡 82.87 秒，四卡的每 GPU 输出速率更高。
双 DSH 混合批次从 157.39 缩到 144.60 秒，等待峰值从 2 降到 0，DSH 完整交付为 3/4 和 4/4。
长短混跑的短请求中位 TPOT 从 38.51 降到 25.33 ms/token，单批样本仍有较慢的短请求。
TP4×2 将带 192K 台账的四人长任务从 429.75 缩到 287.25 秒，适合八卡空闲时的重型任务。
四到六人同时生成满 16K 的尾延迟待验。
[完整对照、复现和原始数据](experiments/gpu-topology.md#16k-预算下的正式拓扑选型)

## 长上下文与输出预算

历史 64K 输入 + 8K 输出在 TP2×2 验收。独立 TP2 实测 245760 输入 + 16384 输出的满窗口。
自然生成的 192K 综合报告为 13635 tokens，224 条判定全对。
四人和六人持续输出样本约 2.5K～4K，完成多轮流程分别为 73.4 和 110.1 秒。
六人中的两个报告因 4096 输出预算截断，工具回传全部通过。

本轮容量实测通过 32K + 8K、128K + 16K 与 192K + 16K。后两档分别耗时 294.71 和
339.36 秒。独立 8K + 32K 实际生成 32768，耗时 445.50 秒。各档三处取证正确、无 KV 抢占。
32K 保留给隔离实验，日常保持 8K 并允许显式选择 16K。

详细容量、内容质量、并发影响和多轮工作流见[长上下文与输出报告](experiments/long-context-output.md)。

### 百万窗口补测

2026-11-24 用 Qwen 1M TP4、DeepSeek Graph TP8 和 Turbo TP8 各测一次 128K 输入加 8K 实际输出，
再冷、热各测一次百万窗口加 16K 实际输出。三组的冷满窗分别耗时 777.47、185.29 和 99.22 秒，
原样重放分别为 357.95、130.33 和 38.18 秒。六条 192K 自然审计有五条通过，实际输出
9,234–14,963 tokens。三条近满窗审计均未完成验收，Qwen 的判定有误，DeepSeek 两组因预算截断。

同一六轮 DSH 开发任务中，Graph 和 Turbo 通过压缩后续接、测试及交接，耗时 268.49 和 205.49 秒。
Qwen 也在压缩后续接编辑，最终测试回执、发布编号和交接报告未通过。
[完整结果与复现](experiments/long-context-output.md#百万窗口的长输出与六轮开发) ·
[27 条 JSONL](experiments/long-output-1m-20261124.jsonl)

## DSH 与客户端验收

历史单实例完成过三子 Agent 重叠、Fork 长历史复用和摘要续轮。共享网关下两位真实 DSH
用户各自用两个并行子 Agent，执行文件读取、工具编辑、复测与总结。整组 169.7 秒，
两位交接报告自然生成 5673 和 6048 tokens。
本轮 16K 后端上的日常 DSH 回归走完两个普通子 Agent、Fork、修复和继续测试，耗时 137.18 秒。
[单实例 DSH](experiments/inference-optimization.md#单实例-dsh) ·
[共享 DSH 流程](experiments/long-context-output.md#长输出下的真实-dsh)

## 网络与客户端验收

服务器回环下的共享 Chat Completions、Responses、DSH 和 Codex 工具调用已验。
用户已在 Windows 实机通过 iNode VPN 和 SSH 隧道调用远程 Qwen。此次 DeepSeek 的 API 和 Agent
通过服务器回环验收，Windows 桌面版实操仍待复验。校园私网 HTTPS 仍待获批入口。
双模型改动后的 Qwen 隔离网关通过 Chat Completions 与 Responses 回归，TP2 原生满窗冷 TTFT 87.80 秒。
[网络验收记录](experiments/gpu-topology.md#网络与客户端验收) · [Windows 操作](../README.md#windows-接入)

## 尚待验证

- 4～6 人同时持续生成 16K 的尾延迟和超时率。现有多用户数据来自更短的实际输出。
- Windows 桌面版在新模型上的远程 Agent 工作流，以及 SM80 上的 FP8 KV 对照。

## 复现与原始数据

按详细报告的复现章节运行。历史 JSONL 保留在原路径。

- [单实例复现](experiments/inference-optimization.md#复现单实例性能) · [性能原始数据](performance-20261121.jsonl)
- [短请求拓扑复现](experiments/gpu-topology.md#复现共享短负载) · [共享原始数据](shared-api-validation-20261122.jsonl)
- [长输出与 DSH 复现](experiments/long-context-output.md#复现) · [历史长输出原始数据](long-output-validation-20261122.jsonl)
- [本轮预算与协议原始数据](experiments/output-budget-20261122.jsonl)
- [百万窗口长输出与六轮开发复现](experiments/long-context-output.md#复现百万窗口补测)
- [本轮拓扑实测与回归 JSONL](experiments/gpu-topology-sustained-20261123.jsonl)
