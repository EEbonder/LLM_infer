# Qwen3.8-27B-FP8 实验总览

日常启停和接入见[根 README](../README.md)。测试复用本地 FP8 权重、Conda `infer` 和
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

## DSH 与客户端验收

历史单实例完成过三子 Agent 重叠、Fork 长历史复用和摘要续轮。共享网关下两位真实 DSH
用户各自用两个并行子 Agent，执行文件读取、工具编辑、复测与总结。整组 169.7 秒，
两位交接报告自然生成 5673 和 6048 tokens。
本轮 16K 后端上的日常 DSH 回归走完两个普通子 Agent、Fork、修复和继续测试，耗时 137.18 秒。
[单实例 DSH](experiments/inference-optimization.md#单实例-dsh) ·
[共享 DSH 流程](experiments/long-context-output.md#长输出下的真实-dsh)

## 网络与客户端验收

服务器回环下的共享 Chat Completions、Responses、DSH 和 Codex 工具调用已验。
Windows 上跨机器调用仍需用实际 iNode VPN 和 SSH 隧道验收，校园私网 HTTPS 待获批入口。
[网络验收记录](experiments/gpu-topology.md#网络与客户端验收) · [Windows 操作](../README.md#windows-接入)

## 尚待验证

- 4～6 人同时持续生成 16K 的尾延迟和超时率。现有多用户数据来自更短的实际输出。
- Windows 实机、FP8 KV 与独立 1M 配置的容量和精度。现有 1M 配置只做过静态检查。

## 复现与原始数据

按详细报告的复现章节运行。历史 JSONL 保留在原路径。

- [单实例复现](experiments/inference-optimization.md#复现单实例性能) · [性能原始数据](performance-20261121.jsonl)
- [短请求拓扑复现](experiments/gpu-topology.md#复现共享短负载) · [共享原始数据](shared-api-validation-20261122.jsonl)
- [长输出与 DSH 复现](experiments/long-context-output.md#复现) · [历史长输出原始数据](long-output-validation-20261122.jsonl)
- [本轮预算与协议原始数据](experiments/output-budget-20261122.jsonl)
- [本轮拓扑实测与回归 JSONL](experiments/gpu-topology-sustained-20261123.jsonl)
