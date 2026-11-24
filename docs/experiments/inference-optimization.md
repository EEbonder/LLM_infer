# 推理优化与单实例验收

本报告记录 256K 边界、Eager 与 CUDA Graph、MTP、单实例 TP 和 DSH 的实测。[实验总览](../experiments.md)

## 环境与测量口径

fineserver 的 8 张 A100-SXM4 80 GB 均为 SM 8.0，显卡对在 `nvidia-smi topo -m`
中显示 NV12，测试驱动为 580.82.07。复用本地权重和 Conda `infer`，vLLM 0.34.0、
PyTorch 2.14.0（CUDA 13.0）、Transformers 5.22.2。日志确认 A100 通过
`MarlinFP8ScaledMMLinearKernel` 加载 FP8 E4M3 分块权重，使用 BF16 计算和
`FLASH_ATTN`。16 个全注意力层使用 BF16 KV，48 个 Gated DeltaNet 层的循环状态为 FP32。
TP2 的全注意力 KV 理论上每卡每 32K 约占 1 GiB，TP4 和 TP8 约 0.5 GiB。
一个 256K 主请求和三个 64K 子请求，TP2 约 14 GiB/卡，TP4 约 7 GiB/卡；
权重、激活、DeltaNet 状态和分页另计。TP8 会复制部分 KV 头。BF16 缓存已通过长上下文验收，
FP8 KV 的后端、缩放与长距离准确性留待单独验证。

| 批次 | 对照范围 | 数据 |
| --- | --- | --- |
| 初次 256K 验收 | Eager、TP/并行序列、长预填充分块、DSH 委派 | [256K 与单实例验收](#256k-与单实例验收) |
| 2026-11-21 优化 | Graph、MTP、TP4、调度，通常 512 输出 | [性能 JSONL](../performance-20261121.jsonl) |
| 2026-11-22 共享拓扑 | 单至四个 TP2 实例、两个 TP4 实例，通常 96～256 输出 | [共享 JSONL](../shared-api-validation-20261122.jsonl) |
| 2026-11-22 长输出 | TP2×2 真实任务与多轮工具，独立 TP2 满窗口容量 | [长输出 JSONL](../long-output-validation-20261122.jsonl) |
| 2026-11-23 单用户 Turbo | TP1/2/4/8、MTP、相同四卡的副本与 DSH 对照 | [Turbo JSONL](single-user-turbo-20261123.jsonl) |

- K 按 1024 计。输入以服务端 `usage.prompt_tokens` 为准，包含聊天模板。当请求达到容量边界，
  以实际输入和实际输出来核对 262144 总窗口。`finish_reason=stop` 表示自然结束，`length` 表示
  达到上限。长报告另检查必需章节、完成标记与前中尾证据，代码检查语法、接口或真实单元测试。
- 初期单实例从请求发出到第一段非空文本计 TTFT。共享和长输出用第一段有内容的 SSE 增量，
  包括独立推理内容和工具调用，且含网关排队。客户端 TPOT 是首末有效增量的时差除以
  `completion_tokens - 1`。客户端 ITL 按 SSE 增量间隔采样，一块可含多个 token。
  DSH SDK 时延和 vLLM 指标独立记录。引擎高分位按 `/metrics` 直方图桶估算。
- 优化基准为冷请求使用独立 `cache_salt`，热测重放同输入和盐，以服务报告的命中量区分。
  共享网关按账号隔离前缀。GPU、Running、Waiting 与 KV 峰值是采样值，优化通常每 0.5 秒，
  共享与长输出约每 1 秒。`nvidia-smi` 显存含权重与预留，活跃 KV 单列百分比。
- 短输出沿用原批次的插值 P95。长输出阶段请求级样本小于 20 时给中位数及观测范围，
  单条给实测，SSE P95 同列间隔数。两阶段的任务、并发到达、统计口径和吞吐分母均可能不同。
  整批时间从首条提交到末条结束。长输出吞吐为各实例引擎生成计数除以整批时间。

## 256K 与单实例验收

模型配置、API `/v1/models` 和 DSH 主路由均为 262144 tokens。DSH 普通子任务独立声明
65536 tokens。初次 TP2 Eager 以 `max-num-seqs=4`、`gpu-memory-utilization=0.80`
分档冷测，所有请求均返回 200 并正确提取前中尾证据。

| 实际输入 | 实际输出 | TTFT | TPOT | 总耗时 |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 48 | 6.55 s | 66.24 ms | 9.74 s |
| 65,536 | 47 | 13.76 s | 63.93 ms | 16.77 s |
| 131,072 | 39 | 32.95 s | 62.80 ms | 35.41 s |
| 196,608 | 39 | 57.79 s | 62.18 ms | 60.23 s |
| 245,760 | 39 | 80.19 s | 62.17 ms | 82.63 s |
| 261,888 | 39 | 88.08 s | 61.25 ms | 90.49 s |
| 261,888 | 256 | 88.09 s | 66.74 ms | 105.12 s |

第二条近上限结果合计 262144 tokens，两条近上限请求缓存命中均为零，TTFT 低于 120 秒。
245760 输入热重放命中 245440 个前缀 tokens，TTFT 约 0.79 秒。早期 TP2 每卡约 14.17 GiB
权重、46.29 GiB 可分配 KV，日志有效容量 1437721 tokens，约 5.48 条满窗。每卡显存
采样峰值约 65050 MiB。

下表是未加并发长预填充限制的原 Eager 基线，批预算 8192，各请求均正确取证、无 KV 抢占。

| 并行输入 | 冷测首 token 范围 | 冷测完成整组 | 缓存命中后完成整组 | 冷测峰值 KV |
| --- | ---: | ---: | ---: | ---: |
| 2 × 32K | 8.36–12.37 s | 15.46 s | 3.50 s | 5.16% |
| 3 × 64K | 15.52–41.62 s | 44.81 s | 4.06 s | 14.28% |
| 261,888 + 3 × 32K | 8.41–108.45 s | 110.90 s | 4.06 s | 25.67% |

增加 `long-prefill-token-threshold=1664` 后，最后一组短请求的 TPOT 从 1.90～2.13 秒
降至 0.46～0.54 秒，完成时间从 108.6～109.1 秒提前到 42.8～47.7 秒，峰值 KV 从
25.67% 降至 17.45%。短请求 TTFT 从 8.4～19.9 秒变为 16.9～25.2 秒，整组约
110.83 秒结束。1664 等于两个实测的 832-token 缓存块，单请求仍用完整批预算。
重启后的独立满窗冷测为 261888 + 256，TTFT 88.05 秒、TPOT 64.74 ms、总时长
104.57 秒，三处证据正确。每卡 65060 MiB，日志 KV 为 48.47 GiB/卡、1507735 tokens。

| 配置 | 实际进度 |
| --- | --- |
| TP2，4 序列，基线调度 | 256K 两次冷测、长上下文分档、真实 TUI 委派、Fork、混合负载、压缩与取消。 |
| TP2，4 序列，并发长预填充限额 | 同输入的三组 API 并发对照通过；近 256K 混跑的短任务完成时间降低。 |
| TP2，1 序列 | 独立启动，261,888 输入 tokens 冷测首 token 87.94 秒，全部证据正确。 |
| TP2，2 序列 | 首次遇到其他作业启动，空闲后复测通过。同测三个 64K 请求时最多两条运行，整组 47.20 秒，最长首 token 44.79 秒。 |
| TP2，8 序列 | 8 个独立 32K 请求冷测，运行峰值为 8，整组 52.92 秒，KV 峰值 19.07%，抢占 0。三处证据全部正确。批次端到端输入吞吐约 4,954 tokens/s。 |
| TP1，1 序列 | 128K 与近 256K 都取证正确。首 token 分别为 63.47 秒和 171.78 秒，近 256K 的 TPOT 为 53.18 ms/token。测试中单卡显存约 65,216 MiB。 |
| TP4，4 序列 | 使用空闲的 GPU 0、1、4、5，任意卡间 NVLink 均可用。近 256K 首 token 47.98 秒，TPOT 62.65 ms/token，取证正确。两个 32K、三个 64K 分别用 10.84、25.90 秒完成。每卡峰值 65,096 MiB。 |
| TP2，CUDA Graph | 实际捕获 CUDAGraph。近 256K 首 token 88.00 秒、TPOT 15.61 ms/token，三个 64K 请求用 42.13 秒完成，取证均正确。首次运行有内核 JIT 延迟。 |
| TP8 | 已记录缓存理论用量。TP2 已满足日常配置目标。 |

初次 Eager 启动约 145 秒，重启约 55 秒。上表中的早期 Graph 对照与后续重复试验使用不同批次。
TP1 的满窗容量通过，冷 TTFT 171.78 秒超过 120 秒目标。初次验收只估算了 TP8 缓存，实测见
[单用户 Turbo 性能上限](#单用户-turbo-性能上限)。
[Qwen 百万上下文](#qwen-百万上下文) 记录独立 YaRN 实例的容量、准确性和 Agent 实测。

## 单实例推理优化

TP2 Eager 与 Graph 的对照使用相同权重、BF16 KV 和注意力后端。8K 列使用 512 个输出；
混跑为 261888 + 3×32768 同发；满窗独立固定 261888 + 256，检查前中尾和冷 TTFT 120 秒目标。
Eager 与日常 Graph 的 8K、满窗和最大混跑重复测量。单请求和整组时长取批次中位数，
混跑 TPOT 取用时最长批次内三个短请求的中位数。其余按单次冷／热记录。
日常 Graph 的一个 32K 冷测 TPOT 为 31.04 ms，
同卡复测为 13.73 ms，两条均记录 FULL 图执行。

| 配置 | GPU | 8K TPOT | 冷混跑短请求 TPOT | 冷混跑整组 | 满窗冷 TTFT / TPOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP2 Eager | 2 | 66.02 ms | 220.37 ms | 137.54 s | 通过 · 87.92 s / 65.58 ms |
| TP2 Graph `FULL_DECODE_ONLY` | 2 | 13.15 ms | 186.96 ms | 120.77 s | 通过 · 88.28 s / 17.91 ms |
| TP2 Graph `FULL_AND_PIECEWISE` | 2 | 13.20 ms | 186.38 ms | 120.51 s | 通过 · 88.20 s / 17.97 ms |
| TP2 Eager + MTP3 | 2 | 19.43 ms | 184.54 ms | 133.24 s | 通过 · 91.46 s / 58.80 ms |
| TP2 Graph + MTP3 | 2 | 6.44 ms | 180.80 ms | 132.81 s | 通过 · 91.49 s / 58.19 ms |
| TP4 Graph `FULL_DECODE_ONLY` | 4 | 8.90 ms | 112.59 ms | 71.48 s | 通过 · 48.03 s / 12.36 ms |

### CUDA Graph

`enforce-eager: true` 关闭 Graph、Torch 编译与启动预热。64 层模型在 TP2 解码中反复
提交 GPU 算子和通信，Graph 重放减少提交开销。两种模式的日志均为
`CompilationMode.NONE`，本机启用了 breakable CUDA Graph，Triton 仍有自己的 JIT。
性能基准常用回环 18040、GPU 0、1。两种 Graph 初筛用 18041、GPU 2、3，部分样本
与另一对卡的 Eager 基准同时运行。

| 图模式 | 8K 冷测 TPOT | 128K 冷测 TPOT | 满窗冷 TTFT | 满窗冷 TPOT | 256K + 3×32K 冷混跑 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FULL_DECODE_ONLY` 初筛 | 13.15 ms | 15.71 ms | 88.29 s | 17.86 ms | 120.66 s |
| `FULL_AND_PIECEWISE` 初筛 | 13.20 ms | 15.77 ms | 88.20 s | 17.97 ms | 120.51 s |

两种模式均捕获且解码实际执行 `FULL`，大块 Prefill 观察到 `NONE`。分段模式另捕获
`PIECEWISE`，初筛最大图尺寸 8 tokens。纯解码与分段模式分别有 1504478 和
1432836 逻辑 KV tokens，足够四条满窗口。分段模式新缓存目录约 172.9 秒就绪，
最终捕获 2 秒、0.16 GiB/卡；纯解码复用缓存约 57.9 秒，捕获 1 秒、0.10 GiB/卡。
两次启动的缓存状态不同。分段首轮还有运行期 Triton JIT。

### MTP

本地索引和 `mtp.safetensors` 对应 22 个张量。一层内置预测头含 FP8 投影及缩放、
BF16 归一化和输入投影，vLLM 重复使用该层产生草稿。MTP3 的 TP2 权重约 14.40 GiB/卡，
KV 容量约 1369326 tokens。接受率为实际接受量除以草稿 token 数，平均接受长度为
1 加接受量除以草稿步数，响应指标与引擎计数器一致。

Eager + MTP3 的 8K 样本接受 366/435（84.14%），平均接受长度 3.52，解码约
51.5 tokens/s。满窗接受 187/202，TPOT 58.80 ms。初测遇到卡 2、3 有其他作业，
由空闲卡 4、5 续跑，原两档样本保留。Graph + MTP3 的 8K 同样接受 366/435，
约 155 tokens/s，同时记录 FULL 重放。其 64K、128K、满窗 TPOT 为
20.35、35.70、58.19 ms，纯 Graph 为 14.55、15.72、17.91 ms。
Graph + MTP3 捕获 1 秒、0.19 GiB/卡，专用预热约 7.6 秒，约 68.1 秒就绪。

| Graph 上的草稿步数 | 8K 冷测草稿接受 | 平均接受长度 | 8K TPOT | 满窗 TPOT |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 247/265（93.21%） | 1.93 | 10.45 ms | 109.45 ms |
| 3 | 366/435（84.14%） | 3.52 | 6.44 ms | 58.19 ms |
| 5 | 399/570（70.00%） | 4.50 | 5.62 ms | 未测 |

MTP5 还完成两个 32K 请求的冷／热对照。短请求接受率和生成速度均有收益，
长输入的验证开销提高了 TPOT。完整 DSH 回归使用纯 Graph，因此日常选用
`FULL_DECODE_ONLY`、TP2、四执行槽、八在途，保留 Eager 模式和 MTP 实验配置。

### 并发调度和 TP4

以下分块对照使用 `FULL_DECODE_ONLY`。短请求 TPOT 和块间 P95 均取三个 32K 请求的中位数。

| 冷混跑 | 分块上限 | 短请求 TPOT | 短请求块间 P95 | 整组耗时 |
| --- | ---: | ---: | ---: | ---: |
| 128K + 3×32K | 1664 | 72.93 ms | 507.49 ms | 63.51 s |
| 128K + 3×32K | 832 | 78.16 ms | 314.98 ms | 67.34 s |
| 近 256K + 3×32K | 1664 | 186.96 ms | 796.52 ms | 120.77 s |
| 近 256K + 3×32K | 832 | 210.42 ms | 506.75 ms | 133.35 s |

832 可减小一次流式停顿，1664 的整组更快。短请求先出首 token 再发长请求时，
Eager、Graph 1664、Graph 832 分别用 137.12、121.29、135.03 秒完成整组，
短请求块间 P95 分别为 796、796、506 ms。近满窗冷混跑平均引擎队列约 0.8 秒，
KV 峰值约 25%，抢占为 0。该批长预填充和解码共用计算资源。8192 批预算保持；
本轮的序列数 2、8 和批预算 4096 未另测，初次 Eager 的档位对照见上节。

TP4 Graph 用 GPU 0、1、4、5，保持 1664 分块、8192 批预算和 BF16 KV。
最大冷混跑短请求块间 P95 从约 797 降至 488 ms，整组输出从约 14.8 增至
25.1 tokens/s。热混跑两者长请求均命中 261248，短请求各命中 32448，整组分别
约 10.77 和 6.82 秒。

| 资源 | 日常 TP2 Graph | TP4 Graph |
| --- | ---: | ---: |
| 最大冷混跑的每卡显存峰值 | 65056 MiB | 65102 MiB |
| 同场景的总显存 | 约 127.1 GiB | 约 254.3 GiB |
| 启动日志的 KV 容量 | 1,504,478 tokens | 3,334,601 tokens |
| 最大冷混跑的 KV 峰值 | 24.53% | 11.04% |
| 最大冷混跑的 KV 抢占 | 0 | 0 |

四卡首次约 143.6 秒就绪，捕获约 1 秒、0.10 GiB/卡，有运行期 JIT；复用缓存约
56.1 秒。两卡满足日常验收，四卡对照适合频繁冷长请求和重混跑。实验参数及切换见
[配置归档](../../configs/archive/README.md)。

## 单实例 DSH

DSH 验收使用 0.1.5-rc.1 与 TUI 0.14.0，工具测试在临时项目和其工作区权限内执行。

- **初次 Eager。** 真实 TUI 中两子和三子均观察到请求重叠，三子全走
  `qwen-local-worker`。主加三子同时运行，KV 峰值约 1.8%，无排队。
  主 Agent 串联 `project.py`、`billing.py`、`test_billing.py`，
  复现 550 与 450 的差异，只改折扣计算，重跑两项测试通过。
- **Eager 的 Fork 与长会话。** Fork 输入 130411，命中 129792，约 2.62 秒；
  独立 Spawn 输入 8750，未携带父历史案号。主输入 230249 加三个约 39748
  输入均完成，首轮有一子仅回字段名。采用 1664 分块后给出明确取证格式，
  三子均取值正确，约 45.0、56.6、63.4 秒，主任务约 62.6 秒。
  90% 和 85% 两档均观察到摘要压缩，续轮能取回两个案号。
- **Graph 的同项目回归。** TP2 两次真实 TUI，从首个模型请求到最后响应结束
  分别 47.8、51.9 秒。修正 TUI 探针后的 Eager 对照为 194.0 秒，工具轮次、
  回复长度略有不同。两个未触发模型请求的初始 Eager 样本排除。TP4 Graph
  成功重跑为 40.6 秒；首次 TP4 探针把思考中的标记提前当成完成。
- **Graph 的长历史与委派。** 主 230285 输入，三个子任务各 39804，四路重叠
  并正确取证；三子约 48.7～49.4 秒，主约 61.2 秒，KV 峰值 20.4%、抢占 0。
  Fork 130465 输入命中 129792，约 1.04 秒取证；独立 Spawn 8786 输入，
  约 1.24 秒。自动压缩有开始、摘要及结束事件，续轮取回两个早期记录。
- **限额、取消和回退。** 本地 8 次派生准入 3 次，其余明确拒绝。初次隔离验收
  改限额为 4、8 时分别准入对应数量，各档 DSH 峰值 RSS 约 362、369、380 MiB，
  后端仍为 4 序列。嵌套深度 2 与显式在线子路由在请求前被拒绝，取消后可再派，
  批末活动子 Agent 为零。本地流程在线记录桩为零，在线 DeepSeek 另做连通性问答通过。

单实例的非流式、SSE、工具参数、`tool_call_id` 回传、思考字段、无效或缺失密钥 401、
超窗 400 均通过。4 条运行加 4 条等待后额外请求得 503，取消执行和等待请求后队列归零，
其他请求继续。初次验收的重复启动和抢同卡均被拒绝。Graph 在日常端口 18038 烟测后
回滚到相同模型 ID 和原生窗口的 Eager，原配置校验值一致。性能实测结束后相关卡回到约
23 MiB；长输出批则保留正在使用的服务。

## 单用户 Turbo 性能上限

### 环境与对照方法

2026-11-23 在现有 8 张 A100-SXM4 80 GB 上复测。GPU 对均为 NV12，GPU 0–3 和 4–7
分别对应两路 AMD EPYC 7642 的 NUMA 节点，合计 96 个 CPU 核和约 1 TiB 主机内存。
驱动 580.82.07，单卡功率限制 400 W，最高 SM 时钟 1410 MHz，显存时钟 1593 MHz。
复用 `infer` 内的 vLLM 0.34.0、PyTorch 2.14.0、CUDA 13.0、NCCL 2.30.7
和 Transformers 5.22.2。空闲卡启动前约占 23 MiB。原单用户测试实例经用户确认空闲后停服。
3 秒采样中，显存占用超过 60000 MiB 且 GPU 利用率至少 80% 时，各卡 SM 时钟中位数为
1410 MHz，温度样本范围 27–68 ℃。实验结束时八张卡均回到 23 MiB。

各纯 Graph 实例保持 FP8 Marlin、BF16 KV、FP32 DeltaNet 状态、`FLASH_ATTN`（FA2）、
262144 总窗口、16384 输出上限、8192 批 token 预算、1664 长预填充分块和 4 个运行席位。
API 起步使用同一组合成代码及前中尾证据，`temperature=0`，关闭思考。等长解码和容量组
用 `--full-output` 固定生成量，检查服务端实际 `usage`、结束原因和三处证据。
冷测的 `cache_salt` 唯一，热测紧接着复用相同请求，记录实际命中 token 数。
服务先经就绪检查和短请求预热。前缀冷测与磁盘编译缓存分别记录。

- 单请求 TPS 使用 SSE 的 `(实际输出 − 1) / (末块时间 − 首块时间)`，TPOT 取倒数。
  TTFT 从客户端发起请求到收到首个生成块。MTP 可把多个 token 装进一个 SSE 块。
  块间 P95 针对 SSE 间隔样本，引擎直方图、每请求 E2E 和整组 TPS 独立列出。
- DSH 使用本机 dsh-core 0.1.5-rc.1 和 TUI profile 0.14.0 的 SDK，在临时 Python 项目中
  实际读文件、派发子 Agent、运行测试、分两轮改代码、Fork 继承上文并生成交接报告。
  记录任务完成时间、自然生成长度和实测流重叠数。隔离网关对照使用同一账号和同四张 GPU。
- 单卡在 GPU 6，两卡在 2、3，首轮四卡在 0、1、4、5。独立实例可在互不重叠的 GPU 上并行采集，
  共用主机。八卡阶段独占 GPU。复本对照将两种拓扑固定在 GPU 2、3、4、5。

### 等长输出与缓存

8K 输入、实际生成 2048 tokens，每档各三次冷测与三次热测。区间为三次实测最小值到最大值。

| Graph | 冷 TTFT 中位数（s） | 冷 TPOT 中位数（ms） | 冷 Decode TPS 中位数及区间 | 热 TTFT 中位数（s） | 热命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP1 | 2.700 | 20.652 | 48.422（48.415–48.426） | 0.301 | 7488 |
| TP2 | 1.456 | 13.152 | 76.035（76.010–76.036） | 0.191 | 7488 |
| TP4 | 0.840 | 8.841 | 113.103（113.077–113.105） | 0.162 | 7488 |
| TP8 | 0.571 | 7.389 | 135.336（135.330–135.352） | 0.175 | 8064 |

TP4 比 TP2 提高约 49% 的单请求解码速率。TP8 再提高约 20%，热 8K 的 TTFT
已接近固定请求开销。TP1 省去跨卡规约，仍需单张卡读取全部模型权重，实测是四档中最慢。

首轮长请求实际生成 4096 tokens。末列的窗口请求使用 261888 输入加 256 输出，
各档都取回三处证据，且实际结束原因为 `length`。

| Graph | 32K 冷 TTFT / TPS | 128K 冷 TTFT / TPS | 近 256K 冷 TTFT / 热 TTFT |
| --- | ---: | ---: | ---: |
| TP1 | 11.790 s / 45.978 | 63.626 s / 39.330 | 171.596 s / 未测 |
| TP2 | 6.323 s / 72.351 | 33.123 s / 63.244 | 88.237 s / 1.085 s |
| TP4 | 3.616 s / 108.941 | 18.276 s / 94.706 | 48.102 s / 0.865 s |
| TP8 | 2.361 s / 129.494 | 11.005 s / 110.379 | **28.136 s** / 0.802 s |

TP8 满窗数值为三次冷、热重放的中位数。冷测范围 28.118–28.188 秒，热命中
261632 tokens，TP2、TP4 为 261248。TP1 的窗口容量通过，冷首响超过 120 秒验收目标。
缓存命中大幅减少预填充，长历史的 Decode 仍需读取已有 KV。

四卡补测使用 GPU 0、1、6、7。合并首轮与补测，128K 三次冷 TTFT 的中位数为
18.276 秒（18.256–18.295），解码中位数为 94.68 tokens/s。近满窗三次冷 TTFT 中位数
48.000 秒（47.844–48.102），TP2 的三次中位数为 88.191 秒（88.038–88.237）。
近满窗冷测的引擎内部 Prefill 时间，TP1 单次为 171.00 秒，TP2、TP4、TP8 的三次
中位数分别为 87.61、47.40、27.58 秒。客户端 TTFT 还包含请求处理和首块传输。

### 显存、计算与通信

| Graph | 每卡加载权重 | 引擎报告的 KV 容量 | 从提交启动到监听 | Graph 捕获每卡 |
| --- | ---: | ---: | ---: | ---: |
| TP1 | 27.90 GiB | 529986 | 48 s | 约 1 s / 0.10 GiB |
| TP2 | 14.17 GiB | 1504478 | 54 s | 约 1 s / 0.10 GiB |
| TP4 | 7.15 GiB | 3472186 | 54 s | 约 1 s / 0.10 GiB |
| TP8 | 3.59 GiB | 3617321 | 146 s | 约 1 s / 0.10 GiB |

采用现有编译缓存。TP8 首轮 `init engine` 包括缓存建模和预热，共 96.05 秒，
启动后的首个请求仍记录到 Triton JIT。TP8 诊断首试的 `--observability-config` 由 CLI 拒绝，
用本版支持的 `--cudagraph-metrics` 重跑。运行期统计观察到 Decode 使用 `FULL`，
Prefill 使用 `NONE`。保留 `FULL_DECODE_ONLY`，TP2 的 `FULL_AND_PIECEWISE`
对照见前文。 [vLLM CUDA Graph 模式](https://docs.vllm.ai/en/latest/design/cuda_graphs/)

模型有 24 个 Q 头和 4 个 KV 头，头维度为 256。TP4 和 TP8 都保留每卡一个完整 BF16 KV 头，
TP8 每个全注意力 KV 头被复制两次。16 个层合计每 token 每卡 16 KiB，满窗约 4 GiB/卡，
另有分页与 Gated DeltaNet 状态。继续增加 TP 可分摊权重读取和预填充计算，
每卡的长历史 KV 读取不会按 4→8 的比例下降。A100 SXM4 80 GB 的规格带宽为 2039 GB/s，
FP8 权重走 Marlin 解量化的 BF16 路径。 [NVIDIA A100 规格](https://www.nvidia.com/en-us/data-center/a100/)

短时 CUDA trace 在热 8K Decode 中采集 20 个迭代。TP1、TP2、TP4 和 TP8 的每个 rank 都记录到
20 次 `cudaGraphLaunch`。下表先按 rank 计算各类命名内核占 GPU 内核时长总和的比例，
再取中位数。NVLink 来自另一次热 8K / 512 输出测试的每卡发送计数差，包含剩余预填充。

| Graph | Marlin | 全注意力 | 自定义跨卡规约 | NCCL 内核 | NVLink 发出 / 卡 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP1 | 77.63% | 3.79% | 0% | 0% | 0 |
| TP2 | 65.79% | 5.75% | 6.74% | 0.15% | 约 1.74 GiB |
| TP4 | 56.79% | 7.58% | 10.43% | 0.28% | 约 3.55 GiB |
| TP8 | 45.25% | 7.75% | 24.35% | 0.34% | 约 5.12 GiB |

TP8 的 NVLink 采样请求用时 3.94 秒。高频小规约的同步时间已占可观比例，
链路平均字节速率仍远低于硬件峰值。CPU 系统性能计数器受本机权限限制，
本轮用 CUDA API 事件识别 Graph 重放。
TP2 热短 Decode 的 Marlin 占用最高，权重读取、解量化与矩阵乘法是主要 GPU 内核开销。
输入变长后，注意力读取历史 KV 的开销上升。

### MTP 的速度与停顿

本地权重索引含 22 个 `mtp.*` 张量。启用三个草稿 token 后，引擎日志确认加载 MTP，
运行期以四个 query token 进行一次 `FULL` Graph 验证。TP4 的三次 8K 冷测，
实际生成各 2048 tokens，解码中位数为 194.63 tokens/s，TPOT 为 5.138 ms。
接受率 85.13%–85.81%，平均接受长度含主模型 token 约 3.56。
客户端 SSE 块间 P95 从纯 Graph 的约 9 ms 增至约 19 ms。生成速率和流式停顿需要分别评估。

同一 TP4 上，32K 冷输入和 4096 实际输出时，MTP3 减至 92.89 tokens/s，
低于纯 Graph 的 108.94，草稿接受率仍为 84.64%。多 query 验证和草稿层都会访问历史，
上下文增长后，每轮处理成本可能超过多接受几个 token 的收益。接受率衡量草稿命中，
整体速度还取决于这些读写和计算开销。128K / 4096 的接受率为 85.35%，实测速率进一步降至
31.06 tokens/s，纯 Graph 为 94.71 tokens/s。四个并行 8K 请求各输出 1024 时，
MTP3 的整组 TPS 为 435.50，纯 Graph 为 318.59，冷组耗时 9.41 秒和 12.86 秒。
[vLLM 0.34.0 推测解码参数](https://docs.vllm.ai/en/v0.34.0/features/speculative_decoding/)

TP2 + MTP3 用相同输出量，8K 冷三次中位数为 147.50 tokens/s。32K 单次为 77.10，
纯 Graph 为 72.35。这点速度收益伴随 SSE 块间 P95 增至约 44.8 ms。
到 128K，MTP3 降至 27.65，纯 Graph 为 63.24。当前在确认为短上下文的任务上才有明确收益，
收益随 TP 和历史长度变化。

TP8 + MTP3 是本轮 8K / 2048 的单请求最快档。三次冷测中位数 218.82 tokens/s，
范围 213.39–226.69。草稿接受率 82.57%–89.61%，中位 85.33%，实际 TPOT 中位数 4.57 ms。
相较 TP4 + MTP3 再增加四卡，速率提高约 12%。
在 128K / 4096 对照中，TP8 + MTP3 为 29.14 tokens/s、34.32 ms/token，接受率为 76.47%，
纯 Graph 为 110.38 tokens/s。三个 TP 档的 MTP3 长窗结果都低于对应的纯 Graph。
本轮 MTP 深度固定为 3，MTP1、MTP5 保留前文的历史结果。

本机安装版已有 N-gram 与 GPU Suffix 实现。它们通过匹配既有 token 片段提议草稿，
更适合查找复制和重复编辑场景。默认 Suffix 还使用已完成请求的语料，影响复现条件。
本轮只读检查这两条路径。 [vLLM Suffix Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/)

### 连续批处理和长短混跑

每条输入 8192、实际输出 1024，冷前缀同时提交。每个档位一组。TPS 列是整组产出，
单条列取四并发时四条请求各自 Decode TPS 的中位数。

| Graph | 1 / 2 / 4 请求的整组 TPS | 四并发单条 Decode TPS | 四并发整组耗时 |
| --- | ---: | ---: | ---: |
| TP2 | 68.46 / 122.01 / 202.22 | 70.44 | 20.26 s |
| TP4 | 102.88 / 185.92 / 318.59 | 106.47 | 12.86 s |
| TP8 | 125.06 / 216.66 / 394.38 | 124.12 | 10.39 s |

TP2 对照 `max-num-seqs=1/2/4`，单请求 TPOT 都约 13.2 ms，四并发整组分别用
59.73、33.54、20.26 秒。保持四个运行席位覆盖主 Agent 加三个子 Agent。
保留 8192 批预算和 1664 长预填充分块，先前 832 分块的尾延迟和整组耗时对照见上文。

混跑为 128K 主请求加三个 32K 短请求，先等三个短请求各自出首块，再发送主请求。
每条都实际输出 2048。短请求指标汇总三条请求，停顿为三个流中最长的一次。
每档一组冷测和相同内容的一组热测。

| Graph | 冷短请求 TPOT 中位数 | 冷最长 SSE 停顿 | 冷整组 | 热整组 | 冷 KV 峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP2 | 35.93 ms | 697.73 ms | 93.79 s | 39.84 s | 16.13% |
| TP4 | 21.86 ms | 383.71 ms | 56.43 s | 25.29 s | 7.01% |
| TP8 | 17.60 ms | 218.56 ms | 44.20 s | 22.67 s | 6.65% |

三组皆无抢占。长预填充与短解码共享计算轮次，冷长请求使短请求 TPOT 明显上升。
四卡降低这类干扰的幅度最大，八卡相对四卡把冷批次缩短约 22%，热批次缩短约 10%。

### 真实 DSH 工作流

| 直连 Graph | 主 Agent + 一个子 Agent | 主 Agent + 三个子 Agent | 三子轮总输出 |
| --- | ---: | ---: | ---: |
| TP2 | 161.47 s，阶段一提前修完两处，流程未通过 | 142.93 s，通过 | 11473 |
| TP4 | 96.76 s，观察到两个子流，归为筛选样本 | 88.23 s，通过 | 11487 |
| TP8 | 61.21 s，通过 | 69.16 s，通过 | 11853 |

每列为首轮筛选的单次记录，包含读取文件、委派、等工具结果、两轮修复与测试、Fork 以及
交接报告。三子轮都观察到最多三个子流，四卡和八卡观察到父子共四条模型流。
输出长度由模型自然决定。TP2 一子按同样上限复测成功，耗时 106.84 秒。
后续同卡数比较固定测试账号和子 Agent 上限。

同四张 GPU 的对照使用一个测试账号和四条网关在途席位。两种拓扑走同一 Gateway。
配对的 DSH 测试使用相同预设和工作流，允许自然生成。下表仅用完成操作和检查的样本计算时间。

| GPU 2、3、4、5 | 一子任务 | 三子任务成功数 | 三子任务成功耗时 |
| --- | ---: | ---: | ---: |
| TP4×1 | 94.58 s | 3/3 | 中位数 89.86 s，87.16–99.86 s |
| TP2×2 | 139.86 s | 2/3 | 117.72 s、150.44 s |

TP2×2 的另一轮在 116.51 秒结束，折扣金额测试仍失败。两种拓扑都有实际并行子流。
三子样本的报告长度和工具调用次数各有差异，失败样本和各轮 token 数保存在 JSONL。
模型副本能分摊不同请求，主 Agent 的长预填充和后续长报告仍由单个 TP2 实例完成。
成功三子轮中，实际输出区间有重叠的子代理流，按轮计算平均 TPOT，TP4×1 为
9.13、9.80、10.63 ms，TP2×2 为 12.68、12.87 ms。
最长子代理块间停顿分别为 491.20 ms 和 317.21 ms。

固定主请求晚 7 秒到达的冷混跑，两档都使用一个账号和相同的 128K + 3×32K 输入，
四条均实际输出 2048。TP4×1 全批 55.84 秒，短请求 TPOT 中位数 21.18 ms。
TP2×2 全批 75.56 秒，短请求中位数 15.88 ms，其中与长请求共用副本的一条为 32.63 ms。
两副本各最多运行两条。两档网关均未堆积，路由排队字段最大分别为 5.3、4.6 ms。
引擎 KV 峰值分别为约 7.0% 和两副本的 4.9%、11.4%，均无抢占。

TP4×1 的长历史 Fork 样本为 49225 输入、48256 缓存命中，完整工作流 99.11 秒。
TP2×2 的对应样本为 47269 输入、46592 命中，工作流耗时 123.01 秒。
四卡直连另通过了 141270 输入的 Fork，命中 8320，完整工作流 211.24 秒。
Fork 的耗时取决于实际继承量及缓存命中，两轮用例的命中比例差别很大。
四卡长会话测试观测到 `compaction/start`、`summary`、`end`，压缩前实际输入
最高 230215。续接后召回两处事实，任务耗时 65.29 秒。

### Turbo 长输出与资源取舍

同一 TP4 Graph 引擎在 GPU 0、1、6、7 上完成两条容量用例。均实际生成到上限，
`finish_reason=length`，前、中、尾证据正确，每卡峰值 65086 MiB。

| 输入 | 实际输出 | 总窗口 | 冷 TTFT | TPOT | 完整耗时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 196608 | 8192 | 204800 | 31.78 s | 11.45 ms | 125.56 s |
| 245760 | 16384 | 262144 | 43.97 s | 12.36 ms | 246.52 s |

近满窗同时有两种验收。261888 + 256 用于比较最大输入的首响，245760 + 16384 用于
验证完整输出预算。自然任务另记录完成标记以及实际生成长度。

以相同的 `synthesis192-extended` 合成审计、196608 输入、16384 输出上限、关闭思考和
`temperature=0` 对照了自然生成。三轮皆冷前缀且自然停止，三处证据、全部标题及完成标记正确。

| 配置 | 实际输出 | 冷 TTFT | 完整耗时 | 判定正确 |
| --- | ---: | ---: | ---: | ---: |
| TP4，诊断配置 | 12683 | 31.77 s | 176.60 s | 223/224 |
| TP4，原生参数复测 | 12683 | 31.92 s | 176.67 s | 223/224 |
| TP2，对照 | 13635 | 57.59 s | 291.67 s | 224/224 |

该审计用例的四卡逐条校验未通过。窗口容量、API 和 DSH 功能验收单独通过。
两卡配置适合继续复用已验的严格审计流程。

正式 `start turbo` 使用原来的 18038 端口、模型 ID 和密钥。已验健康检查、鉴权、非流式、
SSE、工具参数与结果回传，以及 Off、Low、Medium、High 四档思考。重复启动收到停服提示。
正常调度上限为 4 运行加 4 排队，满载返回 503，取消后引擎恢复 0/0。
`restart graph` 实际恢复 GPU 0、1 的 TP2，重新通过 API 烟测，随后停服并释放显存。
DSH 渲染后的本地长输出、子任务及在线 provider 均可见。正式日常命令见 [README](../../README.md#四卡-turbo)。

Turbo 使用 TP4、`FULL_DECODE_ONLY`、4 个运行席位、8192 批 token 和 1664 长预填充
分块。相对普通 TP2，单请求短解码提升约 49%，接近满窗的冷首响下降约 46%。
四卡约占 254 GiB 显存，八卡约占 509 GiB。TP8 适合有八张空闲卡且优先压低
冷长请求 TTFT 的场合。四卡已取得大部分短窗交互收益，还能与默认共享 `tp2x2` 错开 GPU。
MTP3 的短窗收益和长窗退化使它更适合独立实验。

当前限制还包括 A100 的 BF16 计算、长历史 KV 读取和每层跨卡同步。框架侧可另测降低长历史
推测验证开销的路径，或在独立环境验证不同 Attention 内核及 KV 格式。保留 256K 取证、
工具和长输出的通过条件。需要原生 FP8 Tensor Core 的路线要使用支持该精度的 GPU，
例如 Hopper，并在相应推理框架上复验。 [NVIDIA 精度与硬件支持矩阵](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)

### 复现本轮单用户对照

在项目根目录使用空闲 GPU。以下脚本为各档建立临时 overlay，端口和密钥与日常服务隔离。
每次只启动选择的档位。执行 TP8 前确认八张卡都可用。

```bash
cd /mnt/data2/yxj/LLM_infer
infer_python=/mnt/data2/yxj/conda/envs/infer/bin/python
trial_dir=$(mktemp -d /tmp/qwen-turbo.XXXXXX)
"$infer_python" -B - "$trial_dir" <<'PY'
from pathlib import Path
import sys
import yaml

run = Path(sys.argv[1])
groups = {1: [6], 2: [2, 3], 4: [0, 1, 4, 5], 8: list(range(8))}
for tp, gpus in groups.items():
    cfg = {
        "service": {"name": f"qwen-turbo-study-tp{tp}", "gpus": gpus,
                    "key-file": str(run / "api.key")},
        "engine": {"port": 18300 + tp, "tensor-parallel-size": tp},
    }
    (run / f"tp{tp}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

overlay="$trial_dir/tp4.yaml"
./scripts/serve_qwen.sh --overlay "$overlay" start
./scripts/serve_qwen.sh --overlay "$overlay" status
```

显示就绪后执行。第一条用于预热。比较 MTP3 时把归档中的
`speculative-config` 合入临时 overlay 的 `engine`，保持请求参数和实际输出量相同。
[归档 MTP3 参数](../../configs/archive/experiments/vllm-mtp3.yaml)

```bash
bench=( "$infer_python" -B scripts/bench_qwen_api.py --overlay "$overlay"
        --output "$trial_dir/api.jsonl" )
"${bench[@]}" --group 8192
"${bench[@]}" --group 8192 --output-tokens 2048 --full-output --warm --repeats 3
"${bench[@]}" --group 32768 --group 131072 --output-tokens 4096 --full-output --warm
"${bench[@]}" --group 261888 --output-tokens 256 --full-output --warm --repeats 3
"${bench[@]}" --group 8192 --group 8192,8192 --group 8192,8192,8192,8192 \
  --output-tokens 1024 --full-output
"${bench[@]}" --group 131072,32768,32768,32768 --output-tokens 2048 \
  --full-output --warm --long-after-short

"$infer_python" -B scripts/bench_qwen_dsh.py --overlay "$overlay" --children 3 \
  --output "$trial_dir/dsh.jsonl"
./scripts/serve_qwen.sh --overlay "$overlay" stop
```

同卡数副本比较复用 `serve_cluster.sh`。复制 [cluster.yaml](../../configs/cluster.yaml)
到临时目录，使用独立名称与闲置回环端口，设 `max-inflight: 4`、
`default-user-parallel: 4`，定义 `[[2,3,4,5]]` 和 `[[2,3],[4,5]]` 两档，
为该实验创建一个并发上限为 4 的测试账号，以私有文件提供密钥。
各档就绪后用同一工作负载，切换档位前停止临时集群。

```bash
"$infer_python" -B scripts/bench_qwen_api.py multi \
  --config "$trial_dir/cluster.yaml" --keys "$trial_dir/accounts.json" \
  --workload configs/bench-long.yaml --output "$trial_dir/replicas.jsonl" \
  --scenario turbo-agent1 --scenario turbo-agent3 --scenario turbo-agent3 \
  --scenario turbo-agent3 --scenario turbo-fork32 --scenario turbo-mix
```

## Qwen 百万上下文

### 设置与资源预算

以日常 FP8 权重、BF16 全注意力 KV、FP32 DeltaNet 递归状态和 `FULL_DECODE_ONLY` 为基线。
只有独立的 1M 实例通过 `hf-overrides.text_config.rope_parameters` 启用静态 YaRN。扩展倍率 4，
原位置数 262144，保留原有 mRoPE 和旋转维度。对外窗口 1,000,000 包含模板、输入和输出。
原生 256K 仍用原始模型配置。 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.8-27B-FP8#best-practices) ·
[vLLM 官方配方](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)

本机 vLLM 0.34.0，PyTorch 2.14.0+cu130，Transformers 5.22.2，NCCL 2.30.7。
8×A100-SXM4 80 GiB，SM80，任意两张之间均为 NV12。按 16 层全注意力、4 KV 头、每头 256 维、
BF16 的 K/V 计算，百万 token 共需约 61.04 GiB 的全注意力缓存。TP2 约 30.52 GiB/卡，
TP4 约 15.26 GiB/卡。TP8 每卡至少一个 KV 头，复制部分头后仍为约 15.26 GiB/卡。
48 层 Gated DeltaNet 的一个逻辑检查点总有效数据约 146.8 MiB，实际池还涉及分页对齐、多检查点、
激活与 Graph 空间，容量以引擎日志为准。 [vLLM 混合 KV 管理](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)

TP2 原生服务启动日志为 14.17 GiB/卡权重，KV 池 1,504,478 tokens。TP4 1M 的权重
约 7.23 GiB/卡，Graph Capture 约 0.08 GiB/卡，实测引擎 KV 池 3,528,973 tokens。
这些数字反映池的容纳能力，调度仍使用 `max-num-seqs=1`，GPU 进程占用包含预分配。
冷运行期间，对 TP4 一次读取进程组 `smaps_rollup` 的 PSS 合计约 10.1 GiB。
999,744-token 合成请求在本地 tokenizer 校准后的 JSON 大小约 2.09 MiB。

### 验收口径

- 容量测试使用固定预算的 SSE 请求，核对服务端 usage 和窗口边界。每组先用独立 cache salt 冷测，
  再用相同请求和 salt 热测。首字包含客户端 JSON 编码与传输。TPOT 是首尾流式事件跨度除以实际输出减一。
- 准确性测试比较前、中、尾三处独立编码。关联台账另核对三处记录共同决定的余额，输出按实际
  `finish_reason`、推理 token 和答案计量。
- DSH SDK 用临时 Python 项目执行读文件、子 Agent、修复、跑测试、Fork、交接与自动压缩。
  DSH 单独配置长模式的首段空闲超时，主路由声明 1,000,000，总窗口 90% 为自动压缩阈值，
  普通子 Agent 仍用 65,536。服务器回环验收和 Windows 桌面版验收分别记录。

### TP4 分档容量和取证

| 配置 | 输入 + 输出 | 冷 TTFT（s） | 热 TTFT（s） | 热命中（tokens） | 冷 TPOT（ms） | 冷 KV 池峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TP2 原生回归 | 261888 + 256 | 87.805 | 1.055 | 261248 | 18.006 | 17.54% |
| TP4 YaRN | 261888 + 256 | 47.941 | 0.878 | 261248 | 10.941 | 7.58% |
| TP4 YaRN | 524288 + 256 | 143.228 | 1.677 | 524160 | 13.358 | 15.02% |
| TP4 YaRN | 786432 + 256 | 284.893 | 2.402 | 786240 | 18.848 | 22.41% |
| TP4 YaRN | 900000 + 256 | 360.436 | 2.833 | 899392 | 17.493 | 25.60% |
| TP4 YaRN | 999744 + 256 | 434.605 | 3.083 | 999232 | 20.212 | 28.41% |
| TP8 YaRN | 999744 + 256 | 240.632 | 3.097 | 999488 | 18.140 | 26.42% |

各行各执行一次冷测和热测。服务端报告的 token 计数与目标一致，冷测命中 0，所有请求均通过前中尾
取证且无 KV 抢占。TP4 每卡峰值约 65,092 MiB（63.57 GiB，含预分配的缓存池）。
满窗口冷预填充约 7 分 15 秒，热前缀可大幅缩短等待。常用 256K 的服务仍按原生配置启动。

TP8 同配方把首次等待缩短 44.6%，引擎 KV 池为 3,789,191 tokens，每卡峰值 65,154 MiB。
两组热前缀的首字都约 3.1 秒。冷预填充占用约 1,738 GPU 秒（TP4）和 1,925 GPU 秒（TP8）。
日常独立 1M 入口选 TP4。验证 TP8 时使用独立临时覆盖文件，将 GPU 改为 0–7、TP 改为 8，
用端口 18041 和独立 tmux 服务名。两组沿用相同的 YaRN、KV、预填充批量和单活动序列设置，
单请求容量对照使用原归档的总在途上限 2。

### 跨位置台账与长输出

TP4 在 983,616 输入和 16,384 输出预算下执行资产台账核对。开头给出初始数量，中部按路由选择增量，
末尾按测试记录选择核销并提供一条应忽略的干扰记录。冷热两轮都返回三处正确编号及精确余额。
两轮均自然结束，实际输出 4415 tokens，其中 845 为推理。冷、热首字 422.21、3.04 秒，
TPOT 为 20.80、20.81 ms。热请求命中 983,424 tokens。输出还包括交接说明和测试代码草案。
自动判分覆盖编号和余额，代码执行正确性由下方独立 DSH 工作流验收。

### DSH 长流与排队

归档初始的 1 条执行、1 条等待在父子 Agent 同时提交时产生 503。更新后的 1 条执行、3 条等待通过
满队列 503、取消等待项和运行项、恢复生成与队列归零的验收。

长模式的 DSH 超时设置之外，本机 Node v24.21.0 的 HTTP body 在约 301 秒无字节时触发
`UND_ERR_BODY_TIMEOUT`。310 秒回环 SSE 对照中，`qwen_sse.keepalive` 每 15 秒发一条 SSE 注释，
客户端收到 20 条心跳及最终事件。以引擎产生的首个有效内容计 TTFT，心跳不参与统计。

本机 Pi-ai 用最近一次 usage 加上新增消息的粗估长度分配输出。新增文本按四字符/token 估计，
另保留 4096 tokens。原合成历史的 ` ledger` 实际每次重复为一个 token、七个字符，
导致模型收到 874,878 输入后被客户端限制到 1 输出。改用经本地 tokenizer 校验的四字符填充后，
同样的 860,000-token 新增量在夹具中可保留 8192 输出预算。真实长文档的估算误差仍随文本而变，
分多轮追加时客户端可以利用上轮服务端 usage。

压缩夹具完整通过，用时 515.90 秒。第三轮实际输入 928,748 tokens，命中 850,304，首字 58.27 秒。
观测到 `compaction/start`、`compaction/summary`、`compaction/end`。续轮输入为 468,937，
没有命中原前缀，首字 119.32 秒，准确找回两个早期案号。压缩后的首次请求可能重新预填充。

临时 Python 项目的工作流完整通过，用时 479.17 秒。两个普通子 Agent 参与分析，父 Agent
复现测试失败，分两轮修复折扣金额和输入检查，最终两项单元测试通过，原测试文件字节不变。
父请求导入长历史时用 874,439 输入，首字 341.10 秒。Fork 用 874,645 输入，命中 874,432，
首字 3.24 秒，准确取回早期发布编号。交接报告实际输出 3857 tokens。
整组无队列拒绝和 KV 抢占。在途流可重叠，推理按一个运行席位排队。

2026-11-24 完成双模型改动后，用同一日常 Qwen 主配置启动隔离的 TP2 网关回归。Chat Completions、
Responses、SSE、工具回传、思考、超窗拒绝与鉴权均通过。后端实际按 261,888 输入加 256 输出完成
原生窗口取证，冷 TTFT 87.80 秒，TPOT 17.92 毫秒，峰值 65,066 MiB/卡。实例停服后确认释放 GPU，
记录为 `qwen-256k-regression`。[本轮脱敏 JSONL](qwen-million-20261123.jsonl)

### 复现

从项目根目录启动 [1M 配置](../../configs/vllm-long.yaml)，看到 `health` 就绪后在 `infer` 环境运行。

```bash
./scripts/serve_qwen.sh --long start
./scripts/serve_qwen.sh --long health
overlay=configs/vllm-long.yaml
python -B scripts/bench_qwen_api.py --overlay "$overlay" --group 261888 --group 524288 \
  --group 786432 --group 900000 --group 999744 --full-output --warm --output /tmp/qwen-capacity.jsonl
python -B scripts/bench_qwen_api.py --overlay "$overlay" --group 983616 --output-tokens 16384 \
  --linked-ledger --reasoning-effort medium --warm --output /tmp/qwen-ledger.jsonl
python -B scripts/smoke_qwen_api.py --overlay "$overlay"
python -B scripts/smoke_qwen_api.py --overlay "$overlay" --scheduler
python -B scripts/bench_qwen_dsh.py --overlay "$overlay" --children 2 --fork-history 860000 \
  --timeout 1500 --output /tmp/qwen-long-dsh.jsonl
python -B scripts/bench_qwen_dsh.py --overlay "$overlay" --compact --timeout 1600 \
  --output /tmp/qwen-long-dsh.jsonl
./scripts/serve_qwen.sh --long stop
```

[本轮脱敏 JSONL](qwen-million-20261123.jsonl) 保留容量、台账、工具工作流和故障对照。

## 复现单实例性能

以下在服务器项目根目录执行。先用 `nvidia-smi` 和服务 `status`
确认目标 GPU 和服务无其他工作负载。基准输出放入私有临时目录。

```bash
cd /mnt/data2/yxj/LLM_infer
umask 077
py=/mnt/data2/yxj/conda/envs/infer/bin/python
run_dir=$(mktemp -d)
```

从[配置归档](../../configs/archive/README.md)选择已就绪的 Eager、Graph 或实验服务。
同名服务切换前确认当前请求结束。使用不同 `--label` 区分配置，如使用不同服务名或端口，
为烟测和基准传入启动时的同一 `--config`、`--overlay`。

```bash
"$py" -B scripts/smoke_qwen_api.py
"$py" -B scripts/smoke_qwen_api.py --scheduler
"$py" -B scripts/bench_qwen_api.py --full-output --output-tokens 512 --warm \
  --group 8192 --group 32768 --group 65536 --group 131072 --group 261888 \
  --group 32768,32768 --group 65536,65536,65536 \
  --group 131072,32768,32768,32768 --group 261888,32768,32768,32768 \
  --label graph --output "$run_dir/single.jsonl"
"$py" -B scripts/bench_qwen_api.py --full-output --output-tokens 512 --warm \
  --group 261888,32768,32768,32768 --long-after-short \
  --label graph-short-first --output "$run_dir/single.jsonl"
```

近满窗自动把生成预算收为 256。用 `--repeats 2` 复测选中档位。
实现参考 [vLLM CUDA Graph 设计](https://docs.vllm.ai/en/latest/design/cuda_graphs/)、
[Qwen3.8-27B 官方配方](https://recipes.vllm.ai/Qwen/Qwen3.8-27B)、
[vLLM 草稿接受指标](https://docs.vllm.ai/en/latest/features/speculative_decoding/acceptance_metrics/)。

## 原始数据

| 原始记录 | 可核对的字段 |
| --- | --- |
| [performance-20261121.jsonl](../performance-20261121.jsonl) | 265 条记录，其中 156 组 `api_benchmark`。按 `label`、`cache`、`targets`、`start_policy` 筛选，逐条响应在 `requests`，引擎指标在 `engine_histograms`。另含启动、Graph 重放、MTP 与 DSH 回归。 |
| `~/.local/state/llm-infer/validation/{bench,final-256k}.jsonl` | 服务器用户私有的初次 256K 验收，含分档长度与 Eager 最终调度满窗对照。同目录的 `tp2-fair.jsonl`、`tp2-graph.jsonl`、`tp1.jsonl`、`tp4.jsonl` 等记录调度和 TP 对照。 |
