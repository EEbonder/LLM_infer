# 长上下文、长输出和 DSH 工作流

本报告区分真实交付、固定长度容量、每轮预算和多用户压力。硬件与延迟测法见[测量口径](inference-optimization.md#环境与测量口径)。

## 长输出与真实负载

长输出补测使用日常 TP2×2（GPU 2–5），16K 专用 API 在空闲 GPU 6、7 上单独运行。
测试前共享网关无启用账号与在途流量，使用独立临时账号。当时主实例的输出上限为 8192，
独立实例用 16384。基础模型、量化、KV 与 Graph 同日常配置。

### 自然生成的交付任务

这是实测输出长度。交付使用有可验证证据的合成研究归档和代码任务。

| 任务 | 拓扑 | 输入 | 实际输出 / 上限 | 结束 | TTFT | TPOT | E2E | 交付检查 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| script8 | TP2×2 | 8,192 | 3,723 / 4,096 | `stop` | 1.50s | 13.2ms | 50.5s | 通过 |
| inventory32 | TP2×2 | 32,768 | 5,120 / 5,120 | `length` | 6.22s | 13.8ms | 77.0s | 未通过 |
| modules64 | TP2×1 | 65,536 | 5,272 / 8,192 | `stop` | 13.74s | 14.6ms | 90.7s | 未通过 |
| audit128 | TP2×1 | 131,072 | 4,715 / 8,192 | `stop` | 33.07s | 15.8ms | 107.7s | 通过 |
| synthesis192 | TP2×1 | 196,608 | 6,194 / 16,384 | `stop` | 57.71s | 17.1ms | 163.6s | 通过 |
| handover240 | TP2×1 | 245,760 | 5,625 / 16,384 | `stop` | 80.02s | 18.0ms | 181.4s | 通过 |
| handover240-ledger | TP2×1 | 245,760 | 4,925 / 16,384 | `stop` | 80.05s | 18.0ms | 168.8s | 通过（64/64 条判定正确） |
| handover240-detailed | TP2×1 | 245,760 | 7,668 / 16,384 | `stop` | 80.00s | 18.0ms | 218.2s | 通过（128/128 条判定正确） |
| synthesis192-ledger | TP2×1 | 196,608 | 7,906 / 16,384 | `stop` | 57.97s | 17.1ms | 193.3s | 通过（112/112 条判定正确） |
| synthesis192-extended | TP2×1 | 196,608 | 13,635 / 16,384 | `stop` | 57.80s | 17.2ms | 291.9s | 通过（224/224 条判定正确） |
| reasoning8 | TP2×1 | 8,192 | 4,096 / 4,096 | `length` | 1.45s | 13.2ms | 55.4s | 未通过 |

脚本初次校准自然结束于 1491 tokens，增加测试用例要求后生成 3723，语法和接口通过。
32K 整理报告截断并缺少完成标记；64K 多文件任务八段代码均能编译，缺少
`test_round_trip`。192K 扩展报告自然生成 13635 tokens，224 条判定全对。
240K 详细交接自然生成 7668 tokens，128 条判定全对。两条都检查了三段证据。
Low 思考样本 4096 输出中含 3922 个推理 tokens、174 个非推理 tokens，交付被截断。
思考、工具调用与正文消耗同一生成预算。

### 容量与显存

| 固定输出场景 | 拓扑 | 输入 + 输出 | 结束 | TTFT | TPOT | E2E |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 日常 8K 输出上限 | TP2×2 | 65536 + 8192 | `length` | 13.79 s | 14.65 ms | 133.8 s |
| 16K 输出与满窗口 | 独立 TP2 | 245760 + 16384 | `length` | 79.57 s | 18.15 ms | 376.9 s |

满窗口请求的 262144 tokens 经服务端 usage 核对，前中尾的三个值均正确。
在同一独立实例、同为 245760 输入时，自然任务生成 5625 tokens，固定容量样本
多生成 10759 tokens。两个样本首包均约 80 秒，TPOT 均约 18 ms，解码从约 101
增到 297 秒。KV 峰值从 16.57% 到 17.27%，两条单卡显存采样峰值均为 65056 MiB。
两条内容不同，数据用于观察长输出的驻留成本。

### TP2×2 多人多轮

A 至 E 的 API 用户先进行真实交付，再附带会话历史调用测试工具，回传结果并核对独立收据。
E 有四位 API 用户和两位真实 DSH 用户。下表 TTFT、TPOT 与 E2E 是首轮中位数
（最小–最大），样本数见输出列。完整工作流包含工具及续轮。

| 场景 | 首轮输出范围 | TTFT 秒 | TPOT 毫秒 | 首轮 E2E 秒 | 首轮交付通过 | 工具回传 | 全流程耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A-ordinary4 | 1,033–3,176（n=4） | 5.77（1.48–11.33） | 14.4（14.1–22.4） | 36.3（26.4–46.6） | 4/4 | 4/4 | 54.1s |
| B-ordinary6 | 885–2,631（n=6） | 5.95（1.49–17.37） | 15.9（14.5–30.7） | 42.3（31.4–44.9） | 6/6 | 6/6 | 66.7s |
| A-sustained4 | 2,555–4,062（n=4） | 5.75（1.48–11.25） | 14.9（14.0–17.1） | 54.2（37.5–60.3） | 4/4 | 4/4 | 73.4s |
| B-sustained6 | 2,551–4,096（n=6） | 7.52（1.49–17.35） | 15.7（14.0–20.5） | 63.1（37.7–96.8） | 4/6 | 6/6 | 110.1s |
| C-extended4 | 3,503–5,120（n=4） | 17.07（9.86–46.78） | 16.1（14.6–32.1） | 97.1（86.3–150.2） | 2/4 | 4/4 | 174.9s |
| D-mixed6 | 1,040–4,096（n=6） | 13.37（1.49–41.57） | 26.5（19.1–52.8） | 105.5（65.5–123.1） | 5/6 | 6/6 | 172.5s |
| E-agent6 | 991–4,096（n=4） | 6.85（1.48–13.38） | 17.9（17.2–24.4） | 46.9（30.5–72.3） | 3/4 | 4/4 | 169.7s |

下表 SSE 停顿和排队纳入各轮 HTTP 请求，吞吐按各实例引擎生成量计，E 的引擎计数包含 DSH。

| 场景 | SSE ITL P95 / n | 最大停顿 | 网关排队最大值 | KV 峰值 | 每实例 / 总吞吐 | 单卡显存峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A-ordinary4 | 14.9ms / 8,937 | 1383.9ms | 2.6ms | 4.93% | 117.2/50.1 / 167.3 t/s | 65,066 MiB |
| B-ordinary6 | 16.2ms / 12,086 | 1434.4ms | 1.5ms | 7.53% | 54.7/128.9 / 183.5 t/s | 65,066 MiB |
| A-sustained4 | 15.0ms / 13,139 | 366.5ms | 1.4ms | 5.04% | 81.7/98.7 / 180.4 t/s | 65,068 MiB |
| B-sustained6 | 16.4ms / 21,784 | 695.5ms | 1.4ms | 7.74% | 97.5/101.7 / 199.2 t/s | 65,068 MiB |
| C-extended4 | 17.6ms / 19,530 | 584.8ms | 5.5ms | 13.97% | 64.7/47.7 / 112.4 t/s | 65,068 MiB |
| D-mixed6 | 19.4ms / 20,144 | 677.4ms | 5.3ms | 13.91% | 75.8/42.0 / 117.8 t/s | 65,068 MiB |
| E-agent6 | 16.2ms / 10,248 | 371.7ms | 1434.0ms | 6.50% | 66.6/121.5 / 188.1 t/s | 65,068 MiB |

初期部分报告早停，持续组增加了代码和测试附录。A sustained 的四份均完整；
B sustained 有两份在 4096 截断，其他交付及工具收据通过。六人组两个实例各约 100
tokens/s，最长流停顿约 0.70 秒。整体耗时增长主要体现在各请求持续生成的时间。

首轮带工具定义的试跑有多条只有核对值的短回答，作为校准保留。正式组首轮给独立
前缀盐，工具定义可能改变首部，工具结果一轮有机会命中。D 末轮六条均命中，
两条 128K 请求各命中 134784 tokens；B 首轮均不命中，末轮有一次跨实例未命中。
早期客户端同步准备续轮模板，持续组改用线程准备，早期 SSE 极值包含客户端因素。

### 长短混跑与下一轮对照

D 的两条 128K 冷请求 TTFT 为 34.93 和 41.57 秒。在相近输入档位的小样本中，
8K 普通请求 TPOT 中位数由 B 的 15.52 ms（3 条）到 D 的 26.51 ms（2 条），
32K 档由 26.93 ms（3 条）到 50.38 ms（2 条）。内容与输出长度有变化。
D 的网关排队最大约 5.3 ms，两个实例引擎排队均时为 0.062 和 0.076 秒，
引擎 Prefill 均时为 8.94 和 13.22 秒，各 9 条请求；KV 峰值 13.91%，抢占为 0。
冷长 Prefill 与 Decode 同批争用算力，是本批短任务抖动的主要来源。
更长的输出会持续占用执行席位并增加整批完成时间。

下一轮可用 B sustained 和 E 对比 TP2×2 与 TP2×3，量化增加副本带来的分流和时长收益。
再用 D 和近 240K 冷输入对比 TP4×2、长预填充分块或独立长请求副本，分别观测 TTFT、
流内最大停顿、并行调度与整批时长。此次长输出只在日常两副本及独立容量实例实测。

## 长输出下的真实 DSH

DSH 验收使用 0.1.5-rc.1 与 TUI 0.14.0，工具测试在临时项目和其工作区权限内执行。

E 的两位 DSH 各派两个并行子 Agent，读取临时 Python 项目，运行工具并按既有权限编辑。
两个任务都经历两项失败、剩一项失败、两项通过，Fork 取回父会话证据，交接报告自然生成
5673 和 6048 tokens。两位分别用时 152.4 和 169.6 秒，完整 E 场景 169.7 秒，峰值
8 执行和 2 等候。首次试跑的验收器没有解包 SDK 工具结果，结论取修正后的复测。

复测共 43 条 DSH SDK 请求，TTFT P50/P95 为 0.452/6.038 秒，TPOT P50/P95 为
14.13/31.82 ms。SDK 增量间隔 P95 15.90 ms（20344 个间隔），最大 1.10 秒。
同组 HTTP 网关排队最大 1.43 秒，两实例合计 188.1 tokens/s。
独立自动压缩夹具用时 116.6 秒、共 5 次模型请求，SDK 最大输入 230220。继续加入历史
后触发 `compaction/start`、`compaction/summary`、`compaction/end`，续轮取证成功。

在第 7 秒关闭已开始的 HTTP 流，网关运行与排队随后归零。该条未收到终止 usage，
客户端实际生成量未知。有效工作负载与容量样本无 429、503、504，KV 抢占为 0。
临时账号已清理，GPU 6、7 的专用实例停止；原 Eager 和日常 TP2×2 的 PID 与测试前一致。

## 输出预算分层与隔离验收

### 生效顺序

验证开始时，正在运行的单实例和两个共享副本快照均为 8192。随后按授权停止原服务，
在独立端口实验。本次正式主配置的引擎上限为 16384，总上下文保持 262144。
设置在进程启动时读取。已经启动的服务应以自己的快照为准。

| 层 | 预算与行为 |
| --- | --- |
| vLLM 0.34.0 | `override-generation-config.max_new_tokens` 提供硬上限。输入的全部聊天模板开销从 262144 中扣除。引擎取剩余窗口、请求预算和硬上限的最小值。 |
| Chat Completions | `max_completion_tokens` 优先于 `max_tokens`。两者都省略时，`get_diff_sampling_param` 将配置中的 `max_new_tokens` 作为默认上界。 |
| Responses | `max_output_tokens` 传入相同的 `get_max_tokens`。省略时同样回落至生成配置。当前网关为无状态 Responses，工具结果由客户端另轮回传。 |
| Gateway | 透传上述字段，使用活动快照在已鉴权的 `/v1/models` 发布副本间最小 `max_output_tokens`。准入为个人 3 条、全局 18 条，45 秒排队限时与 600 秒上游推理限时分别计时。 |
| DSH Provider 与主 Agent | 本地与远程使用 `openai-completions`，投射为 `max_tokens`。模型条目的 `maxTokens` 为日常主路由 8192、长路由 16384。主 Agent 默认进入日常路由，客户端也会按自身估算的剩余窗口收紧请求。 |
| DSH 子 Agent | 普通 Spawn 65536 窗口、4096 输出。大型 Spawn 262144 窗口、16384 输出。Fork 继承已完成历史，使用日常 8192。显式委派预算与其 provider 一致。 |
| Windows DSH | 与服务器启动器共用渲染。读取复制的 YAML，再核对网关发布的模型、窗口和输出上限。远端仍为 8K 或旧网关缺少该字段时，使用日常路由。 |

以装在服务器上的 vLLM 的 `get_max_tokens`、Chat 和 Responses serving 及 DSH 0.1.5-rc.1
的 pi-ai 映射为准。请求可因自然结束、停止条件、长度、超时或取消提前终止。
思考、工具调用、正文都计入生成量。输入、输出若都需要最大预算，先核对模板化后的输入，
例如 192K + 16K 合计 212992，240K + 16K 正好 262144。
[vLLM 引擎生成配置](https://docs.vllm.ai/en/latest/configuration/engine_args/)

### 2026-11-22 输出容量复测

使用现有模型、vLLM 0.34.0、TP2、Marlin FP8、BF16 KV、`FULL_DECODE_ONLY`。隔离网关仍使用 600 秒
推理时限，每个实例内逐条测试，相邻两卡使用 NVLink。固定容量组用相同模板和合成任务，
关闭思考，并令 `min_tokens` 与输出预算相等，长度验证检查前中尾证据、实际输入输出与终止状态。
自然任务仍按章节、代码和结束标记验收。日志仅存指标、状态与验收项。

| 样本 | 实际输入 | 输出预算 / 实际 | TTFT | TPOT | 请求耗时 | KV 峰值 | 网关排队 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K + 8K | 32,768 | 8,192 / 8,192 | 6.23 s | 13.93 ms | 120.33 s | 2.87% | 1.3 ms |
| 64K + 8K（历史） | 65,536 | 8,192 / 8,192 | 13.79 s | 14.65 ms | 133.79 s | 4.98% | 2.3 ms |
| 128K + 16K | 131,072 | 16,384 / 16,384 | 32.88 s | 15.98 ms | 294.71 s | 9.80% | 5.3 ms |
| 192K + 16K | 196,608 | 16,384 / 16,384 | 57.83 s | 17.18 ms | 339.36 s | 14.02% | 7.1 ms |
| 8K + 32K（实验） | 8,192 | 32,768 / 32,768 | 1.50 s | 13.55 ms | 445.50 s | 2.87% | 0.5 ms |每档一条，通过 HTTP 200，`finish_reason=length`，思考 tokens 为 0，前中尾证据均正确。
本轮四档每卡峰值 65056 MiB，KV 抢占和网关排队峰值均为 0，表中排队是请求准入耗时。
这些是固定长度容量数据。历史自然报告的结构、代码和完成情况单独见上节。
此前 240K + 16K 满窗已经实测，这次沿用该数据。

32K 在隔离的 8K 输入场景耗时 445.50 秒，距离 600 秒约 155 秒。
该样本只证明空闲单副本可完成这个请求，并发或长输入可消耗这部分余量。
16K 的 128K 与 192K 样本均在 340 秒内完成。保留网关生产超时 600 秒。

API 回归确认 `/v1/models` 发布 16384，Chat 同时给 32 和 4 时实际采用 `max_completion_tokens=4`。
无预算的单句 Chat 和 Responses 都自然在 2 tokens 结束。Chat 省略预算或显式请求超出硬上限时，
若同时要求至少 16385 tokens，vLLM 都按 16384 的有效上限返回 400。
Responses 设 16 时生成 16 tokens 并标记 `incomplete`。
Chat 和 Responses 的 SSE、工具参数、回传和无状态处理通过既有烟测。

新版路由在 16K 隔离网关跑过一个真实 DSH SDK 工作流。临时 Python 项目有两个子 Agent 并行，
主 Agent 执行修复和两轮单元测试，Fork 取回父历史，交接报告自然完成并生成 5309 tokens。
工作流耗时 137.18 秒，共 24 条模型请求，均走本地默认或普通子任务路由。
长输出路由和大型子 Agent 的 16384 预算通过本机渲染与单测核对，容量数据取自 HTTP；
这次 SDK 工作流沿用日常主路由。另在生成第 7 秒取消，网关执行与排队计数随后归零。
Windows 的真实网络与 TUI 接入仍待在客户端验收。

### 四到六人使用时的影响

此前日常 TP2×2 有 8 个同时执行席位。实测四人和六人续轮的首轮输出约 2.5K～4K 时，TPOT 中位数约
14.9 和 15.7 ms，整组耗时 73.4 和 110.1 秒。同一实例中加入两个 128K 冷请求会放大短请求的
解码间隔，详见[长短混跑](#长短混跑与下一轮对照)。

按已观察到的单请求 TPOT 推算，实际多生成 8192 个 tokens 会延长一个执行席位约两分钟，
也会使该请求在所在 TP2 副本每卡多存约 0.25 GiB 全注意力 KV。并发时实际负载、前缀共享、
线性状态和分页会改变峰值。4～6 人同时生成满 16K 或 32K 的尾延迟及超时率待单独测量。
日常主 Agent 保持 8K，大型任务显式选 16K。32K 只用于隔离实验，600 秒的生产超时保持。

## 百万窗口的长输出与六轮开发

2026-11-24 在 A100 80GB 服务器上依次运行三个独立回环实例。Qwen 1M 使用 TP4 YaRN，
窗口为 1,000,000，权重走 FP8 Marlin，全注意力 KV 为 BF16。DeepSeek V4.1 Flash 使用 TP8、
1,048,576 原生窗口和 FP8 KV。三组均为单活动序列的 `FULL_DECODE_ONLY`，Turbo 使用
固定 5 草稿的 DSpark。Qwen 用 `infer` 的 vLLM 0.34.0，DeepSeek 用
0.34.0rc1.dev1174+g179ebd989 的独立运行时。三组的单次输出上限都是 16,384 tokens。
[Qwen 百万配置](../../configs/vllm-long.yaml) · [DeepSeek Graph](../../configs/vllm-deepseek.yaml) · [DSpark](../../configs/vllm-deepseek-turbo.yaml)

HTTP 请求使用 Chat Completions SSE，关闭思考，温度 0。输入由各模型的 tokenizer 按聊天模板
计算，再从服务端 `usage` 核对。客户端 TTFT 计至第一个有效 SSE 增量，TPOT 用首尾增量间隔除以
实际输出 tokens 减一，E2E 包含整条流。SSE 的间隔按增量分块测量，单个块可含多个 tokens。
引擎排队、预填充、生成、前缀命中与抢占另取 `/metrics`，资源等待与启动耗时在计时之外。
三组均通过健康、鉴权、非流式、流式、工具回传和思考分流烟测。

### 固定 8K 与 16K 输出

容量用例设 `min_tokens` 等于预算并忽略 EOS，各行一条。冷测使用新前缀盐，热测原样重放
同一请求。九条均完成前中尾取证，实际输出达到预算，结束原因为 `length`。

| 配置 | 前缀 | 实际输入 + 输出 | 命中 tokens | TTFT s | TPOT ms | E2E s | KV 峰值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 1M TP4 | 冷 | 131,072 + 8,192 | 0 | 18.14 | 10.34 | 102.82 | 4.01% |
| Qwen 1M TP4 | 冷 | 983,616 + 16,384 | 0 | 422.68 | 21.65 | 777.47 | 28.27% |
| Qwen 1M TP4 | 热 | 983,616 + 16,384 | 983,424 | 2.99 | 21.67 | 357.95 | 28.27% |
| DeepSeek Graph TP8 | 冷 | 131,072 + 8,192 | 0 | 5.94 | 7.18 | 64.76 | 1.53% |
| DeepSeek Graph TP8 | 冷 | 1,032,192 + 16,384 | 0 | 58.17 | 7.76 | 185.29 | 5.56% |
| DeepSeek Graph TP8 | 热 | 1,032,192 + 16,384 | 1,032,064 | 3.24 | 7.76 | 130.33 | 4.64% |
| DeepSeek Turbo TP8 | 冷 | 131,072 + 8,192 | 0 | 6.34 | 2.41 | 26.09 | 1.87% |
| DeepSeek Turbo TP8 | 冷 | 1,032,192 + 16,384 | 0 | 59.09 | 2.45 | 99.22 | 6.24% |
| DeepSeek Turbo TP8 | 热 | 1,032,192 + 16,384 | 1,032,064 | 3.28 | 2.13 | 38.18 | 5.10% |

满窗冷测中，Qwen 的引擎预填充耗时 420.52 秒，重放后解码仍约 355 秒。DeepSeek Turbo 的冷测
解码达到 408.50 tokens/s，约为 Graph 的 3.17 倍。Turbo 冷测接受 12,980 / 17,010 个草稿 tokens，
热测接受 13,431 / 14,755，接受率分别为 76.31% 和 91.03%。三个实例的容量与自然样本
单卡显存峰值分别为 65,094、80,606 和 80,484 MiB。KV 百分比以各引擎的池容量为分母。
24 条 HTTP 长输出请求均返回 200，三组 HTTP 和 DSH 运行中观测到的 KV 抢占数均为 0。

### 自然生成的代码与审计

复用既有 `modules64` 与 `synthesis192-extended` 任务。模块用例检查 Python 语法、接口、章节和完成标记。
审计用例检查 224 条计算判定及报告结构。64K、192K 各用两个固定种子独立冷测，近满窗审计使用
第一个审计种子和新的前缀盐。所有样本的前中尾取证通过。

| 配置 | 任务 / 种子 | 实际输入 | 实际输出 / 预算 | 结束 | TTFT s | TPOT ms | E2E s | 交付检查 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Qwen 1M TP4 | 模块 / 1947 | 65,536 | 6,139 / 8,192 | `stop` | 7.76 | 9.52 | 66.23 | 通过，8 段 Python |
| Qwen 1M TP4 | 模块 / 1948 | 65,536 | 6,175 / 8,192 | `stop` | 7.74 | 9.52 | 66.56 | 缺 `test_round_trip` |
| Qwen 1M TP4 | 审计 / 1947 | 196,608 | 13,498 / 16,384 | `stop` | 32.01 | 11.02 | 180.74 | 217/224 |
| Qwen 1M TP4 | 审计 / 1948 | 196,608 | 14,963 / 16,384 | `stop` | 32.01 | 11.01 | 196.76 | 通过，224/224 |
| Qwen 1M TP4 | 近满窗审计 / 1947 | 983,616 | 15,043 / 16,384 | `stop` | 423.14 | 21.71 | 749.73 | 217/224 |
| DeepSeek Graph TP8 | 模块 / 1947 | 65,536 | 7,812 / 8,192 | `stop` | 2.96 | 7.10 | 58.47 | 通过，8 段 Python |
| DeepSeek Graph TP8 | 模块 / 1948 | 65,536 | 8,192 / 8,192 | `length` | 2.91 | 7.11 | 61.14 | 缺章节、测试与完成标记 |
| DeepSeek Graph TP8 | 审计 / 1947 | 196,608 | 9,234 / 16,384 | `stop` | 8.99 | 7.19 | 75.43 | 通过，224/224 |
| DeepSeek Graph TP8 | 审计 / 1948 | 196,608 | 11,652 / 16,384 | `stop` | 9.01 | 7.19 | 92.86 | 通过，224/224 |
| DeepSeek Graph TP8 | 近满窗审计 / 1947 | 1,032,192 | 16,384 / 16,384 | `length` | 58.54 | 7.74 | 185.29 | 224/224，缺 6 节与完成标记 |
| DeepSeek Turbo TP8 | 模块 / 1947 | 65,536 | 8,192 / 8,192 | `length` | 3.01 | 1.92 | 18.73 | 缺完成标记 |
| DeepSeek Turbo TP8 | 模块 / 1948 | 65,536 | 7,944 / 8,192 | `stop` | 2.94 | 1.91 | 18.12 | 通过，8 段 Python |
| DeepSeek Turbo TP8 | 审计 / 1947 | 196,608 | 10,400 / 16,384 | `stop` | 9.17 | 1.97 | 29.70 | 通过，224/224 |
| DeepSeek Turbo TP8 | 审计 / 1948 | 196,608 | 12,025 / 16,384 | `stop` | 9.16 | 1.89 | 31.83 | 通过，224/224 |
| DeepSeek Turbo TP8 | 近满窗审计 / 1947 | 1,032,192 | 16,384 / 16,384 | `length` | 59.47 | 2.23 | 95.97 | 224/224，缺 1 节与完成标记 |

近满窗审计的三份报告均未通过完整交付。Qwen 自然结束，七条判定错误。DeepSeek 的判定均正确，
但 Graph 和 Turbo 都在预算处截断。近满窗审计中，Turbo 的 SSE 分块间隔 P95 为 12.20 ms
（2,950 个间隔），最大 921.01 ms。Graph 的同任务 P95 为 8.09 ms（16,376 个间隔），最大 40.76 ms。

### DSH 六轮开发与自动压缩

服务端 DSH SDK 0.1.5-rc.1 在同一会话中操作临时 Python 项目。任务从复现两个基础测试失败开始，
用两个只读子 Agent 调查，再分步修结算、增加批量接口与回归用例。逐轮增加合成归档，直到触发设为 90%
的自动压缩阈值。最后一轮按新需求再次编辑、运行受保护的验收用例，再找回首轮发布编号并写交接。
主 Agent 每次模型调用预算为 8192，子 Agent 为 4096。

| 配置 | 第五轮峰值输入 | 压缩轮次 | 模型调用 | 六轮累计输出 | 第六轮累计输出 | 最后一条回复 | 工作流耗时 | 交付 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen 1M TP4 | 937,306 | 6 | 40 | 12,652 | 5,841 | 4 | 644.46 s | 未通过 |
| DeepSeek Graph TP8 | 987,376 | 6 | 57 | 21,716 | 8,407 | 535 | 268.49 s | 通过 |
| DeepSeek Turbo TP8 | 985,932 | 5 | 55 | 32,663 | 17,611 | 474 | 205.49 s | 通过 |

累计输出取所有带 usage 的模型调用，包含工具参数、子 Agent 和压缩摘要，与引擎生成计数一致。
最后一条回复列出 SDK 报告的输出 token 数，交接的自动判据为章节、发布编号和完成标记，提示中的字数仅为目标。
Qwen 完成前四轮的测试检查，也在压缩后修改了代码，最终测试证据、发布编号和交接报告仍未达标。
DeepSeek 两组均通过最后的八条测试、编号和交接检查。
全部调用使用本地提供方，三组均观测到两个子 Agent 和最多三条 SDK 流，实例按单序列排队。

每种配置各跑一次六轮任务。合成填充用于触发压缩，工具读写、运行测试及续接在实际 SDK 里执行。
性能结果适用于单用户服务器回环，百万窗口下的多人持续输出与 Windows 桌面接入仍待实测。

## 复现

以下在服务器项目根目录执行。先用 `nvidia-smi` 和服务 `status`
确认目标 GPU 和服务无其他工作负载。基准输出放入私有临时目录。

```bash
cd /mnt/data2/yxj/LLM_infer
umask 077
py=/mnt/data2/yxj/conda/envs/infer/bin/python
run_dir=$(mktemp -d)
```

### 共享多人和多轮任务

目标网关只启用测试账号。通过 `./scripts/serve_cluster.sh keys add TEST_NAME` 签发，将六个账号按 `name` 与 `key` 写入权限 `0600` 的 `keys.json`。完成后使用相同网关配置禁用测试账号。

```bash
"$py" -B scripts/bench_qwen_api.py multi --keys "$run_dir/keys.json" \
  --workload configs/bench-long.yaml --output "$run_dir/workload.jsonl" \
  --scenario A-ordinary4 --scenario B-ordinary6 --scenario A-sustained4 --scenario B-sustained6
"$py" -B scripts/bench_qwen_api.py multi --keys "$run_dir/keys.json" \
  --workload configs/bench-long.yaml --output "$run_dir/workload.jsonl" \
  --scenario C-extended4 --scenario D-mixed6 --scenario E-agent6 \
  --scenario dsh-compaction --scenario cancellation --scenario capacity8192
"$py" -B -m unittest discover -s tests -v
```

实际任务与预算见 [bench-long.yaml](../../configs/bench-long.yaml)。日常单用户可选择
`script8` 或 `inventory32`。表中的 `modules64`、`audit128` 和 `reasoning8` 在独立实例运行。长输出工具在原
[bench_qwen_api.py](../../scripts/bench_qwen_api.py) 与 [bench_qwen_multi.py](../../scripts/bench_qwen_multi.py)
基础上复用 SSE 和引擎统计，由 [bench_qwen_workload.py](../../scripts/bench_qwen_workload.py)
管理时限和交付检查。[bench_qwen_dsh.py](../../scripts/bench_qwen_dsh.py) 与
[DSH 夹具](../../tests/fixtures/dsh_workload.mjs) 使用本机 DSH preset、私有会话与临时项目。

### 独立输出容量

检查目标 GPU 和端口空闲。以下从日常配置派生单副本，保留 262144 窗口及 600 秒超时。
`cap=16384` 用于 8K 和 16K 复测。验证 32K 时，在另一个私有目录启用示例的 32K 设定。
两次运行可按顺序复用端口与空闲卡。使用其他空闲卡时，在生成配置的命令末尾指定卡号。

```bash
cap=16384
scenarios=(--scenario capacity32k-8k --scenario capacity128k-16k --scenario capacity192k-16k)
# 32K 隔离测试使用以下两行
# cap=32768
# scenarios=(--scenario capacity8k-32k)
"$py" -B - "$run_dir" "$cap" 6 7 <<'PY'
from pathlib import Path
import sys
import yaml

run = Path(sys.argv[1])
cap = int(sys.argv[2])
gpus = [int(n) for n in sys.argv[3:]]
worker = yaml.safe_load(Path("configs/vllm.yaml").read_text())
worker["engine"]["override-generation-config"]["max_new_tokens"] = cap
model = worker["engine"]["served-model-name"][0]
engine = run / "engine.yaml"
engine.write_text(yaml.safe_dump(worker))
cluster = yaml.safe_load(Path("configs/cluster.yaml").read_text())
cluster.update({
    "name": "qwen-budget-test-" + run.name.replace(".", "-"),
    "default-profile": "budget-test",
    "backend-port-start": 18120,
    "models": {model: str(engine.resolve())},
    "profiles": {"budget-test": {model: [gpus]}},
})
cluster["gateway"]["port"] = 18055
(run / "cluster.yaml").write_text(yaml.safe_dump(cluster))
PY
./scripts/serve_cluster.sh --config "$run_dir/cluster.yaml" start
./scripts/serve_cluster.sh --config "$run_dir/cluster.yaml" keys add budget-test
# 将账号及密钥写入 "$run_dir/keys.json"，权限设为 0600。
"$py" -B scripts/bench_qwen_api.py multi --config "$run_dir/cluster.yaml" \
  --keys "$run_dir/keys.json" --workload configs/bench-long.yaml \
  --output "$run_dir/output.jsonl" "${scenarios[@]}"
./scripts/serve_cluster.sh --config "$run_dir/cluster.yaml" stop
```

同一隔离网关可单独选择 `capacity8192`、`capacity240` 或 `dsh-workflow`。
历史自然任务用 `synthesis192-extended`、`handover240-detailed` 等场景复现。
API 回归用 `scripts/smoke_qwen_api.py --gateway http://127.0.0.1:18055/v1`，
追加 `--responses` 单测 Responses。

### 复现百万窗口补测

在服务器项目根目录执行。每次选择一个 profile，确认对应 GPU 与实验端口空闲。复测使用
独立的服务名、回环端口与密钥。Qwen 使用 Conda `infer`，DeepSeek 的 tokenizer 与权重由
独立运行时加载。以下选择 Qwen，把 `profile` 改成 `deepseek-graph` 或
`deepseek-turbo` 可复测另外两组。

```bash
cd /mnt/data2/yxj/LLM_infer
umask 077
profile=qwen-1m-tp4
py=/mnt/data2/yxj/conda/envs/infer/bin/python
engine_py="$py"
port=18239
near=983616
case "$profile" in
  deepseek-graph|deepseek-turbo)
    engine_py=/mnt/data2/yxj/.local/share/llm-infer/venvs/deepseek-v41-sm80/bin/python
    near=1032192
    port=18242
    if [ "$profile" = deepseek-turbo ]; then port=18243; fi
    ;;
esac
run_dir=$(mktemp -d)
cfg="$run_dir/engine.yaml"
PYTHONPATH=scripts "$py" -B - "$profile" "$cfg" "$port" <<'PY'
import sys
from pathlib import Path

import yaml
from qwen_service import DEEPSEEK_CONFIG, LONG_OVERLAY, load_config

profile, target, port = sys.argv[1:]
path = Path(target)
if profile == "qwen-1m-tp4":
    cfg = load_config(overlay=LONG_OVERLAY)
else:
    cfg = load_config(DEEPSEEK_CONFIG, mode="turbo" if profile == "deepseek-turbo" else None)
cfg["service"].update(
    name=f"{profile}-long-output-{path.parent.name.replace('.', '-')}",
    **{"key-file": str(path.with_suffix(".key"))},
)
cfg["engine"].update(host="127.0.0.1", port=int(port))
path.write_text(yaml.safe_dump(cfg))
PY
./scripts/serve_qwen.sh --config "$cfg" gpu
./scripts/serve_qwen.sh --config "$cfg" start
```

确认 `health` 成功后运行测量。容量样本的第二次满窗请求立即复用第一次的盐与内容。
自然交付每次都使用新盐，64K 与 192K 各两个固定种子，近满窗沿用 192K 的第一个种子。
使用绝对 `run_dir` 可在重连后定位结果。

```bash
./scripts/serve_qwen.sh --config "$cfg" health
timeout -k 20s 180s "$py" -B scripts/smoke_qwen_api.py --config "$cfg"
bench=("$engine_py" -B scripts/bench_qwen_api.py --config "$cfg" --label "$profile")
timeout -k 20s 1200s "${bench[@]}" --group 131072 --output-tokens 8192 \
  --full-output --output "$run_dir/capacity-128k.jsonl"
timeout -k 20s 2400s "${bench[@]}" --group "$near" --output-tokens 16384 \
  --full-output --warm --output "$run_dir/capacity-near.jsonl"
timeout -k 20s 1500s "${bench[@]}" --task modules64 --repeats 2 \
  --output "$run_dir/modules64.jsonl"
timeout -k 20s 1800s "${bench[@]}" --task synthesis192-extended --repeats 2 \
  --output "$run_dir/synthesis192.jsonl"
timeout -k 20s 1800s "${bench[@]}" --task synthesis192-extended --group "$near" \
  --output "$run_dir/synthesis-near.jsonl"
timeout -k 20s 2820s "$py" -B scripts/bench_qwen_dsh.py --config "$cfg" \
  --long-session --children 2 --timeout 2700 --label "$profile" --output "$run_dir/dsh.jsonl"
./scripts/serve_qwen.sh --config "$cfg" stop
```

用独立命令或在 tmux 内顺序执行。质量未通过时基准返回 1 并写入 JSONL，后续测试可照常执行。
长会话会在临时工作区运行文件编辑与单元测试，退出后回收临时工件。JSONL 保留各轮指标和验收状态。

## 原始数据

| 原始记录 | 可核对的字段 |
| --- | --- |
| [long-output-validation-20261122.jsonl](../long-output-validation-20261122.jsonl) | 28 条记录。按 `kind`、`scenario` 与 `trial` 区分工作负载、校准和容量，查 `requests`、`engine`、`stats`、`workflows` 及适用的 `dsh_sdk`。 |
| [output-budget-20261122.jsonl](output-budget-20261122.jsonl) | 本轮 15 条记录，包含四档容量、API 字段和双协议烟测、真实 DSH 及取消。容量行的 `requests`、`engine`、`stats` 可核对实际计数。 |
| [long-output-1m-20261124.jsonl](long-output-1m-20261124.jsonl) | 27 条百万窗口补测记录，按 `profile` 和 `scenario` 筛选。`requests` 保存实际输出、结束、时间和检查分数，`metrics_delta` 保存引擎计数，`workflows[].turns` 保存 DSH 每轮输入峰值、生成量和压缩事件。 |

历史 JSONL 中的路径及标签沿用当时配置。旧 `--group` 契约、API 烟测和六项工作负载单元测试在历史长输出批次通过。
