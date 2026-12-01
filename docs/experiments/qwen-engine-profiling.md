# Qwen3.8-27B-FP8 算子级性能对照

本轮比较原生 256K 服务配置下的单请求推理。实验一跟踪普通 Decode 的 TP1、TP2、TP4 扩展。
实验二比较 MTP0 与 MTP3 在不同上下文长度下的实际推进速度，并将一轮拆到目标验证、草稿和状态更新。
 [上一轮系统级对照](qwen-engine-comparison.md)

## 环境与对照口径

| 项目 | vLLM | SGLang |
|---|---|---|
| 环境与版本 | `infer`，0.34.0 | `sglang`，0.5.19 |
| Torch、Triton | 2.14.0、3.8.0 | 2.13.0、3.7.1 |
| 默认全注意力 | FlashAttention 2 | FlashInfer 0.6.18 |
| 线性注意力 | GDN，Triton/FLA | GDN，Triton |
| FP8 权重 | SM80 Marlin | SM80 Marlin |
| 运行与缓存精度 | BF16 计算及 attention KV，配置 FP32 GDN 状态 | BF16 计算及 attention KV，配置 FP32 GDN 状态 |
| 普通 Decode Graph | `FULL_DECODE_ONLY` | `full` Decode，关闭 Prefill Graph |
| 模型加载范围 | `language-model-only` | 加载完整多模态 checkpoint，只发送文本 |
| 显存池参数 | `gpu-memory-utilization=0.80` | `mem-fraction-static=0.75` |
| GDN 检查点 | 混合缓存的 align 路径 | `extra_buffer` |

GPU 为同一台服务器的 A100-SXM4 80GB 0–3，卡间 NV12。TP1 使用 `[0]`，TP2 使用
`[0,1]`，TP4 使用 `[0,1,2,3]`。两个引擎串行运行并直接连接回环 API。版本、checkpoint
指纹和模型形状见数据文件。默认后端的源码分发、候选 Graph 和实际执行证据分别记录。
 [环境 JSON](qwen-engine-profiling/environment.json) · [固定版本源码索引](qwen-engine-profiling/source-mapping.md)

普通基准使用共享 tokenizer，先在客户端生成固定 Token ID，再将同一数组提交给两个引擎的
`/v1/completions`。配对按种子和输入 SHA-256 的交集计算。每档先用独立种子预热，正式请求使用
独立缓存盐。成功要求 streaming 正常结束、服务器 usage 对齐、前缀命中为零、三段取证正确且
实际输出达到预算。采样为贪心。普通基准不启用 Nsight 或阶段插桩。

TTFT 从 HTTP 请求发起计到首次有生成内容的 SSE 包。TPOT 用首尾生成包间耗时除以实际输出
tokens 减一。投机解码中的一包可以含多个 token，SSE 间隔分位数按包统计。GPU 峰值和引擎
直方图保留在原始行中。中位数和范围描述本轮样本，报告不据此作统计显著性推断。

Trace 用独立回环端口和独立实例。触发点位于首个生成包之后，Nsight 使用 CUDA Graph node
采集粒度，本轮在第 24 个含内容的 SSE 包触发。逐轮上下文取能匹配的 seq/KV 元数据，
无法证实的绝对位置留空。插桩区间是 CPU 发起区间，GPU 时间按同一进程的 CUDA correlation 与图节点关联。
不同 rank 的累计时间是分项指标。请求墙钟使用跨 rank 的实际时间跨度，空隙和重叠单列。

8K、512 输出的三对 MTP3 样本用相同输入比较了隔离 NVTX 标记开关。两边每条请求的
输出长度、三段取证和草稿原生计数完全一致。无 Nsight 时，vLLM 的 TPOT 中位数从 5.099
到 5.093 ms/token，SGLang 从 4.637 到 4.663 ms/token。TP1 的实际 Nsight 运行出现
约 6.4 秒的最大 SSE 停顿，因此只用无 Profiler 的请求衡量客户端速度。

本机 Nsight Systems 版本为 2025.3.2.474。Nsight Compute 2025.3.1.0 在 GPU 0 的最小实机
探针返回 `ERR_NVGPUCTRPERM`。保持驱动权限设置，DRAM、L2、SM 和 warp stall 硬件计数
留空。NVLink 采用 `nvidia-smi nvlink -gt d` 的端点 payload KiB。它是区间内的链路累计量，
TX/RX 分列，统计窗口比 CUDA 采样宽，不能按单个 kernel 分配。系统禁用了无特权 CPU perf
采样，CPU 发起间隙由 CUDA API 和 NVTX 事件取得。
 [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [NVIDIA 性能计数器权限说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-permission-issue-performance-counters)

## 实验一 · 普通 Decode 扩展

8K 输入和 2K 实际输出的六档均通过三个相同 seed 和输入哈希的配对样本。表中延迟和速率
取各组中位数。并行效率为该组速率除以本引擎 TP1 速率及卡数。

| TP | vLLM tokens/s | SGLang tokens/s | vLLM TPOT ms/token | SGLang TPOT ms/token | vLLM 效率 | SGLang 效率 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48.468 | 49.341 | 20.632 | 20.267 | 100.0% | 100.0% |
| 2 | 76.055 | 69.602 | 13.148 | 14.367 | 78.5% | 70.5% |
| 4 | 112.706 | 92.695 | 8.873 | 10.788 | 58.1% | 47.0% |

TP4 的 vLLM 解码速率高 21.6%，每 token 相差 1.915 ms。单卡的 TPOT 差为 0.365 ms，
方向与 TP4 相反。这两个数字描述同一模型在本机默认运行路径上的差距。
 [配对汇总 CSV](qwen-engine-profiling/benchmark-summary.csv) · [Decode 原始 JSONL](qwen-engine-profiling/decode-benchmark.jsonl) · [吞吐图](qwen-engine-profiling/figures/decode-throughput.svg) · [扩展效率](qwen-engine-profiling/figures/decode-scaling-efficiency.svg)

### 单卡执行路径

三组 8K 输入、2K 实际输出的配对样本全部通过。vLLM 解码 48.468 tokens/s，TPOT
20.632 ms/token，冷 TTFT 2.668 s。SGLang 解码 49.341 tokens/s，TPOT 20.267 ms/token，
冷 TTFT 2.617 s。两边各捕获 30 次 CUDA Graph 重放，边界截断后均提取了 29 个完整轮次。
两侧 TP1 的 NVLink 采样窗口内端点计数没有变化。

| TP1 Kernel 组 | vLLM 累计 ms/轮 | SGLang 累计 ms/轮 |
|---|---:|---:|
| Marlin FP8 GEMM | 16.582 | 16.669 |
| 其余 GEMM | 2.196 | 4.231 |
| 全注意力及合并 | 0.772 | 0.723 |
| GDN 及卷积 | 0.559 | 0.638 |
| 单列 GDN 状态 | 0.013 | 0.004 |
| RMSNorm | 0.707 | 0.748 |
| GPU 单轮墙钟中位数 | 20.728 | 20.389 |

**B · 两条流解释单卡 GEMM 累计差与墙钟差的分离。** 两个引擎每轮各有 48 个 GDN 的
BA 投影，可用 checkpoint 形状、前向源码和相邻 Graph 节点定位。SGLang 的 BA GEMV
与相邻 QKVZ Marlin 的重叠为 2.669 ms/轮，vLLM 为 0.072 ms/轮。包含两条流及归约的
投影组跨度分别是 2.880 和 2.935 ms/轮。内核累计耗时与请求关键路径有不同含义。
另一个需要核对调用上下文的例子是 SGLang 的 `BatchPrefillWithPagedKVCacheKernel`。
单 query Decode 通过 tensor-core 包装器也进入这个内核，Trace 中每轮调用 16 次。
 [执行路径、符号与复算方法](qwen-engine-profiling/source-mapping.md)

### 四卡归因

8K 普通 Decode 的四卡 Trace 在每个引擎上对齐了 29 个完整轮次。Kernel 行是各 rank
每轮累计时间的中位数，跨 rank 墙钟行是每轮最早开始到最晚结束的跨度中位数。

| TP4 项目 | vLLM ms/轮 | SGLang ms/轮 | SGLang − vLLM |
|---|---:|---:|---:|
| Marlin FP8 GEMM | 5.706 | 5.373 | −0.333 |
| 全注意力 | 0.748 | 0.379 | −0.369 |
| GDN 及卷积 | 0.496 | 0.494 | −0.002 |
| GDN 状态更新 | 0.013 | 0.003 | −0.010 |
| RMSNorm | 0.709 | 0.667 | −0.042 |
| 通信累计 | 1.406 | 3.216 | +1.810 |
| 其余 Kernel 累计 | 1.396 | 1.518 | +0.122 |
| 每 rank 轮内 GPU 空洞中位数 | 0.117 | 1.123 | +1.006 |
| 跨 rank GPU 墙钟 | 10.149 | 12.592 | +2.444 |
| 无 Profiler 的 TPOT | 8.873 | 10.788 | +1.915 |

两边每轮均执行 129 次 All-Reduce 与一次 NCCL AllGather。vLLM 的 All-Reduce 是
`cross_device_reduce_1stage`。SGLang 的 All-Reduce 是 NCCL BF16 ring，实际启动日志的
CUDA IPC JIT 记录了 `ld: cannot find -lcuda`。`LIBRARY_PATH` 和独立编译缓存只用于
修复路径的消融。按模型隐藏宽度推算，单请求宽度为 1 时，普通 BF16 层级归约输入为
`[1,5120]`，即 10,240 B。NVLink 观测值按端点区间另表记录。

TP4 的 8K 样本中，各 rank 每轮内的 GPU 空洞中位数约为 0.12 和 1.12 ms。CUDA API
发起到首个 GPU 节点约为 8.28 和 10.67 ms，其中可含已排队的上一轮。轮间 GPU 空洞
的中位数约为 0.011 和 0 ms，因此需从 GPU 时间线区分异步排队与 GPU 等待 CPU。
从 TP1 到 TP2、TP4，vLLM 的每 rank 通信累计由 0 到 0.982、1.406 ms/轮，SGLang
由 0 到 1.925、3.216 ms/轮。按 rank 和迭代汇总，TP4 的通信及计算 GPU 区间重叠
中位数分别约 0.002 和 0 ms。
 [逐轮 GPU 对齐](qwen-engine-profiling/trace-round-alignment.csv) · [通信 Kernel](qwen-engine-profiling/decode-communication.csv) · [NVLink 端点](qwen-engine-profiling/trace-nvlink.csv) · [代表性时间线](qwen-engine-profiling/figures/decode-timeline.svg)

### 通信后端消融

每档使用三个成对种子、8K 输入和 512 实际输出。选用更短输出使采集位置与对照相近。
客户端 TPOT 使用无 Profiler 结果。Kernel 列为独立 Trace 验证的主要归约符号。

| 引擎 | 实际 All-Reduce | TPOT ms/token | 改动 |
|---|---|---:|---|
| vLLM | `cross_device_reduce_1stage` | 8.855 | 默认 |
| vLLM | NCCL BF16 ring | 11.128 | `disable-custom-all-reduce` |
| SGLang | NCCL BF16 ring | 10.749 | 默认启动的回退路径 |
| SGLang | `all_reduce_1shot_push_kernel` | 8.113 | 编译时补齐 driver 链接路径，使用独立 JIT 缓存 |

**A · 四卡常规 Decode 的原始差距主要由实际 All-Reduce 路径决定。** vLLM 切到 NCCL
增加 2.273 ms/token，SGLang 恢复自定义归约减少 2.636 ms/token。两边的后端切换均由
4 Rank CUDA Trace 核实，归约次数仍为每轮 129 次。两侧介入的效果已超过原始对照中的
1.894 ms/token 差距。SGLang 的恢复配置只调整该进程的 `LIBRARY_PATH` 和
`SGLANG_JIT_CACHE_DIR`。本轮纯 Decode 的引擎排序适用于这组具体后端、硬件和采样条件。
 [通信消融实际请求](qwen-engine-profiling/ablation-results.jsonl)

## 实验二 · 128K MTP 的轮次成本

核心矩阵统一实际输出 4096 tokens。vLLM 直接载入 checkpoint 的 MTP，深度为 3。SGLang
使用同一预测层，EAGLE 3 步、`topk=1`、`num_draft_tokens=4`，4 包含目标验证的 bonus
位置。两边保留各自原生计数。接受率用接受的草稿除以提出的草稿，将 bonus 从两边分子及分母中排除。

| TP | 输入 | 配对 n | vLLM MTP0 → MTP3 ms/token | SGLang MTP0 → MTP3 ms/token | vLLM 加速比 | SGLang 加速比 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8K | 3 | 13.173 → 7.136 | 14.051 → 5.922 | 1.85× | 2.37× |
| 2 | 32K | 5 | 13.822 → 12.852 | 14.616 → 6.241 | 1.08× | 2.34× |
| 2 | 128K | 3 | 15.896 → 34.414 | 16.581 → 6.738 | 0.46× | 2.46× |
| 4 | 8K | 5 | 8.880 → 5.655 | 10.806 → 4.619 | 1.57× | 2.34× |
| 4 | 32K | 3 | 9.208 → 11.003 | 11.275 → 5.074 | 0.84× | 2.22× |
| 4 | 128K | 3 | 10.586 → 33.002 | 12.262 → 5.357 | 0.32× | 2.29× |

vLLM 双卡 MTP3 的 32K 扩样范围为 12.012–14.165 ms/token，单个种子相对 MTP0
可能更慢。TP4 的 8K MTP3 也扩到了五组。另用 8K 输入、2048 输出保留历史口径，
TP4 MTP3 实测 vLLM 5.063、SGLang 4.538 ms/token，三条配对样本均通过。
 [TPOT 曲线](qwen-engine-profiling/figures/mtp-tpot.svg) · [加速比](qwen-engine-profiling/figures/mtp-speedup.svg)

128K 的 TP4 接受率分别为 82.47% 和 83.22%，每验证轮实际推进分别为 3.47 和
3.49 tokens。估计轮耗时用 HTTP 首尾输出包间隔除以服务端 verify 次数，两个引擎的中位数
为 114.63 和 18.71 ms。两边实际推进长度接近，轮次成本相差约 6.1 倍。相同 128K、MTP0
的冷 TTFT 都约 18.12 s，启用 MTP3 分别约 18.63 和 18.74 s。
 [4096 输出对照与原生计数](qwen-engine-profiling/mtp-benchmark.jsonl)

平均推进长度以实际 completion tokens 除以 verify 次数，同时保留引擎的 `1 + accepted/rounds`
口径。首个输出、生成预算的尾部截断和未验证候选可造成小差异。估计轮耗时包含 HTTP 流式
交付、调度和 GPU 执行的共同影响。阶段内部耗时从 CUDA Trace 提取。

### 阶段内核耗时

TP4 MTP3 的阶段数字为每 rank 每轮 Kernel 累计时间，再取 rank 中位数，单位为 ms。
括号中为 Verify 里的全注意力 Kernel。表中的阶段时间可以互相重叠。

| 引擎 | 输入 | Verify（其中全注意力） | Draft | Draft Extend | GDN 状态提交 | Accept |
|---|---:|---:|---:|---:|---:|---:|
| vLLM | 8K | 16.34（6.66） | 1.29 | 1.04 | 0.015 | 0.070 |
| vLLM | 32K | 33.43（24.13） | 1.30 | 2.12 | 0.013 | 0.068 |
| vLLM | 128K | 105.19（95.71） | 1.41 | 6.60 | 0.013 | 0.067 |
| SGLang | 8K | 13.16（0.45） | 1.61 | 0.86 | 0.104 | 0.035 |
| SGLang | 32K | 13.18（0.86） | 1.70 | 0.89 | 0.104 | 0.035 |
| SGLang | 128K | 14.19（1.93） | 2.00 | 1.04 | 0.104 | 0.035 |

在 128K 可关联实际推进的轮次中，vLLM 和 SGLang 的 Verify 摊销 Kernel 时间中位数分别为
34.65 和 4.23 ms/输出 token，Draft Extend 分别为 2.17 和 0.31 ms/输出 token。只在对应轮次
的实际输出分母可信时填充这一列。KV 提交可由 CPU 调度或与其他内核融合，数据保留可识别的
CPU 和 GPU 区间。
 [逐轮 Token 和阶段 JSONL](qwen-engine-profiling/mtp-round-details.jsonl) · [阶段图](qwen-engine-profiling/figures/mtp-stages.svg) · [代表性 MTP 时间线](qwen-engine-profiling/figures/mtp-timeline.svg)

**B · vLLM 当前 FA2 的宽度 4 路径使长窗 Verify 和 Draft Extend 升高。** 每 rank 的
6 个 Q 头共享 1 个 KV 头。实测宽度 4、padding 4、batch 1 的 FULL Verify 及 Extend
重放中，FA2 `flash_fwd_splitkv_kernel` 的网格为 `(1,1,6)`。8K、32K、128K 的单次
调用分别约为 0.42、1.51、5.97 ms。宽度 1 能走 FA2 的 GQA 打包，Trace 网格为
`(1,111,1)`，同一符号在这条路径下有 111 份 KV 分片并行。vLLM 的 FA2 封装只允许显式
`num_splits<=1`，更高版本的 Graph split 上限参数在本机 FA2 路径不能改变宽度 4 的行为。
SGLang 的宽度 4 Verify 使用 FlashInfer paged prefill，Rank 0 的实际内核网格为
`(216,1,1)`，另有 `(108,1,1)` 的合并内核。该形状体现 GPU 发射的并行规模。
两边都捕获到 Decode/Verify 的 Graph 重放。数值反映各自这版后端与输入形状。
 [固定版本 FA2 代码与网格推导](qwen-engine-profiling/source-mapping.md)

**C · 实际显存流量仍需硬件计数。** TP4 每 rank 的 16 层 BF16 Attention KV 逻辑量在
8K、32K、128K 为 128 MiB、512 MiB、2 GiB。网格只能推断不同 CTA 的逻辑读访问，无法
量化 HBM 重读或 L2 命中。GDN 的 48 层递推状态逻辑量约 36 MiB/rank，另有卷积缓冲和
checkpoint。其稳态提交时长在这三档几乎平坦。

### Attention 后端消融

保留 TP4、MTP3、固定输入和 FULL Decode Graph 配置，改用各引擎已安装的 Triton attention。
表中每档三个配对 seed，实际输出 512。TTFT 与 E2E 采用未挂 Profiler 的 128K 请求。

| 引擎与 Attention | 8K TPOT ms/token | 128K TPOT ms/token | 128K TTFT s | 128K E2E s |
|---|---:|---:|---:|---:|
| vLLM FA2 | 5.099 | 34.055 | 18.672 | 36.082 |
| vLLM Triton | 3.456 | 8.200 | 33.531 | 37.731 |
| SGLang FlashInfer | 4.637 | 5.371 | 18.707 | 21.456 |
| SGLang Triton | 12.749 | 139.410 | 34.525 | 105.766 |

vLLM 的 Triton Decode 明显提速。128K 的预填充变慢，因此 512 个输出 token 的总时长仍相近。
SGLang 的 Triton 路径同时增加短窗和长窗 TPOT。表中两个 Triton 指各自引擎实现及其运行库，
同名配置的效果取决于实际进入的多 Query Attention 内核。

另用相同 128K 输入配对补测了 4096 实际输出。每档三个有效样本，数值为中位数。

| TP4 MTP3 | TTFT s | TPOT ms/token | E2E s |
|---|---:|---:|---:|
| vLLM FA2 | 18.630 | 33.002 | 153.836 |
| vLLM Triton | 33.507 | 7.875 | 65.757 |
| SGLang FlashInfer | 18.743 | 5.357 | 40.711 |

在这组长输出中，vLLM Triton 的 E2E 比本引擎 FA2 下降约 57.3%。SGLang FlashInfer
在相同配对样本上还快约 25 秒。输入长度、输出长度及各实现的预填充成本共同决定总时长。

**A · vLLM 切换 Attention 后端可以改变长窗 Verify 成本。** 四卡 Trace 保持 Verify 宽度
4、batch 1、每轮三个 FULL 重放。vLLM 的 128K 跨 rank GPU 墙钟中位数从 113.36 降到
27.42 ms/轮，Verify 的 GPU 活动并集从 104.48 降到 22.27 ms。Verify 的注意力累计从
95.71 降到 14.28 ms。Rank 0 的主内核变为 `kernel_unified_attention`，网格为
`(3,1,16)`，后接合并 16 个 KV segment 的操作。组合证据包括同长度普通请求、Trace 和
后端消融。实际 HBM 流量仍受计数权限限制。

**A · SGLang 的 Triton Verify 在本机走通用 extend kernel。** 128K 的 Verify 全注意力
累计从 FlashInfer 的 1.93 升到 Triton 的 419.87 ms/轮，Draft Extend 则从 0.10 升到
19.34 ms/轮。原始符号 `_fwd_kernel` 对应 `(1,6,1)` 网格，每个 CTA 扫描一个 Q 头的
历史前缀。SGLang 的专用 Triton Verify 路径有硬件门槛，A100 走通用分支。实际图仍按
宽度 4、batch 1 重放。Trace 验证了这个后端的慢路径及其时间。两套引擎的 Triton 结果
体现了不同的 kernel、切分策略和运行时版本。
 [Triton 源码与实际网格](qwen-engine-profiling/source-mapping.md) · [各阶段 Kernel](qwen-engine-profiling/mtp-kernels.csv)

### MTP 深度与 Graph 消融

以下均为原注意力后端，三条配对样本，实际输出 512。`推进` 为 128K 样本的
实际输出除以 verify 次数，`轮耗时` 是按客户端流式时间反推的中位数。

| 引擎 | 草稿深度 | 8K TPOT ms/token | 128K TPOT ms/token | 128K 推进 tokens/轮 | 128K 轮耗时 ms |
|---|---:|---:|---:|---:|---:|
| vLLM | 0 | 8.855 | 10.042 | 1 | — |
| vLLM | 1 | 8.132 | 57.835 | 1.925 | 111.10 |
| vLLM | 3 | 5.099 | 34.055 | 3.325 | 112.95 |
| vLLM | 5 | 4.178 | 25.798 | 4.452 | 114.63 |
| SGLang | 0 | 10.749 | 12.192 | 1 | — |
| SGLang | 1 | 7.620 | 8.196 | 1.925 | 15.85 |
| SGLang | 3 | 4.637 | 5.371 | 3.460 | 18.55 |
| SGLang | 5 | 4.108 | 5.087 | 4.163 | 21.07 |

128K 的 vLLM FA2 每轮成本从深度 1 到 5 仅增加约 3.5 ms，接受率从 92.1% 降至 69.6%，
但提出的候选更多，平均推进从 1.925 升到 4.452 tokens。TPOT 降到 25.80 ms/token，
仍高于同引擎的 MTP0。SGLang 的深度 5 在三条样本上略快于深度 3，随深度增加的轮耗时也较高。
 [深度与实际输出对照](qwen-engine-profiling/ablation-results.jsonl) · [深度曲线](qwen-engine-profiling/figures/mtp-depth.svg)

| 128K 引擎 | 深度 | Verify / Draft / Extend / GDN State ms/轮 | 跨 rank 墙钟 ms/轮 |
|---|---:|---|---:|
| vLLM | 1 | 104.72 / — / 6.59 / 0.013 | 111.39 |
| vLLM | 3 | 105.19 / 1.41 / 6.60 / 0.013 | 113.36 |
| vLLM | 5 | 105.76 / 2.82 / 6.60 / 0.013 | 115.27 |
| SGLang | 1 | 14.10 / 0.02 / 1.00 / 0.101 | 18.31 |
| SGLang | 3 | 14.19 / 2.00 / 1.04 / 0.104 | 19.50 |
| SGLang | 5 | 14.83 / 3.74 / 1.05 / 0.107 | 22.59 |

深度 1、3、5 的批大小均为 1，FULL Verify 的 query 宽度和 padding 分别为 2、4、6。
每轮分别重放 2、3、3 个 Graph。深度 1 的预测由 Extend 产生，SGLang 还有少量单列
Draft 准备操作。vLLM FA2 在三个深度的 Verify 都是 `(1,1,6)` 网格，Verify 时间只变化
约 1 ms。TPOT 的变化来自每轮推进量和较小的额外 Draft 成本。

| 引擎 | 输入与模式 | Graph TPOT ms/token | Eager TPOT ms/token |
|---|---|---:|---:|
| vLLM | 8K MTP0 | 8.855 | 66.227 |
| SGLang | 8K MTP0 | 10.749 | 84.906 |
| vLLM | 8K MTP3 | 5.099 | 19.943 |
| SGLang | 8K MTP3 | 4.637 | 29.114 |
| vLLM | 128K MTP3 | 34.055 | 34.698 |
| SGLang | 128K MTP3 | 5.371 | 29.684 |

Eager 行各有三条同种子样本。vLLM 使用 `enforce-eager`，SGLang 关闭 Decode Graph。
该对照包含各引擎在 Eager 路径中的编译、预热和后端调度差异。普通 Decode 和短窗 MTP
有明显的 Graph 收益，vLLM FA2 的 128K MTP3 在两种模式下都受长窗验证成本主导。

## 实验覆盖与证据限制

205 条普通 API 请求均通过实际用量、前中尾取证、冷缓存和相同输入哈希检查。其中 18 条
用于 8K/2K 纯 Decode，97 条用于 MTP 核心矩阵、扩样、历史口径及 Triton 长输出补测，
90 条用于固定 512 输出的消融。相同输入和种子在各长度预算下复用了 Token ID 序列。
28 组有效 Trace 包含 16 组核心、4 组通信与 Attention 消融及 8 组草稿深度对照。每组
留有 29 个跨 rank 对齐的完整周期，共 812 个，其中 609 个按 query/KV 位置验证、203 个
按实际 GPU 区间重叠验证。采集结束后 GPU 0–3 均回到 23 MiB、0% 利用率。

数据分为普通 SSE 基准、各引擎原生计数、Nsight 时间线和 NVLink 端点采样。第一条 vLLM
单卡样本早于连续 GPU 遥测启动，仍保留前后时钟及功耗快照。SGLang Triton 的 `seq_lens_cpu`
在采集时为空，该组依靠跨 rank 区间重叠对齐，逐轮输出分母留空。

**C · 将 vLLM FA2 的影响进一步拆为 KV 重读、CTA 数量及块内访存成本**仍需要固定候选、
保持原有图和布局的算子回放，以及可用的 DRAM、L2 和 SM 硬件计数。本机 FA2 的统一多
Query 路径没有独立的 split 开关，实验已完成到可直接更换并实测的完整 Attention 后端。
 [失败与回退记录](qwen-engine-profiling/failures.jsonl) · [原始采集校验索引](qwen-engine-profiling/trace-captures.jsonl)

## 复现

在仓库根目录执行。用空闲的 GPU 0–3，按矩阵逐组串行执行，保留原服务配置。

```bash
umask 077
mkdir -p "$HOME/.local/state/llm-infer"
run_dir=$(mktemp -d "$HOME/.local/state/llm-infer/qwen-engine-profiling.XXXXXX")
infer_python=/mnt/data2/yxj/conda/envs/infer/bin/python
"$infer_python" -Bu scripts/bench_qwen_profiling.py --run-dir "$run_dir"

for backend in vllm sglang; do
  for profile in tp1 tp2; do
    "$infer_python" -Bu scripts/profile_qwen_trace.py --run-dir "$run_dir" \
      --backend "$backend" --profile "$profile" --input-tokens 8192
  done
  "$infer_python" -Bu scripts/profile_qwen_trace.py --run-dir "$run_dir" \
    --backend "$backend" --profile tp4 --input-tokens 8192 \
    --input-tokens 32768 --input-tokens 131072
  "$infer_python" -Bu scripts/profile_qwen_trace.py --run-dir "$run_dir" \
    --backend "$backend" --profile tp4-mtp3 --input-tokens 8192 \
    --input-tokens 32768 --input-tokens 131072 --mtp-markers
done
```

重复指定 `--backend` 和 `--profile` 可以选取子矩阵。普通基准保留已通过的种子和用例，
增加 `--repeats` 即可扩样。`--phase bridge --profile tp4-mtp3` 选择 8K/2K 历史口径。
消融默认用 8K、128K 输入和实际 512 输出，也可用 `--input-tokens` 只选一档。

```bash
bench() {
  "$infer_python" -Bu scripts/bench_qwen_profiling.py --run-dir "$run_dir" "$@"
}
bench --phase bridge --profile tp4-mtp3
bench --phase speculative --profile tp2 --profile tp2-mtp3 --input-tokens 32768 --repeats 5
bench --phase speculative --profile tp4 --profile tp4-mtp3 --input-tokens 8192 --repeats 5
bench --phase ablations --profile tp4
bench --phase ablations --profile tp4-eager --input-tokens 8192
bench --phase ablations --backend vllm --profile tp4-nccl --input-tokens 8192
bench --phase ablations --backend sglang --profile tp4-custom --input-tokens 8192
bench --phase ablations --profile tp4-mtp1 --profile tp4-mtp3 --profile tp4-mtp5
bench --phase ablations --profile tp4-mtp3-eager --profile tp4-mtp3-triton
bench --phase ablations --profile tp4-mtp3-marked --input-tokens 8192
bench --phase speculative --backend vllm --profile tp4-mtp3-triton --input-tokens 131072
```

在另一终端以每秒一次记录本机 GPU 遥测时，指定相同的 `$run_dir`，实验结束后用 Ctrl+C 停止。

```bash
nvidia-smi -i 0,1,2,3 \
  --query-gpu=timestamp,index,temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown,utilization.gpu,memory.used \
  --format=csv,nounits -l 1 > "$run_dir/gpu-telemetry.csv"
```

消融 Trace 的具体参数、引擎日志相对定位、采样位置和 SHA-256 见采集索引。导出及绘图将普通
基准和 Trace 分开读取。`plot_python` 指向装有 Matplotlib 的独立绘图环境，交付版为 3.11.2。
新复测可在私有目录补入经本机核对的 `environment.json`。缺省时导出会记录实际安装包版本，
源码 commit 字段留空。
 [数据字段与采集索引](qwen-engine-profiling/manifest.json)

```bash
derived_dir="$run_dir/derived"
bench --export "$derived_dir"
"$infer_python" -B scripts/analyze_qwen_trace.py "$run_dir"/*/capture.json \
  --out-dir "$derived_dir" --tag qwen-engine-profiling
"$plot_python" scripts/plot_qwen_profiling.py \
  --benchmark "$derived_dir/decode-benchmark.jsonl" \
  --benchmark "$derived_dir/mtp-benchmark.jsonl" \
  --benchmark "$derived_dir/ablation-results.jsonl" \
  --trace-csv "$derived_dir" --out-dir "$derived_dir/figures"
```
