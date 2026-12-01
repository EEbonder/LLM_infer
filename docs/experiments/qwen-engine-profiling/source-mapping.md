# Qwen3.8-27B-FP8 执行路径与源码索引

## 安装版本与模型形状

| 环境 | 引擎及源码 | PyTorch | Triton | FlashInfer | NCCL |
|---|---|---:|---:|---:|---:|
| `infer` | vLLM 0.34.0，`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | 2.14.0 | 3.8.0 | 0.7.3 | 2.30.7 |
| `sglang` | SGLang 0.5.19，`0bcd822377da7b5718e674eaf9c870d349424dd1` | 2.13.0 | 3.7.1 | 0.6.18 | 2.29.7 |

版本来自各自 Python 环境的发行包元数据。vLLM commit 来自安装目录的 `vllm/_version.py`，与短版本号所对应的 Git tag 对象不同。SGLang 的安装记录指向服务器本地构建的 wheel，其源码工作树停在表中 commit。已核对 `eagle_worker_v2.py` 的安装文件与工作树 SHA-256 一致。Python 包位于各环境的 `lib/python3.12/site-packages/`。SGLang 原生算子包版本为 `sglang-kernel 0.4.6.post1`。两边的 PyTorch、Triton、FlashInfer 和 NCCL 版本属于控制变量的实际差异。

该模型的运行时架构名称为 `Qwen3_5ForConditionalGeneration`。本地 checkpoint 的 64 层中有 16 层全注意力和 48 层 GDN。全注意力有 24 个 Q 头、4 个 KV 头、每头 256 维。GDN 有 16 个 Q/K 头、48 个 V 头、每头 128 维。MTP 使用一个自回归预测层，两个引擎均为这一层构造全注意力。源代码链接固定在实际安装版本。 [vLLM 预测层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/mtp.py#L90-L122) · [SGLang 预测层](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/models/qwen3_5_mtp.py#L116-L145)

## 普通 Decode

| 阶段 | vLLM | SGLang |
|---|---|---|
| OpenAI 请求入口与排程 | `completion/api_router.py:52` → `OpenAIServingCompletion.create_completion` → `AsyncLLM.generate` → `EngineCore.step` → `Scheduler.schedule`。 [路由](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/entrypoints/openai/completion/api_router.py#L52-L65) · [核心循环](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/engine/core.py#L713-L758) | `http_server.openai_v1_completions` → `TokenizerManager.generate_request` → `Scheduler.run_batch` → `TpModelWorker.forward_batch_generation`。 [路由](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/entrypoints/http_server.py#L1727-L1746) · [排程](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/managers/scheduler.py#L4012-L4130) |
| 模型前向及 Graph | `GPUModelRunner.execute_model` 组装输入和注意力元数据，根据批次描述选择 FULL 重放或直接运行模型。普通 decode 的每请求 query 宽度为 1。Qwen 层按 `layer_type` 选全注意力或 GDN。 [Runner](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2113-L2165) · [Qwen 层](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/qwen3_5/nvidia/model.py#L267-L348) | `ModelRunner._forward_raw` 选择 `DecodeCudaGraphRunner.execute` 或独立的 eager forward。每轮的 replay key 可由 profiler 或 `SGLANG_LOG_DECODE_GRAPH_KEY` 核对。 [Runner](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/model_executor/model_runner.py#L1712-L1760) · [Graph 重放](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1449-L1486) |
| Full Attention | 本轮默认 SM80 走 FlashAttention 2。传入 paged KV block table 和 query 序列边界，FA2 Python 接口调用 `_vllm_fa2_C.varlen_fwd`。FA2 对 query 宽度 1 有专门的 packed GQA 条件。 [版本选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/fa_utils.py#L74-L107) · [Graph/packing 条件](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L608-L639) · [FA2 接口](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/vllm_flash_attn/flash_attn_interface.py#L358-L402) | 配置选择 FlashInfer。普通解码由 `forward_decode` 使用 `BatchDecodeWithPagedKVCacheWrapper`，而 TARGET_VERIFY 用 paged prefill wrapper。 [元数据分发](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/flashinfer_backend.py#L1274-L1305) · [Decode wrapper](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/flashinfer_backend.py#L1472-L1528) |
| Gated DeltaNet | SM80 默认 prefill 使用 Triton/FLA。普通 decode 的 packed 路径执行 causal-conv 更新及 `fused_recurrent_gated_delta_rule_packed_decode`。Prefill 与 decode 需分别看 trace。 [后端选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L187-L255) · [Packed decode](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L2259-L2309) | `GDNBackend.forward_decode/forward_extend` 路由到 `TritonGDNKernel`，启动日志分别报告 decode、extend、verify 的实际 dispatch。 [GDN 分发](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/linear/gdn_backend.py#L439-L550) · [Triton 实现](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py#L41-L241) |
| FP8 权重 GEMM | `Fp8LinearMethod` 选 `MarlinFP8ScaledMMLinearKernel`，重排 FP8 权重并调用 Marlin GEMM。BF16 activation 和 FP8 weight 是两个独立类型。 [量化分发](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/quantization/fp8.py#L339-L366) · [Marlin 权重与 GEMM](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py#L29-L133) | `Fp8LinearMethod` 根据 SM80 能力选择 Marlin，执行权重重排后以 `torch.ops.sglang.apply_fp8_marlin_linear` 调用内核。输入 M、N、K、累加策略和运行时库版本需要结合 trace 比对。 [量化分发](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/quantization/fp8.py#L959-L986) · [Marlin 权重与 GEMM](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/quantization/marlin_utils_fp8.py#L58-L113) |
| TP collective | `CudaCommunicator.all_reduce` 按可用性、连通性和张量形状判断是否调 Custom All-Reduce，然后尝试 PyNCCL。自定义路径在图捕获时登记缓冲。 [分发](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/cuda_communicator.py#L389-L465) · [自定义内核选择](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/distributed/device_communicators/custom_all_reduce.py#L500-L567) | `GroupCoordinator.all_reduce` 选择自定义通信或 NCCL 路径，设备拓扑和张量大小决定自定义内核适用性。启动日志说明 communicator 是否可用，实际各项调用要从 kernel trace 判断。 [分发](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/parallel_state.py#L650-L755) · [自定义内核选择](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py#L260-L327) |

### 普通 Decode 中的 FlashInfer Prefill 内核

SGLang 的 `should_use_tensor_core` 对 BF16 缓存且 GQA 分组不少于 4 的情况启用 tensor-core decode。此模型在 TP1、TP2、TP4 上的每卡 Q:KV 头比例都是 6:1。`_create_decode_wrappers` 将该选择传给 FA2 `BatchDecodeWithPagedKVCacheWrapper`。安装的 FlashInfer 0.6.18 对应 `69ff11fc4954396d98326656dc85debd2223f637`。它的 tensor-core Decode wrapper 用 `get_batch_prefill_module` 构造计算模块，`run` 调用其 `paged_run`，q=1 走 `NON_CAUSAL` mask。 [SGLang 判定](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/flashinfer_backend.py#L2494-L2538) · [Graph wrapper](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/flashinfer_backend.py#L1096-L1107) · [FlashInfer plan](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/flashinfer/decode.py#L1670-L1724) · [FlashInfer run](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/flashinfer/decode.py#L2125-L2150)

TP1、8K、MTP0 的 Decode trace 每轮各出现 16 次 `BatchPrefillWithPagedKVCacheKernel` 和 `PersistentVariableLengthMergeStatesKernel`，与 16 层全注意力对应。前者是 tensor-core wrapper 使用的 paged attention 内核，后者合并 split-KV 的注意力输出和 softmax 状态。普通 Decode 和 Target Verify 可以共享内核族。需要结合 request query 宽度、mask 变体和 trace 阶段标记确认具体执行方式。 [Paged attention 与归并分支](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/include/flashinfer/attention/prefill.cuh#L4448-L4510) · [Persistent merge](https://github.com/flashinfer-ai/flashinfer/blob/69ff11fc4954396d98326656dc85debd2223f637/include/flashinfer/attention/cascade.cuh#L687-L718)

### TP1 的 GDN 投影并行

Checkpoint tensor header 中 GDN 的 `in_proj_a.weight` 和 `in_proj_b.weight` 都是 BF16 `[48, 5120]`，两端装载到一个无量化的 `[96, 5120]` BA 投影。q=1 时相应乘法可走 cuBLAS GEMV。两个引擎在启用双流的图捕获分支中都将 BA 和 FP8 QKVZ 分派到不同流。SGLang 先提交 QKVZ，vLLM 的 `execute_in_parallel` 先提交 BA。 [SGLang 装载](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/models/qwen3_5.py#L603-L623) · [SGLang 提交](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/models/qwen3_5.py#L647-L690) · [vLLM 装载](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L991-L1013) · [vLLM 提交](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1309-L1331)

在各自 30 次完整 TP1 graph replay 中，两端每轮都有 48 次同符号、同 grid/block 的 BF16 cuBLAS `gemv2T_kernel_val`。这些调用紧邻 `splitKreduce_kernel` 和不同流的 Marlin，随后进入 convolution 和 GDN recurrent。这与 BA 投影的层数、权重形状和调用顺序吻合，支持对该内核的归属判断。

| TP1 8K，MTP0 | vLLM | SGLang |
|---|---:|---:|
| 每轮配对组数 | 48 | 48 |
| GEMV 单次中位耗时，µs | 4.64 | 55.74 |
| 配对 Marlin 单次中位耗时，µs | 57.66 | 57.66 |
| GEMV 与对应 Marlin 的交集，ms/round | 0.0715 | 2.6689 |
| 48 个投影组首到尾跨度之和，ms/round | 2.9351 | 2.8804 |

组跨度覆盖 GEMV、split-K reduction 和配对 Marlin。交集与组跨度都是 30 次完整 Graph replay 的算术平均。SGLang 的 GEMV GPU 活动累计时间长约 2.45 ms/round，其中大部分与同层 Marlin 重叠。整体投影组耗时相近。跨流执行时 kernel 的活动耗时包含并行资源竞争的影响，独立 kernel 性能及竞争原因需要禁用重叠的消融或硬件计数进一步验证。

复核时读取两个 TP1 采集目录下 `capture.sqlite` 中的 `CUPTI_ACTIVITY_KIND_KERNEL`，将 `shortName` 联接 `StringIds.id`。用 `(globalPid, deviceId, correlationId)` 定位同设备的单次 replay，按 `graphNodeId` 配对。以 `G` 为 GEMV 节点，两个 trace 的 reduction 均为 `G+1`。这两份 TP1 trace 的 Marlin 节点分别是 vLLM 的 `G+2` 和 SGLang 的 `G-1`。每次保留 48 个完整配对。用 `max(0, min(end_G, end_M) - max(start_G, start_M))` 得到两流交集，用三个节点的最大结束减最小开始得到组跨度。SQLite 时间单位为 ns。用于 TP4 时先从 checkpoint 确认每卡 BA 输出宽度 24，核对 dtype、图节点顺序和 GDN 邻接。节点偏移与 cuBLAS kernel 选择可随 TP、批次和编译变化。

### SGLang TP4 Custom All-Reduce 的启动回退

固定版本的 SGLang 在 CUDA 上默认尝试 JIT `CustomAllReduceV2`。构造前确认 group
大小和 NVLink 条件。构造过程中建立 workspace 和 `IPCManager`，后者为 CUDA Graph
输入指针交换加载 `cuda_ipc` JIT，链接参数包含 `-lcuda`。若构造抛出异常，
`GroupCoordinator` 记录启动警告，`ca_comm` 保持为空。随后 collective 根据可用
communicator 选择执行路径，in-place 分支先检查 PyNCCL。 [默认分派](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py#L344-L369) · [构造 IPC](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py#L191-L215) · [JIT 链接](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/ops/communication/all_reduce.py#L182-L194) · [异常回退](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/parallel_state.py#L470-L487) · [PyNCCL 分支](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/distributed/parallel_state.py#L1018-L1030)

本轮 SGLang TP4 启动日志实际出现 `ld: cannot find -lcuda`。同一档 8K、MTP0
的 Rank 0 trace 在 29 个完整轮次中记录了每轮 129 次
`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`，合计平均 2.589 ms/round。对照的 vLLM
同档同 rank 每轮 129 次 `cross_device_reduce_1stage<...,4>`，平均 1.319 ms/round。
该差值比较的是当前实际选择的两条通信路径。两边每轮另外各有一次 NCCL AllGather。

`tp4-custom` 消融仅给 SGLang 实验进程的 `LIBRARY_PATH` 添加本机
`/usr/lib/x86_64-linux-gnu`，该目录已有指向驱动 `libcuda.so.1` 的
`libcuda.so`。JIT 写入本轮私有目录的 `sglang-custom-jit`。生成的
`sgl_kernel_jit_cuda_ipc.so` 的 ELF 依赖为 `libcuda.so.1`，加载解析到
`/lib/x86_64-linux-gnu/libcuda.so.1`，该文件的实际路径是
`/usr/lib/x86_64-linux-gnu/libcuda.so.580.82.07`。

相同的 8K TP4 MTP0 trace 验证启动后确实走自定义通信。Rank 0 的 29 个完整轮次
每轮 129 次 `all_reduce_1shot_push_kernel`，平均合计 0.486 ms/round；
基准的 8K 输入、512 实际输出、三次单请求中位 TPOT 从 10.749 降到 8.113 ms。
该对照采用实验进程环境和实验 JIT 目录，正式服务依然采用自己的启动配置。
[1-shot 内核及提交](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh#L305-L346)

## MTP3 的轮次边界

**vLLM。** GPU runner 的 target forward 消耗上一轮的候选，然后 `sample_tokens` 采样、更新请求和线性注意力状态、运行 MTP 头为下一轮生成草稿。MTP proposer 首先做一次 `_prefill`，计算 accepted token 对应的 draft KV 并给出第一个新候选。随后用宽度 1 的自回归步完成其余候选。MTP 扩展使用与 target 相同的多 query 形状，保留被拒绝位置的占位，复用或重建对应 attention metadata，避免读取 GPU 上的拒绝数量来决定主机形状。Profiler 用 `extend` 标记这段 draft KV 更新。 [Runner 验证采样](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1703-L1762) · [Runner 提议](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L2345-L2383) · [Extend 与 draft](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L130-L268)

**SGLang。** `EAGLEWorkerV2.forward_batch_generation` 在同一次 worker 调用内执行 `draft` → `verify` → `_draft_extend_for_decode`。Draft 消耗上一轮 extend 提供的候选种子。Verify 先组装 `TARGET_VERIFY`，再在目标 worker 做前向、贪心树验证及状态提交。Extend 使用 target 隐状态、接受长度和一次固定宽度的批次，把下一轮种子写回 draft input。服务器可在 extend 之前发布 verified 长度，CPU 输出和后续 GPU 工作可能重叠。 [轮次](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_worker_v2.py#L1213-L1268) · [Verify 与接受](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_worker_common.py#L461-L609) · [Extend](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_worker_v2.py#L907-L1029)

| 细节 | vLLM | SGLang |
|---|---|---|
| Target Verify 形状 | MTP3 的均匀稳态拟用 3 个 draft 加 1 个已知输入，宽度 4，可满足 FA2 `UNIFORM_BATCH` Graph 条件。CUDAGraph dispatch 允许按候选图及 padding 条件选择其它运行模式。 [调度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_runner.py#L1862-L1912) · [实际 dispatch](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/cudagraph_utils.py#L558-L617) | `eagle_prepare_for_verify` 把 bonus 与 3 个草稿对应的 4 个 query 放入缓存位置和 verify batch。正常固定宽度 replay 桶按 `padded_bs × captured_req_width`。 [Verify 输入](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_utils.py#L511-L594) · [Graph 形状](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1320-L1359) |
| Acceptance | `RejectionSampler` 消耗全局或分片的 logits。计数从模型采样结果读取，正常一轮采样 (A+1) 个 token，其中 (A) 为接受的 draft。 [采样实现](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L260-L312) · [接受计数](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2387-L2417) | 贪心路径用 `argmax` 加 `verify_tree_greedy_func`。`accept_lens` 包含 bonus，正确草稿统计则减一。 `topk=1` 的 accept 路径是连续前段。 [贪心验证](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_utils.py#L734-L757) · [CPU 结果](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L700-L775) |
| Attention KV | KV manager 预分配调度位置，scheduler 对被拒绝的位置回退 `num_computed_tokens` 及异步占位计数。逻辑回退不能直接折算为 GPU KV 张量复制。 [KV 分配](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L401-L487) · [调度回退](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L2392-L2417) | topk=1 无需重排接受路径的 KV。Scheduler 处理结果时推进 `kv_committed_len`，被拒绝的余量可以留作下次复用或按生命周期回收。 [跳过 compaction](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_worker_common.py#L626-L642) · [提交长度](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L739-L773) |
| GDN 状态 | 验证内核接收 state indices 和已接受长度，卷积和递推分别访问对应状态。Runner 接收新一轮采样长度后执行 `MambaHybridModelState.postprocess_state`，align 模式按跨块边界维护 checkpoint，部分状态选择发生在下一次 forward。 [多 token GDN](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1819-L1870) · [提交与 checkpoint](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L388-L444) | Triton verify 把每个候选位置写入暂存状态。普通 GDN 由 `commit_mamba_states_after_verify` 选最后接受位置，并用融合 gather-scatter 写回持久 state 和跨 checkpoint 状态。ReplaySSM 是另一路径，必须有实际启用证据才可归因。 [GDN verify](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/linear/gdn_backend.py#L805-L883) · [状态提交](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/spec_utils.py#L1020-L1039) · [融合 scatter](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py#L1236-L1266) |
| Draft 与 Extend 的 Graph | Draft extend 可以重放宽度 4 的 FULL graph。Draft multi-step 的每次 query 宽度为 1，根据注意力后端的元数据更新能力选择循环重放或融合重放。 [Extend 图](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L218-L248) · [多步路由](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py#L167-L225) | Draft 和 Extend 分别使用专用 graph runner。其输入阶段分别配置候选链和验后隐藏状态，cap 宽度单独核对。 [Draft runner](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py#L514-L553) · [Extend runner](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/speculative/eagle_draft_extend_cuda_graph_runner.py#L472-L523) |

## Trace 标记与归因边界

实验入口可通过独立的 `sitecustomize` 调用 [NVTX 辅助脚本](../../../scripts/profile_qwen_mtp.py)。它只包装已列出的 import 目标，调用 PyTorch 已有 host NVTX，避免修改已安装的引擎模块文件，且没有新增设备同步或读取 GPU 中的 accepted token 值。区间记录的是 CPU enqueue，GPU 时间需按 CUDA API correlation 或 Graph Node 关联。同一轮的 CPU 与 GPU 时间、多个 stream 或 rank 的累加时间需分别解释。

- vLLM 的 `target_dispatch` 含 prepare 和 replay，内层 `verify` 专指目标 FULL graph replay。若运行时走 eager，应把 `target_dispatch` 中未拆出的 eager forward 保留在更宽的阶段。 `propose` 包含 `extend` 及 `draft`。`gdn_prepare` 与 `gdn_state` 是 forward 前后的显式状态管理，verify graph 内部的 GDN 递推另按 kernel 分类。
- SGLang 的 `qwen.decode.round` 标记单纯 decode 的 scheduler 发起区间。可选的 `qwen.mtp.round` 内含 `draft`、`verify`、`accept`、`gdn_state`、`extend`。`verify_graph` 标记目标 graph runner。 `kv` 标记 scheduler 消费结果并推进已提交 KV 长度的 CPU 区间。
- 两边的 `query` 和 `shape` 事件分别提供 raw batch 大小与被选 replay 图的形状。SGLang 的 `context` 仅在 verify 已提供 CPU seq lens 时填值。vLLM 的 `context|upper` 是 worker 的上界，`result|committed_context` 是 scheduler 更新之前的 prompt 和已提交 token 总数。异步调度下两者可以不一致。
- `result` 事件只读引擎已转回 CPU 的计数。 `sampled` 或 `accepted` 可受窗口末端截断、EOS 和取消影响。SGLang `emitted` 是 result processor 保留的 token 序列长度。HTTP `usage.completion_tokens` 属于整个请求的实际输出口径。vLLM CPU scheduler 与 TP worker 是不同进程，按时间对齐时要保留异步间隔。

## vLLM FA2 多 query 路径的 KV 拆分

vLLM 的该安装版本通过 CMake 从 `vllm-project/flash-attention` 的
`d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c` 构建 `_vllm_fa2_C`。CUDA 分支的
`varlen_fwd` 在 **max query length = 1**、GQA、无滑窗和 ALiBi、dropout=0、head dim 可整除 8
时重排 query。TP4 下每卡的 6 个 Q 头进入 query 行方向，head 维缩为 1。这个分支启用
`set_params_splitkv`。一般的 paged varlen 分支要求 split 数不超过 1，paged KV 仍会强制选择
`flash_fwd_splitkv_kernel` 模板族。 [构建版本](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/cmake/external_projects/vllm_flash_attn.cmake#L38-L46) · [GQA 重排](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/flash_api.cpp#L627-L653) · [SplitKV 分支](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/flash_api.cpp#L747-L798)

同一命名的 kernel 有两种 grid 解释。`Split=false` 时三维为 `(query tiles, batch, heads)`，
`Split=true` 时为 `(query tiles, KV splits, batch × heads)`。head dim 256 的路径用 64 行的
query tile 和 64 token 的 KV tile。q=4 的 Verify 与 Extend 分别只有 `(1,1,6)`，即每卡六个
CTA，每个 CTA 处理一个本地 Q 头并遍历历史 KV tile。CUDA 上同一 KV 头的地址来自
`Q_head / group_size`，六个 CTA 会获得相同的逻辑 KV 头。这一映射无法给出真实 HBM 读取倍数。
本轮 Nsight Compute 返回 `ERR_NVGPUCTRPERM`，因此 DRAM 字节数、L2 命中率、SM 活跃率
与 warp stall 都未采得。q=1 的 Draft 走 packed GQA 和 `(1,111,1)`。图捕获将 `max_seq_len` 设为 262144，FA2
heuristic 输入为 4096 个 KV tile、216 个目标并发块槽和最高 128 个 split。以同一公式复算，
第一个到达最大波次效率 85% 的有效 split 档为 111。运行时的分区界限继续使用实际 KV 长度。
[Grid 与合并](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/src/flash_fwd_launch_template.h#L103-L159) · [CTA 索引](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/src/flash_fwd_kernel.h#L1118-L1127) · [参与计算的 KV tile](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/src/flash_fwd_kernel.h#L530-L543) · [FA2 heuristic](https://github.com/vllm-project/flash-attention/blob/d8dca8f06c7458a0c0e79dd9400c0446a4e77b9c/csrc/flash_attn/flash_api.cpp#L301-L369) · [Graph capture 长度](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/model_states/default.py#L186-L198)

下表来自本轮 TP4 MTP3 的 Rank 0，每档 29 个完整 profiler 轮次。数值为该 kernel 每次调用的
均值。Verify 的 16 次和 Extend 的 1 次调用在 128K 下合计 **101.49 ms/轮**，宽度 1 的
Draft 两次调用合计 **0.164 ms/轮**。这是单 rank 的 kernel 积分，端到端延迟另见实验报告。

| 阶段 | 每轮调用 | Grid | 8K µs/call | 32K µs/call | 128K µs/call |
|---|---:|---|---:|---:|---:|
| Target Verify | 16 | `1 × 1 × 6` | 422.54 | 1506.38 | 5969.85 |
| Draft Extend | 1 | `1 × 1 × 6` | 421.79 | 1507.00 | 5969.09 |
| Draft Decode | 2 | `1 × 111 × 1` | 14.25 | 30.31 | 81.85 |

同一 FA2 后端没有公开选项为 q=4 的 paged varlen 路径开启 KV 多 split。
`flash_attn_max_num_splits_for_cuda_graph` 在 vLLM 的 FA3 AOT Graph 分支才写入 metadata，
FA2 Python wrapper 拒绝显式大于 1 的 split 数。`VLLM_BATCH_INVARIANT` 会将该值
限为 1，当前 GDN backend 的 batch-invariance 检查也会拒绝该模式。
可使用 `FLASHINFER` 或 `TRITON_ATTN`
保留 CUDA Graph 做计算后端消融。已安装 vLLM 的 FlashInfer 在 SM80 使用支持均匀多 query
的 native FA2 路径，Triton attention 声明支持 FULL 捕获。实际重放、query 宽度、正确性
和各阶段内核仍应根据该消融的日志与 trace 确认。替换后端同时可能改变 attention tiling、
metadata 及 KV 布局，结果属于后端对照。 [FA3 Graph 配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flash_attn.py#L714-L779) · [FA2 参数检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/vllm_flash_attn/flash_attn_interface.py#L358-L377) · [GDN 选择器检查](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/selector.py#L238-L250) · [FlashInfer Graph 支持](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/flashinfer.py#L1201-L1218) · [Triton Graph 支持](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L96-L99)

## Triton attention 后端的实现对照

**vLLM `TRITON_ATTN`。** 小批因果注意力可以把 KV 轴切为 16 个软最大值分段。
`kernel_unified_attention` 在 `program_id(1)` 并行化 KV 头，并把同一 KV 头的
6 个 Q 头放入 tile 中。A100 选 `BLOCK_M=16`，`BLOCK_Q=floor(16/6)=2`。
用上界 `floor(总 query token / BLOCK_Q) + batch` 分配 grid 的 query 维，
无有效 query 的 tile 会提前返回。q=4 以 `(3,1,16)` 启动 48 个 CTA，
其中 32 个有效。q=1 的 `(1,1,16)` 有 16 个有效段。每段写入部分输出、
局部最大值和归一化和，由 `reduce_segments` 合并。
[分段配置](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/backends/triton_attn.py#L130-L151) · [Query tiling](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L1065-L1130) · [分段路由](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L1221-L1242) · [CUDA program ID](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L421-L457) · [归并调用](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/attention/ops/triton_unified_attention.py#L1474-L1494)

TP4 MTP3、128K 的 Rank 0 Nsight trace 核对了以上两个 grid。按导出中 29 个完整
轮次的口径，q=4 Verify 和 Extend 的 unified kernel 合计 14.830 ms/轮，后续
归并再用 0.071 ms/轮。同一配置的 q=1 Draft 内核用了 1.741 ms/轮，高于 FA2 的
0.164 ms/轮。128K 输入加 512 实际输出的三次独立基准中，TPOT 中位数由
34.055 降到 8.200 ms。表现改善集中于多 query Verify 和 Extend。

**SGLang `triton`。** 该版本有 grouped shared-KV 和 per-head split-KV Verify
特化，两者在代码里以 gfx95 为门槛，A100 的 `forward_extend` 会进入通用
`extend_attention_fwd`。其默认 grid 为 `(batch, Q heads, ceil(q / BLOCK_M))`，
当前 A100、head dim 256 时 `BLOCK_M=64`，单条 q=4 的源码预期 grid 为
`(1,6,1)`。每个 CTA 在 prefix 循环中沿完整历史 KV 依次处理 64-token tile。
[特化条件](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/triton_backend.py#L90-L106) · [Verify 路由](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/layers/attention/triton_backend.py#L1462-L1534) · [SM80 tile](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/ops/attention/extend_attention.py#L124-L140) · [Prefix 循环](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/ops/attention/extend_attention.py#L460-L484) · [Launch grid](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/ops/attention/extend_attention.py#L842-L897)

实际 TP4 MTP3、128K trace 的 Rank 0 共 30 个完整轮次。q=4 `_fwd_kernel`
的 grid 确认为 `(1,6,1)`，Verify 的 16 次调用平均 26.149 ms/call，
Extend 的 1 次平均 19.304 ms/call，合计 437.685 ms/轮。q=1 Draft 则使用
`_fwd_grouped_kernel_stage1` 的 `(1,1,8)`，两次 1.338 ms/call 后各有一次
`_fwd_kernel_stage2` 归并。SGLang 的 128K/512 TPOT 中位数为 Triton
139.410 ms、FlashInfer 5.371 ms，各三次。两引擎的 Triton 选项在 SM80
运行不同的多 query 计算路径。SGLang 的长窗差距集中于通用 extend 的 prefix 循环，
内核执行效率的具体组成仍缺少 DRAM、occupancy 和 stall 实测。
[Grouped decode launch](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/kernels/ops/attention/decode_attention.py#L815-L851)

## 可检验的假设

1. **核对 Verify 的硬件访存量。** 该模型每卡的 TP4 BF16 KV 历史为 `L × 16 层 × 1 KV 头 × 256 × 2 字节 × 2(K,V)`。在 8K、32K、128K 时分别为约 128 MiB、512 MiB、2 GiB 每卡。它是每层历史各读一次的逻辑字节总量，真实读量还受 query tile、KV 分片、重复加载、片上缓存和尾部布局影响。应对比 FA2 width-1 与 width-4 内核、FlashInfer paged decode 与 verify prefill 内核、同宽度 draft extend，并用硬件计数器核对。
2. **单独核对多阶段重放。** 普通 decode 的一份 FULL graph 与每轮多份 replay 的 draft+verify+extend 涉及不同的 GPU launch 和 metadata 形状。如果 replay 都成立且缩小/切换 attention 后端显著改变 Verify 的长窗斜率，eager fallback 假设就失去解释力。若 runtime 发生回退，应列出触发形状和影响比例。
3. **GDN 状态量有不同的尺度。** TP4 的 FP32 GDN 工作状态按 `48 层 × 12 V 头 × 128 × 128 × 4 字节` 推算为 36 MiB 每卡每条活跃状态，另有卷积状态、候选快照和前缀检查点。稳态每轮递推的逻辑工作量由 query 宽度和 state shape 决定。若长窗变化来自 GDN，应能在 verify 中的 GDN kernels 或显式 scatter/checkpoint 的调用数、区间或持续时间中看到增幅。
4. **比较计算与通信的绝对差值。** 普通 decode TP1→TP4 的 collective、Marlin、GDN、Attention 均应从同一套 trace 口径取值。TP1 可以验证无 TP collective 的起点。禁用 Custom All-Reduce 的对照可以检验通信贡献。两个引擎的量化权重布局、核选择、attention metadata 和运行时版本在实验中仍有差异。
