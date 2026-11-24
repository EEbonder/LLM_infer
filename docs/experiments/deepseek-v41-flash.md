# DeepSeek V4.1 Flash 的 A100 部署验证

## 模型版本和存储

选择 1017 权重做兼容性验收。官方 vLLM 配方默认使用这一版。通过两家仓库的固定版本元数据逐片核对，48 片
Safetensors 的 SHA-256 一致，共 510,296,708,312 字节（475.25 GiB）。首发版与 1017 的配置相同，
48 片权重均有差异，应按同一版本下载配置、tokenizer 和模型文件。
[Hugging Face 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) ·
[ModelScope 1017 文件元数据](https://modelscope.cn/api/v1/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/repo/files?Revision=888b859d15cc1ad368caf0e4899573d330212e30&Recursive=true) ·
[首发版](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)

按固定版本远程读取索引和 Safetensors 文件头，未下载张量正文。代表性专家权重存为
`I8 [2304, 2560]`，每字节打包两个 FP4 值，scale 为 `F8_E8M0 [2304, 160]`。
第 47、48 片分别约 94.56 GiB，存放两张 `F8_E4M3` Engram 权重表及 `F8_E8M0` scales。
分片级并发与大文件内的 Range 并发都会影响下载总时间。

预检时 `/mnt/data2` 可用约 2.6 TiB，模型目录中已有约 29 GiB 的 Qwen 权重。DeepSeek 下载应直接写入该分区。
同一轮 4 条并发的 32 MiB Range 探测合计 16.01 MiB/s。按该短测速度推算，完整下载约需 8.4 小时，
实际时间取决于持续吞吐与重试。独立环境的 CUDA 和 vLLM 内核先经过无权重检查。

## 架构对部署的影响

| 组件 | 部署影响 |
| --- | --- |
| Causal Encoder-Decoder | 20 层编码器、20 层解码器。长输入在编码器构建状态，解码器从编码器末层投影全局 KV。每个输入、输出 token 分别激活约 8B、16B 参数。 |
| CSA2 | 每层保留 128-token SWA。Full 建立压缩 KV 和索引，Reindex 复用 KV 并重新检索，Reuse 再复用索引结果。长历史检索先取候选块，再对候选做 Top-K。SWA Bounded Replay 用受限重放重建近期局部状态，需要单独核对缓存命中与回答一致性。 |
| Engram | 两张大规模 n-gram 表参与 token 查找，约 196B 参数。按 256 个 FP8 元素及 8 个 scale 字节估算约 188.8 GiB。TP8 约 23.6 GiB/rank，CPU Offload 依赖 pinned host memory 和 UVA。 |
| MoE 与量化 | 552B 主干，每层有 384 个路由专家和 1 个共享专家，激活 6 个路由专家。MXFP4 专家、32×32 MXFP8 和 UE8M0 scales，词嵌入及 LM head 为 BF16。SM80 用软件转换与 BF16 计算，专家走 Marlin。EP 增加专家分发通信，官方 SM80 实现开启 EP 时会关闭一条专用 TP all-reduce 路径。 |
| DSpark 与视觉 | DSpark 多阶段头可按置信度验证草稿，保留无推测解码的基线。首轮用 `--language-model-only` 跳过 ViT 和对齐器，先验收代码工作所需的文本能力。 |

模型配置的原生总窗口为 1,048,576，内置 YaRN 以 65,536 为原窗口、扩展倍率 16。压缩注意力另有
自己的 RoPE 参数，应保留随 checkpoint 发布的配置。SM80 上游 CuTe DSL 实现保留 MXFP8 窗口 KV、
NVFP4 压缩 KV 和 MXFP4 索引的记录格式，单条记录分别为 528、288、68 字节。总缓存需求还取决于
各层共享、压缩倍率、页块、解码器状态与调度布局。
[官方技术报告](https://arxiv.org/html/2609.19969v1) ·
[1017 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) ·
[vLLM 配方](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) ·
[SM80 内核](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/)

## A100 和运行时预检

- 本机 8×A100-SXM4 80 GiB，SM80，GPU 间 NV12，驱动 580.82.07，系统 CUDA Toolkit 13.0。
  两个 EPYC NUMA 节点各约 504 GiB，GPU 0–3 和 4–7 分别靠近两个节点，预检可用 RAM 约 993 GiB。
  `/dev/shm` 504 GiB，memlock 软硬限制 64 MiB。
- CUDA 13.0 编译的 SM80 探针实测 GPU 7 支持 UVA 和映射主机内存。用 `cudaHostAllocMapped`
  分配 256 MiB，设备端读到主机写入的两个哨兵值，校验和为 42。模型实际的 Engram 分片与 NUMA
  布局需在加载后通过每个 rank 的 offload 日志和进程内存确认。
- 以分片均衡作粗估，扣掉约 188.8 GiB 的 Engram 后还有约 286.4 GiB 磁盘权重，TP4 平均约
  71.6 GiB/卡，留给解码、激活和缓存的空间有限。先验证 TP8，Engram 约 189 GiB 放主机 RAM，
  再测每卡实际常驻与运行余量。若 DeepSeek 占用八卡，Qwen 需要按需切换或使用另一台服务器。

| 路线 | 证据与选择 |
| --- | --- |
| vLLM 0.34.0 稳定版 | 已检查本机安装和发布分支。它具备 V4.1 tokenizer/parser，但不含后述 SM80 CuTe DSL 路径。继续用现有 `infer` 跑 Qwen。 [发布分支对照](https://github.com/vllm-project/vllm/compare/352dbd1db9f543ecc10ce9f4d8257ba28bda5129...v0.34.0) |
| 官方 nightly | A100 支持 PR #66497 和后续导入修复 #68005 已合入主线。固定提交 `179ebd9896cff5fddc27f622649ff4c99ed5c733` 的 Linux x86-64 cu132 wheel。该 PR 报告 8×A100 的 32K、128K、256K 取证与 Graph、DSpark 的结果，完整 1M 仍需本机验收。 [A100 PR](https://github.com/vllm-project/vllm/pull/66497) · [导入修复](https://github.com/vllm-project/vllm/pull/68005) · [固定 wheel](https://wheels.vllm.ai/179ebd9896cff5fddc27f622649ff4c99ed5c733/vllm/) |
| 社区 SM80 分支 | 另一台 8×A100 使用 TP8+EP、约 36.3 GiB/卡权重、30.24 GiB/卡 KV、约 189 GiB pinned Engram。报告启动上限为 819,200，最长实际连续复用请求到约 69.2 万。其 FP8 MLA 布局和官方 cu132 路径不同。 [适配讨论](https://github.com/vllm-project/vllm/issues/57144) · [固定分支](https://github.com/zenglanmu/vllm/tree/60d854869f07d0c808275ef3cf78ec86d2b3b793) |
| 其他框架 | DeepSeek 的参考实现便于核对协议和模型结构，窄精度算子与部署 API 仍需额外适配。SGLang 对应 A100 PR 已关闭且未合入，不能作为当前最稳妥的部署路径。 [官方参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518/inference) · [SGLang PR](https://github.com/sgl-project/sglang/pull/44640) |

官方 recipe 的硬件选择器目前未列 A100。R580 可运行 CUDA 13.x 的部分二进制，较新 PTX JIT 或驱动特性仍须
逐项验。失败时优先考虑仅对独立环境生效的 NVIDIA `cuda-compat-13-2`，或使用本机 CUDA 13.0 并固定源码构建。
[官方硬件配方](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash) ·
[CUDA 小版本兼容](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) ·
[CUDA Forward Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)

## 本机无权重检查

已安装独立 Python 3.12 venv，固定 vLLM nightly `0.34.0rc1.dev1174+g179ebd989`。实测可导入
`AMPERE_SPARSE_MLA_DSV41`，依赖为 PyTorch 2.14.0+cu130、Triton 3.8.0、TileLang 0.1.12、
CuTe DSL 4.8.0、Transformers 5.23.0、FlashInfer 0.7.4 和 NCCL 2.30.7。
固定提交的 DeepSeek parser 测试 34 项通过，包括 SSE 分片、并行工具参数和推理字段边界。
实际 tokenizer 确认原生窗口和 `none`、`low`、`high`、`xhigh`、`max`、数值 50 等控制，
`medium` 会被拒绝。

| 检查 | 本机结果 |
| --- | --- |
| SM80 内核 | 固定提交的 `ampere/test_kernels.py` 与 `test_mxfp4_marlin_padding.py` 共 48 项通过。覆盖软件 FP8/FP4、索引、稀疏 MLA 及 MXFP4 专家。测试运行在原 R580 驱动，无需系统兼容库。 |
| 跨 GPU | 独立环境用两张空闲 A100 跑 NCCL all-reduce。两个 rank 均得到预期和 3。 |
| 单 rank UVA | 分配、映射并从 GPU 读取 24 GiB pinned 主机缓冲，校验和为 42。此探针覆盖了一个 Engram rank 的量级。 |
| 下载链路 | 独立环境的 `modelscope-hub==0.7.1` 按固定 revision 下载配置、tokenizer 和 Jinja 文件。配置与 tokenizer 逐字节匹配 HF。 |
| TileLang mHC | 整模预检首次失败于 NVCC 的主机编译器不接受 C++20，系统默认为 GCC 9.4。独立工具链改为 GCC/G++ 14.3.0 后，CUDA 13.0 的 C++20 探针及 9 项 mHC 投影测试通过。 |

[SM80 内核测试](https://github.com/vllm-project/vllm/tree/179ebd9896cff5fddc27f622649ff4c99ed5c733/tests/models/deepseek_v41/nvidia)

在相同服务器环境重建时，使用 `infer` 的 Python 3.12 创建隔离 venv，安装固定 wheel 与前述
GCC 版本。模型与环境已经存在的机器可以直接运行后面的验收命令。

```bash
deepseek_env=/mnt/data2/yxj/.local/share/llm-infer/venvs/deepseek-v41-sm80
infer_python=/mnt/data2/yxj/conda/envs/infer/bin/python
wheel_root=https://wheels.vllm.ai/179ebd9896cff5fddc27f622649ff4c99ed5c733
wheel_name=vllm-0.34.0rc1.dev1174%2Bg179ebd989-cp38-abi3-manylinux_2_28_x86_64.whl
wheel_hash=13a7e47e73a41f559d2e3dba966d304a995f7acad42fb12e48be692050c522c1
"$infer_python" -m venv "$deepseek_env"
"$deepseek_env/bin/python" -m pip install "$wheel_root/$wheel_name#sha256=$wheel_hash"
"$deepseek_env/bin/python" -m pip check
conda create -p "$deepseek_env/host-toolchain" -c conda-forge \
  gcc_linux-64=14.3.0=hda73cce_16 gxx_linux-64=14.3.0=hca8765c_16
```

权重放在 `models/DeepSeek-V4.1-Flash-1017/`。本次通过 `modelscope-hub==0.7.1` 的
`HubApi().download_repo` 将固定 revision 下载到该目录，按照上方固定版本文件元数据逐个
复核大小和 SHA-256。

首次 API 验收用 Python 前端、`deepseek_v41` tokenizer、Tool/Reasoning Parser 和单独模型 ID。
DSH 的思考值应映射到模型原生档位，历史思考由原生 `drop_thinking` 控制。
工具调用的解析器测试、回环完整推理和 Windows 桌面版远程使用是独立验收项目。
[固定提交解析测试](https://github.com/vllm-project/vllm/blob/179ebd9896cff5fddc27f622649ff4c99ed5c733/tests/parser/engine/test_deepseek_v41.py) ·
[原生 tokenizer 源码](https://github.com/vllm-project/vllm/blob/179ebd9896cff5fddc27f622649ff4c99ed5c733/vllm/tokenizers/deepseek_v41.py)

## 整模预检与真实权重验收

2026-11-23 使用原生 1,048,576 窗口、TP8、Eager、文本模式、Engram CPU Offload、
`AMPERE_SPARSE_MLA_DSV41` 和 `DeferringMarlinExperts` 完成假权重预检。两张 Engram 表
各占约 11.80 GiB/rank，共约 188.8 GiB pinned RAM。模型加载阶段约 41.9 GiB/卡。
API 就绪后进程组 PSS 为 282.85 GiB，八张卡各用 70,658 MiB。引擎报告可用 KV 空间
23.81 GiB/卡，缓存池折算 22,413,259 tokens。实际短请求通过鉴权、非流式和 SSE。
测试采用假权重与单活动序列，缓存池数字用于容量预检。真实百万请求的准确性、速度、并发和 Agent
结果均需带已校验的 1017 权重复测。[预检原始指标](deepseek-v41-sm80-preflight-20261123.jsonl)

2026-11-24 12:26（北京时间），ModelScope 续传结束，48 片权重及 7 个配套文件均通过大小和
SHA-256 校验，共 510,310,573,012 字节。首次连接重试耗尽时已下载 45 片，续传复用了完整分片和
64 MiB 分段。`deepseek-v41-validation` 检查八卡空闲、主机内存充足及端口 18042 空闲后启动
TP8 实例加载真实权重。候选用现有 Service、SSE 心跳及 DSH provider 渲染器。
[TP8 主配置](../../configs/vllm-deepseek.yaml) · [Eager 基线覆盖](../../configs/archive/experiments/vllm-deepseek-eager.yaml)

真实权重于 12:31 前通过 API 就绪检查。各 rank 加载模型约 180 秒，常驻权重约 41.9 GiB/卡。
模型使用 `AMPERE_SPARSE_MLA_DSV41`，路由专家走 `DeferringMarlinExperts` 的 MXFP4 路径。
每卡分配约 23.81 GiB KV，折算缓存池 22,415,143 tokens。运行中采样各卡 71,850 MiB，11 个
服务进程 PSS 合计 283.34 GiB。16 条 rank 日志记录了两张 Engram 表各约 11.80 GiB/rank 的
pinned offload。进程组 PSS 包括 Engram、模型加载残留和运行时分配。

启动日志确认 SWA Bounded Replay 生效，prefill 时第 20 层写完整 KV，其余解码计算仅使用末尾
128 tokens。本轮通过 `vllm serve --config` 启动时，原 YAML 写作 `false` 仍沿用了
默认 `true`。配置已显式记录与本轮日志一致的 `true`。

回环实测通过 401 鉴权、非流式与 SSE、关闭与开启思考、结构化工具调用及参数解析、工具结果回传、
超窗 400、满队列 503 和运行中或排队时取消。`/v1/models` 声明 1,048,576，取消后运行和等待
请求都回到零。

## 原生百万上下文

TP8 Eager，单活动序列，4096-token 分块。输入用 `deepseek_v41` 原生 tokenizer 构造，以服务端
`usage` 核对。每条保留并生成 256 tokens，前、中、尾各有一个独立验收值。冷测加入新的前缀盐，
热测复用同一请求与盐。TTFT 从客户端发请求计至首个有效 SSE 内容片段，两轮均报告前中尾正确。

| 实际输入 | 实际输出 | 冷 TTFT（秒） | 热 TTFT（秒） | 热命中 tokens | 冷 TPOT（毫秒） | 冷测单卡峰值（MiB） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 256 | 11.12 | 0.51 | 130,944 | 113.34 | 71,854 |
| 262,144 | 256 | 11.94 | 0.83 | 262,016 | 105.41 | 75,312 |
| 524,288 | 256 | 26.20 | 1.53 | 524,160 | 103.86 | 80,530 |
| 786,432 | 256 | 41.09 | 2.39 | 786,304 | 106.05 | 79,574 |
| 900,000 | 256 | 48.45 | 2.62 | 899,968 | 103.97 | 79,574 |
| 1,048,320 | 256 | 58.52 | 3.06 | 1,048,192 | 106.42 | 79,574 |

满窗口冷请求共 85.68 秒，冷测缓存使用率峰值 4.65%。各阶段均无缓存抢占或请求失败。
512K 阶段观察到 80,530 MiB 单卡峰值，明显高于常驻；Graph 与多序列需要为临时工作区预留显存。
每档各一轮冷、热样本，原始记录含 API 延迟、独立引擎计数、显存和吞吐。
[真实权重实测 JSONL](deepseek-v41-20261124.jsonl)

从项目根目录启动 Eager 基线。基准使用独立运行时的 Python，以便调用相同的 tokenizer。

```bash
config=configs/vllm-deepseek.yaml
engine_python=/mnt/data2/yxj/.local/share/llm-infer/venvs/deepseek-v41-sm80/bin/python
out_dir=$(mktemp -d)
./scripts/serve_qwen.sh --deepseek \
  --overlay configs/archive/experiments/vllm-deepseek-eager.yaml start eager
./scripts/serve_qwen.sh --deepseek status
```

服务就绪后执行基准。

```bash
./scripts/serve_qwen.sh --deepseek health
"$engine_python" -B scripts/bench_qwen_api.py --config "$config" \
  --group 131072 --group 262144 --group 524288 --group 786432 --group 900000 --group 1048320 \
  --full-output --warm --label deepseek-1017-tp8-eager --output "$out_dir/deepseek-capacity.jsonl"
```

### 跨位置核算与长输出

输入 1,032,192 tokens，输出预算 16,384，合计上限恰为原生窗口。用 `low` 思考档把不同位置的
起始数量、调入、报废和干扰项关联起来，并要求写交接说明和 Python 单测。两轮的三处编号和
结算数量均正确，均自然结束。交接说明和代码的完整性另用 DSH 工作流验收。

| 前缀 | 命中 tokens | 实际输出 | 思考 / 回答 tokens | TTFT（秒） | TPOT（毫秒） | 总耗时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 冷 | 0 | 5,300 | 3,991 / 1,309 | 57.66 | 107.43 | 627.12 |
| 热 | 1,032,064 | 5,480 | 3,701 / 1,779 | 3.15 | 107.59 | 592.77 |

复现时保持服务运行，改用 `--group 1032192 --output-tokens 16384 --linked-ledger
--reasoning-effort low --warm`。原始记录有 `finish_reason`、实际用量与推理分项。
[真实权重实测 JSONL](deepseek-v41-20261124.jsonl)

## DSH 工具与长历史

服务器 `dsh 0.1.5-rc.1` 使用临时 profile 和 Python 项目。TP8 Eager 基线完成两次真实代码
修改，第一轮只修复折扣计算，第二轮处理边界校验。最终两条单测通过，原测试文件完整。
主 Agent 同时开启两个子 Agent 流，单序列 vLLM 依次调度各请求，最多观察到两条等待请求。
Fork 继承 836,336 输入，命中 836,096 tokens，从早期历史准确返回记录。主 Agent 交付 4,973
tokens 的报告，所需九个章节和完成标记均出现。流程共 1,306.94 秒，测试期间零缓存抢占。
SDK 记录中一条约 60 秒的流没有回报用量与结束标记，流程随后继续并通过验收。

下列命令使用服务端 `infer` 的 Python 和已安装的 DSH SDK。产物只记录用量、延迟及验收标记。

```bash
python -B scripts/bench_qwen_dsh.py --config "$config" --children 2 --fork-history 820000 \
  --timeout 1600 --label deepseek-1017-dsh-fork --output "$out_dir/deepseek-dsh.jsonl"
```

独立的自动压缩测试推进到 973,301 个实际输入 tokens，触发 `compaction/start`、
`compaction/summary`、`compaction/end`。续接请求降到 491,133 输入，仍准确返回两个历史值，
全流程 113.16 秒，无缓存抢占。复现时将命令中的 `--fork-history 820000` 换成 `--compact`，
相应增加到 `--timeout 1800`。结束后用 `./scripts/serve_qwen.sh --deepseek stop` 释放 GPU。

## 单用户解码优化

同一 TP8 1017 权重，对照 Eager 与 `FULL_DECODE_ONLY`。Graph 关闭 `torch.compile`，捕获
单序列解码，留出临时显存，将 `gpu-memory-utilization` 从 0.87 调至 0.82。启动和运行日志
都确认 `FULL` 图执行，128K 解码批次实际命中图 255 步。两模式使用相同输入、采样方式、
输出预算及取证标准。每格为单次客户端实测。

| 模式 | 输入 / 输出 | 冷 TTFT（秒） | 热 TTFT（秒） | 冷 TPOT（毫秒） | 冷 Decode（tokens/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| TP8 Eager | 131,072 / 256 | 11.12 | 0.51 | 113.34 | 8.82 |
| TP8 Graph | 131,072 / 256 | 5.91 | 0.48 | 7.18 | 139.25 |
| TP8 Graph + DSpark 5 | 131,072 / 256 | 6.44 | 0.49 | 2.54 | 394.39 |
| TP8 Eager | 1,048,320 / 256 | 58.52 | 3.06 | 106.42 | 9.40 |
| TP8 Graph | 1,048,320 / 256 | 59.40 | 3.48 | 7.78 | 128.54 |
| TP8 Graph + DSpark 5 | 1,048,320 / 256 | 60.88 | 3.52 | 6.82 | 146.62 |
| TP8 Graph | 8,192 / 2,048 | 0.46 | — | 6.95 | 143.82 |
| TP8 Graph + DSpark 5 | 8,192 / 2,048 | 0.47 | — | 2.35 | 425.08 |

Graph 三组取证全过，满窗热前缀命中 1,048,192 tokens，冷测 SSE 片段最大间隔 15.33 毫秒，
单卡峰值 80,502 MiB。Graph API 于启动约 244 秒后就绪，另复测了鉴权、SSE、工具和思考模式。
两模式的原生满窗冷 TTFT 接近，主要收益来自解码。单次 128K 冷样本受首次路径预热影响。
DSpark 5 使用固定验证长度，关闭自适应验证。8K 输入共发起 499 轮草稿，草稿 2,495 tokens，
接受 1,551，接受率 62.16%，平均每轮输出 4.11 tokens（含目标输出）。满窗冷测接受率 51.83%，
冷、热 SSE 最大停顿分别为 925 和 1,023 毫秒，纯 Graph 同两轮为 15.33 和 14.20 毫秒。
DSpark 对短、中上下文更有利，满窗交互需要同时看平均速率和最长停顿。满窗单卡实测峰值
80,604 MiB。纯 Graph 与 DSpark 都通过了这组 1M 前中尾取证与 API 工具回归。
[真实权重实测 JSONL](deepseek-v41-20261124.jsonl)

### DSpark 长输出与工具回归

单用户 Turbo 继续使用相同权重、原生窗口和五草稿配置。以下测试临时把实验输出上限调到 32K。
生产配置的输出上限为 16K。

| 样本 | 输入 / 实际输出 | 冷或热 | TTFT（秒） | TPOT（毫秒） | 总耗时（秒） | 草稿接受率 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 跨位置核算，自然结束 | 1,032,192 / 5,875 | 冷 | 59.65 | 3.16 | 78.22 | 53.39% |
| 跨位置核算，自然结束 | 1,032,192 / 6,861 | 热 | 3.20 | 2.98 | 23.63 | 58.09% |
| 8K 输出容量，长度结束 | 131,072 / 8,192 | 冷 | 6.01 | 1.83 | 21.03 | 90.64% |
| 32K 输出容量，长度结束 | 8,192 / 32,768 | 冷 | 0.46 | 1.72 | 56.69 | 93.30% |

两条跨位置核算的编号和数量均正确，分别产生 4,203、5,241 个思考 tokens。相同题目的 Eager
冷、热耗时为 627.12、592.77 秒，各模式实际输出长度有差异。两条容量测试要求生成完整预算，
输出分别达到约 545 和 583 tokens/s。容量样本包含大量受强制长度影响的续写，作为实际代码任务的
参考应看上面的自然样本及 DSH 工作流。

在 Turbo 上重跑同一 DSH 工作流，通过两子 Agent、分阶段修复、单测、长历史 Fork 和交接报告。
Fork 实际输入 837,752、命中 837,504 tokens，报告 4,775 tokens，全流程 96.10 秒，Eager 为
1,306.94 秒。两次任务的工具轮数和实际输出不同，Turbo 期间无抢占。原生满窗交互默认选纯 Graph，
常规代码生成与 Agent 工作可切 Turbo。

复现对照时，分别用 `./scripts/serve_qwen.sh --deepseek start` 和 `./scripts/serve_qwen.sh
--deepseek start turbo` 启动，每次换模式前停止上一实例。用同一个基准和原生 tokenizer 运行
`--group 131072 --group 1048320 --full-output --warm`，另用
`--group 8192 --output-tokens 2048 --full-output` 测固定长度。容量实验将临时 overlay 中
`engine.override-generation-config.max_new_tokens` 写为 32768，然后用 `--group 131072
--output-tokens 8192 --full-output` 和 `--group 8192 --output-tokens 32768 --full-output`。

## 共享 API 与并发

单个八卡 TP8 worker，纯 Decode Graph，原生窗口与单用户一致。独立回环网关使用个人密钥、每人
最多两条在途请求、全局八条、120 秒排队上限。首次配置直接把两个中间件写进 vLLM YAML 列表，
CLI 将其展开为一个旗标和两个参数并拒绝启动。启动器改为逐个传 `--middleware`。复测同时保留
内部鉴权和 SSE 心跳，并通过网关 401、非流式、SSE、工具回传、思考与超窗拒绝。

两序列限额使用 0.80 目标显存和 4096-token 预填充分块。实测常驻 66,170 MiB/卡，进程组
及网关 PSS 共 283.78 GiB。Graph 捕获约 1 秒、0.09 GiB/卡，日志确认实际执行两序列图。
KV 池约 17,007,860 tokens。以下均为独立账号的一轮样本，短任务的延迟用范围表示。

| 场景 | 用户数 | 完成数 | 全组耗时（秒） | 请求 TTFT（秒） | 最大网关排队（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 短任务 | 1 | 1 | 1.68 | 0.35 | <0.001 |
| 短任务 | 2 | 2 | 2.36 | 0.22 | <0.001 |
| 短任务 | 4 | 4 | 6.19 | 0.26–2.17 | 1.90 |
| 128K 加三个短任务 | 4 | 4 | 12.55 | 短 0.26–1.83，长 6.90 | 1.58 |
| 满窗加三个短任务 | 4 | 4 | 74.04 | 短 0.26–4.34，长 68.01 | 4.10 |
| DSH 加持续代码输出 | 2 | 2 | 72.09 | DSH 见下，代码 0.46 | <0.001 |

满窗仍通过前中尾取证。最慢短请求 TPOT 40.64 毫秒，单条结束于约 26 秒。满窗混跑峰值
81,060 MiB/卡，KV 使用率峰值 6.14%，无抢占。这组显存峰值说明预填充和临时分配仍需要余量。
流式请求在 7 秒取消后，网关运行和排队回到零，后续的混跑与 Agent 场景通过。

两个独立账号并行，一位做 DSH 工具任务，另一位自然生成脚本。脚本实际输出 2,811 tokens，
23.03 秒完成且通过交付验证。DSH 主 Agent 与一个子 Agent 完成修复、单测、短历史 Fork 和
4,567-token 交接报告，耗时 71.99 秒。DSH SDK 有效 TTFT 采样 21 条，P50/P95 为 0.27/4.17 秒，
同样本 TPOT 为 6.95/7.72 毫秒。应用层流式片段停顿最长约 168 毫秒。

共享以两位同时进行持续工作为推荐起点，主 Agent 默认一个活跃子 Agent。四位短任务已通过，
大输入混跑需考虑 GPU 工作区和队列。实际 Windows 隧道和桌面操作单独验收。

四序列配置也跑过 1、2、4 个账号短任务。四人批次从两序列的 6.19 秒降至 4.13 秒，最大
网关排队由约 1.90 秒降至 0.4 毫秒。四人批次按 0.65 秒错开发送，引擎采样最多三条同时推理。
覆盖 1M 混跑、Agent 流程和取消的组合是两序列，维持其日常配置。两种配置的全部 10 个场景
均无抢占，四序列的长任务和六位用户未跑。
[共享原始记录](deepseek-v41-20261124.jsonl)

### 复现共享测试

复用正式共享配置，在八卡空闲时复制到私有目录，用独立状态名和端口运行。以下示例使用
Conda `infer` 中的 Python 创建配置和四把临时密钥。要对照四序列，可将 `slots` 改为 `4`。

```bash
umask 077
bench_dir=$(mktemp -d)
engine_python=/mnt/data2/yxj/.local/share/llm-infer/venvs/deepseek-v41-sm80/bin/python
slots=2
PYTHONPATH=scripts python -B - "$bench_dir" "$slots" <<'PY'
import json
from pathlib import Path
import sys
import yaml
from qwen_cluster import Cluster, DEEPSEEK_CLUSTER

run, slots = Path(sys.argv[1]), int(sys.argv[2])
cfg = yaml.safe_load(DEEPSEEK_CLUSTER.read_text())
cfg.update(name='bench-deepseek-' + run.name.split('.')[-1], **{'backend-port-start': 18154})
cfg['gateway']['port'] = 18054
model = next(iter(cfg['models']))
overlay = yaml.safe_load(Path(cfg['model-overlays'][model]).read_text())
overlay['engine']['max-num-seqs'] = slots
overlay['engine']['max-num-queued-reqs'] = slots + 3
overlay['engine']['compilation-config']['cudagraph_capture_sizes'] = [1, 2, 4] if slots == 4 else [1, 2]
overlay_path = run / 'worker.yaml'
overlay_path.write_text(yaml.safe_dump(overlay))
cfg['model-overlays'][model] = str(overlay_path)
config = run / 'cluster.yaml'
config.write_text(yaml.safe_dump(cfg))
accounts = Cluster(config).accounts()
try:
    users = [f'bench-{i + 1}' for i in range(4)]
    (run / 'keys.json').write_text(json.dumps([{'name': name, 'key': accounts.add(name, 2)} for name in users]))
finally:
    accounts.db.close()
PY
./scripts/serve_cluster.sh --config "$bench_dir/cluster.yaml" start
"$engine_python" -B scripts/bench_qwen_api.py multi --config "$bench_dir/cluster.yaml" \
  --keys "$bench_dir/keys.json" --workload configs/bench-long.yaml \
  --scenario brief1 --scenario brief2 --scenario brief4 --timeout 1500 --output "$bench_dir/brief.jsonl"
```

两序列继续同样命令，将场景改为 `cancel`、`mixed-128k`、`mixed-native`、`agent-and-peer`。
测试结束后的停止命令为 `./scripts/serve_cluster.sh --config "$bench_dir/cluster.yaml" stop`。

## 部署取舍与客户端验收

TP8 的真实常驻权重约为 41.9 GiB/卡。按单纯两倍缩卡负载推算，TP4 的显存已经紧张，原生
1M、动态工作区和 Graph 仍需空间。全卡运行时约 188.8 GiB 的 Engram 由主机托管。
此次先采用已通过真实验收的 TP8，TP4、EP、关闭 Engram Offload 和两模型同机共存未实测。
这台八卡机使用按需切换，长期同时在线需要另一台推理主机或额外 GPU。详细启停和 Windows
PowerShell 转发见 [README](../../README.md#deepseek-v41-flash) · [Windows 桌面接入](../../README.md#deepseek-harness-桌面版)。

鉴权、流式、工具、思考、Spawn、Fork 和压缩均在服务器回环或测试网关验收。本次连接范围
到服务器侧，DeepSeek 的 Windows iNode + SSH 隧道和桌面 Agent 实操仍需在 Windows 上复验。
