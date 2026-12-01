# Qwen3.8-27B-FP8 四卡引擎对照

## 环境

服务器驱动为 580.82.07，本机 CUDA 13.0，glibc 2.31。SGLang 的官方 Python wheel 要求 glibc 2.34，
因此在 `/mnt/data2/yxj/conda/envs/sglang` 用 Python 3.12 安装固定源码
`0bcd822377da7b5718e674eaf9c870d349424dd1`。实装 SGLang 0.5.19、Torch 2.13.0+cu130、
sglang-kernel 0.4.6.post1、FlashInfer 0.6.18、Transformers 5.12.1 和 Triton 3.7.1。
安装后的依赖检查、CPU 导入、张量运算及 CLI 参数检查均通过。
FP8 Marlin JIT 需要支持 C++20 的宿主编译器。复用服务器已有的用户态 GCC 14.3 工具链，
同 CUDA 13.0 成功编译 SM80 探针。启动器按核对过的 CUDA PCI 序号设置可见设备，
使 SGLang 能按数字序号初始化其自定义跨卡归约。
[SGLang 0.5.19](https://github.com/sgl-project/sglang/releases/tag/v0.5.19) ·
[匹配的 CUDA kernel](https://github.com/sgl-project/whl/releases/tag/v0.4.6.post1)

## 方法

实验复用本地 Qwen3.8-27B-FP8 权重和 A100-SXM4 80GB 的 GPU 0–3，卡间为 NV12。
TP4、TP2 和 TP1 分别固定为 0–3、0–1 和 0。共享测试通过同一 Gateway 对照
TP4×1 和 TP2×2，第二个 TP2 副本用 GPU 2、3。运行目录、密钥、端口和网关账号均为实验专用。
本轮已完成 TP4 直连和 TP2×2 部分用例的 vLLM 复测，后续只运行 SGLang。
表内注明对照数据的批次。端到端功能测试使用合成数据和临时 Python 项目。

vLLM 使用现有 `infer` 里的 0.34.0、Torch 2.14.0 和 Transformers 5.22.2。
SGLang 使用独立 Conda 环境和 v0.5.19 的模型实现。
窗口、模型文件、聊天模板、输出预算、BF16 KV、FP32 线性状态和目标活动并发数两边一致。
SGLang 0.5.19 对此架构拒绝 `--language-model-only`，因此加载完整模型，测量仍只发文本请求。
vLLM 根据混跑情况应用长预填充分块限制，SGLang 使用原生 chunked prefill、混合批和 Radix Cache。
显存比例以各引擎的分配语义设置，比较时记录实测峰值和各自的缓存容量。
vLLM 使用 `gpu-memory-utilization=0.80`，SGLang 常规对照使用 `mem-fraction-static=0.75`，
单卡容量补测单独记录为 0.80。
推测解码使用权重自带的 MTP 头，边界用例给验证步留位置。vLLM 的草稿指标来自引擎计数器。
SGLang 另通过 `return_spec_tokens_details` 记录单请求提议、接受与验证轮次。
[SGLang Qwen 配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Qwen/Qwen3.8-27B.mdx) ·
[历史 vLLM 对照](inference-optimization.md)

同一客户端发送相同的输入、采样参数、生成预算和并发到达顺序。容量样本记录服务端
`usage`、前中尾取证和结束原因。冷测使用独立缓存盐，热测原样重放。自然交付另检查
代码函数、章节和报告判定，保留提前停止与截断的实际输出。DSH 记录从首轮到最终测试与交接
的用时及全部模型调用。

TTFT 从客户端发起请求到首个生成增量。TPOT 取首尾生成增量的间隔除以实际输出量减一。
SSE 停顿按分块采样，MTP 下一个增量可以包含多个 tokens。吞吐采用整批完成的实际输出量
除以批次耗时。缓存、抢占或重排及排队等引擎数据保留原字段和单位，未发布的指标留空。

### vLLM 参照数据

本轮 TP4 直连和部分 TP2×2 共享数据与 SGLang 使用同一组物理卡。其余比较复用以下原始记录。
历史驱动和 GPU 组以各批记录为准，使用相同预算的固定长度样本比较速度，使用通过率和实际输出量比较自然任务。

| 对照项 | vLLM 来源 | 匹配口径 |
| --- | --- | --- |
| TP2 Eager、Graph、分段 Graph、MTP1/3/5、长分块 | [推理优化 JSONL](../performance-20261121.jsonl) | 8K 输入、512 实际输出，固定合成种子。配对混跑需同时匹配到达顺序和输出预算。 |
| TP1、TP2、TP4 Decode 与 TP4×1 DSH | [Turbo JSONL](single-user-turbo-20261123.jsonl) | 8K 输入、两边各生成 2K。DSH 对照记录实际生成量和验收结果。 |
| TP2×2 持续并发与长输出 | [正式拓扑 JSONL](gpu-topology-sustained-20261123.jsonl) | 复用 `configs/bench-long.yaml`，分别记录 HTTP 样本和真实 DSH 工作流。 |
| 1M 分档与长输出 | [Qwen 1M JSONL](qwen-million-20261123.jsonl) · [1M 长输出 JSONL](long-output-1m-20261124.jsonl) | TP4 YaRN，匹配输入、预算、种子、冷热顺序及取证。 |

## TP4 直连

8K 输入及 2K 实际输出在单独实例上复测。冷前缀和原样重放各三条，下表为中位数。
原始首次试跑中，SGLang 取消验收后仍有活跃请求，首条冷请求的 TTFT 包含排队影响。
复测前重新启动两边实例，将队列压力验收放在计时之后。

| 配置 | 冷 TTFT | 重放 TTFT | 冷 TPOT | 冷解码 | 重放命中 tokens | 单卡显存峰值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM TP4 Graph | 0.840 s | 0.167 s | 8.878 ms | 112.64 tokens/s | 7,488 | 65,070 MiB |
| SGLang TP4 Graph | 0.854 s | 0.851 s | 10.760 ms | 92.94 tokens/s | 0 | 63,882 MiB |

两边的 8K/2K 样本均通过取证和计数。SGLang 在该长度的三次重放都没有报告命中，
在 261,888 输入的重放中报告命中 253,952 tokens。按该版本源码，前缀匹配最多到输入
倒数第二个 token，GDN 还要求匹配到已有 SSM 状态。8,192 输入恰好为一块，唯一输入
检查点位于块末，超出可复用上限。混跑时首次冷请求被拆为 8,189 + 3，下一次命中 8,128。
长输入的日志也与复用前一块检查点吻合。
[前缀上限与状态跟踪](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/managers/schedule_batch.py) ·
[Mamba 缓存匹配](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/mem_cache/unified_cache/components/mamba_component.py)

SGLang 以 8,193 输入、256 输出作边界复测。冷、热实际输出均为 256，重放命中 8,192。
TTFT 从 1.048 秒降至 0.190 秒。该结果验证了分块边界附近少量输入变化对前缀复用的影响。

| 261,888 输入 + 256 预算 | 实际输出 | 冷 TTFT | 重放 TTFT | 冷 TPOT | 前中尾取证 |
| --- | ---: | ---: | ---: | ---: | --- |
| vLLM TP4 Graph | 256 | 48.14 s | 0.807 s | 12.344 ms | 通过 |
| SGLang TP4 Graph | 254 | 48.34 s | 2.951 s | 13.477 ms | 通过 |

SGLang 发布的上下文为 262,144。该版本在 worker 的最大请求长度和初始化生成长度时各扣一位，
实际组合为 262,142 tokens，两条原生满窗请求的固定输出验收记为未通过。
这两条均正常返回 HTTP 200 和 `finish_reason=length`。
[worker 长度限制](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/managers/tp_worker.py) ·
[调度器输出预算](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/managers/scheduler.py)

采用 261,886 输入、256 输出时，SGLang 冷、热两条均达到预算并通过取证，冷首字 48.21 秒，
重放首字 1.098 秒，命中 261,824 tokens。

| 245,760 输入 + 16,384 预算 | 实际输出 | 冷 TTFT | 冷 TPOT | 冷 E2E | 重放命中 tokens | 重放 E2E |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM TP4 Graph | 16,384 | 44.07 s | 12.375 ms | 246.82 s | 245,440 | 203.57 s |
| SGLang TP4 Graph | 16,382 | 44.14 s | 13.464 ms | 264.69 s | 237,568 | 223.53 s |

这一档两边各一条冷样本和一条重放。三处取证均正确，SGLang 同样少两个实际输出 tokens。

| TP4 冷测场景 | vLLM 批时长 | SGLang 批时长 | vLLM 短流最长停顿 | SGLang 短流最长停顿 |
| --- | ---: | ---: | ---: | ---: |
| 四条 8K，各生成 1,024 | 12.89 s | 15.95 s | 486 ms | 792 ms |
| 128K 加三条 32K，短流先开始 | 56.58 s | 58.20 s | 386 ms | 1,446 ms |
| 近 256K 加三条 32K，同时开始 | 71.68 s | 65.99 s | 578 ms | 2,117 ms |

每格一批。四条 8K 的整批吞吐分别为 317.86 和 256.86 tokens/s。
128K 混跑两边四条均生成 2,048。近 256K 冷混批中，SGLang 主请求为 254 个实际输出，
两边三条短流均为 512 个实际输出。

64K 模块任务各两条均通过。两边的 32K 整理任务均达到长度上限，交付未完成。
192K 审计的前后两条使用相同的两个种子。

| 192K 审计 | vLLM 实际输出与判定 | SGLang 实际输出与判定 |
| --- | --- | --- |
| 种子 1947 | 16,384，224/224，长度截断 | 15,039，211/224，自然结束 |
| 种子 1948 | 14,960，224/224，完整 | 15,215，224/224，完整 |

| DSH 工作流，每配置一轮 | vLLM | SGLang |
| --- | ---: | ---: |
| 一个子 Agent | 91.14 s，通过 | 164.98 s，通过 |
| 三个子 Agent | 98.79 s，通过 | 116.00 s，阶段验收失败 |
| 32K 合成历史 Fork | 109.68 s，通过 | 102.00 s，通过 |
| 128K 合成历史 Fork | 137.77 s，通过 | 121.90 s，通过 |
| 自动压缩及续接 | 71.34 s，通过 | 73.96 s，通过 |

SGLang 三子组实际观测到三个子流，最终单测和交接通过，但第一阶段提前修复第二个缺陷，
未达到按阶段验收的预期。两边长历史 Fork 均命中对应前缀，实际继承量及生成量有差异。
两边直连 Chat 烟测均通过。满载取消复测中，SGLang 已拒绝超额请求并释放一条排队请求。
取消生成中的流后，35 秒内运行/排队未达到预期的 4/2，最后观测为 4/3。vLLM 完成整个队列验收并恢复到 0/0。

SGLang 首次成功启动中，含 JIT 的 Decode Graph 捕获耗时 444.66 秒。随后复测已复用编译缓存，
服务约 76 秒达到首个基准请求可发出的状态。该启动开销未计入表中 TTFT。
两边启动日志分别报告 vLLM KV 池 3,472,186 tokens 及 SGLang `max_total_num_tokens=1745932`。
这两个数字使用各自的缓存计算口径。两边的服务都设为最多执行四条请求。

## 四卡共享

TP2×2 的两个 SGLang 副本各报告 `max_total_num_tokens=754269`。两边均通过共享网关的
Chat Completions 和 Responses 烟测。初始短批以 SGLang 的生成式探活运行，每档一批。

| TP2×2 场景 | vLLM 批时长 | SGLang 批时长 | HTTP 结果（两边相同） |
| --- | ---: | ---: | --- |
| 六位普通用户 | 12.19 s | 11.98 s | 6 条 200 |
| 六位用户，模拟 3 组父子任务 | 18.07 s | 18.05 s | 12 条 200 |
| 十五位用户各两条突发请求 | 17.83 s | 18.87 s | 18 条 200，12 条 503 |

SGLang 的默认 `/health` 会发出一次生成请求。并发预填充时，首次四人多轮测试触发了
网关 2.5 秒探活时限并由基准中止，原始结果记作 `A-ordinary4-generate-health`。
实验启动器用 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 切换到就绪检查，实际生成
由 API 和长负载验收。两个实验拓扑沿用同一网关的探活时限、准入和转发逻辑。
[SGLang 健康接口](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/entrypoints/http_server.py)

两边的 TP2×2 多轮 HTTP 用例各跑一批，表内均为本轮数据。四人每批 12 条流，六人每批 18 条流，
全部返回 HTTP 200。交付统计检查报告或代码内容及工具续轮。

| 场景 | vLLM 批时长 / 交付 | SGLang 批时长 / 交付 | 实际输出 tokens（vLLM / SGLang） |
| --- | ---: | ---: | ---: |
| 四人普通 | 56.17 s / 4/4 | 70.17 s / 2/4 | 9,183 / 9,565 |
| 六人普通 | 69.76 s / 6/6 | 68.07 s / 6/6 | 12,782 / 14,167 |
| 四人持续 | 74.13 s / 4/4 | 76.37 s / 3/4 | 13,301 / 12,901 |
| 六人持续 | 109.67 s / 4/6 | 107.69 s / 6/6 | 21,871 / 20,327 |
| 四人长交付 | 172.53 s / 2/4 | 185.01 s / 2/4 | 19,427 / 19,575 |
| 六人长短混跑 | 167.34 s / 5/6 | 161.73 s / 6/6 | 20,035 / 16,946 |

六人持续组的客户端 TPOT 中位数为 13.91 和 15.06 ms，网关排队最大值均为 1.4 ms，
单卡显存峰值分别为 65,346 和 64,114 MiB。两边在这些自然工作流中生成量不同。
未完成的普通及持续交付包含 4,096-token 截断和缺少完成标记。工具调用与结果续轮均已通过。

四位 API 用户与两位真实 DSH 用户混跑时，两边各有 67 条 API/DSH 请求记录，6/6 工作流完整交付。
vLLM 整批 148.67 秒，两位 DSH 用时 139.22、148.53 秒，交接输出 3,684、4,091 tokens。
SGLang 整批 157.21 秒，两位 DSH 用时 139.16、157.03 秒，交接输出 5,223、4,509 tokens。
两边各一批。

正式拓扑用例 `topology-C-extended4` 将 192K 审计预算提高到 16K。两边各一批，4/4 交付通过。
SGLang 整批 399.37 秒、共输出 28,767 tokens，vLLM 本轮样本为 430.43 秒和 29,327 tokens。
最慢的审计中，SGLang 自然输出 12,549 tokens、TPOT 20.38 ms，vLLM 自然输出 15,061 tokens、
TPOT 18.89 ms。实际生成长度解释了同一用例的部分完成时间差异。

TP2×2 经网关的近 256K 固定长度样本均取回三处证据。vLLM 实际组合为 261,888 + 256，
冷 TTFT 88.16 秒。SGLang 为 261,888 + 254，冷 TTFT 88.11 秒，严格输出预算检查失败。

SGLang 双副本通过一个子 Agent、三个子 Agent、32K 历史 Fork 和自动压缩续接，耗时
106.41、163.87、135.44 和 134.12 秒，各测一轮。三子组峰值同时打开四路模型流。
单请求取消验收确认客户端取消后网关回收席位。满载情况下的引擎队列回收见 TP4 直连验收。

### 两长四短混跑

`long-mix` 用例让 261,888 和 131,072 输入先发，再发四条 4K–16K 短请求。每档测一批。
TP4×1 只有四个执行席，两个短请求达到网关的 45 秒排队限时。

| 配置 | 最长输入 TTFT | 成功短请求 TTFT 范围 | 成功短请求 TPOT 范围 | HTTP 结果 |
| --- | ---: | ---: | ---: | --- |
| vLLM TP2×2，本轮 | 95.89 s | 4.38–9.39 s | 232.56–620.61 ms | 6 条 200 |
| SGLang TP2×2 | 89.50 s | 33.72–89.35 s | 17.76–31.32 ms | 6 条 200 |
| SGLang TP4×1 | 49.07 s | 67.53–67.55 s | 15.91–18.48 ms | 4 条 200，2 条 503 |

SGLang 双副本的短请求从网关入场仅等 0.3–0.7 ms，首字等待主要发生在副本内。
vLLM 更早给短请求首字，随后生成间隔更受长 Prefill 干扰。这个差异影响交互体验，即使整体吞吐接近。

### SGLang 的两种共享拓扑

两个配置的每副本执行席均为四个。下表每格一批，交付分母为参加这批的用户数。

| 工作流 | TP2×2 批时长 / 交付 | TP4×1 批时长 / 交付 | TP4×1 网关排队超时 |
| --- | ---: | ---: | ---: |
| 四人持续 | 76.37 s / 3/4 | 70.83 s / 4/4 | 0 |
| 六人持续 | 107.69 s / 6/6 | 106.55 s / 5/6 | 1 |
| 六人长短混跑 | 161.73 s / 6/6 | 158.07 s / 4/6 | 1 |
| 四位 API 加两位 DSH | 157.21 s / 6/6 | 161.06 s / 5/6 | 0 |
| 四人长交付，192K 审计预算 16K | 399.37 s / 4/4 | 334.27 s / 4/4 | 0 |

单 TP4 的两位 DSH 均完成最终单测、Fork 和报告。其中一位在第一阶段提前修好第二个缺陷，
因此阶段判定失败。该批网关排队峰值为 6。
四人长交付组的双 TP2 和单 TP4 实际总输出分别为 28,767 和 30,740 tokens。

## TP4 YaRN 1M

两边复用 `vllm-long.yaml` 的 YaRN factor 4、BF16 KV、单执行席和 1,000,000-token 窗口。
SGLang 的 `text_config.rope_parameters` 通过模型覆盖参数加载，服务发布 1,000,000，启动日志显示
`max_total_num_tokens=1736467`。基础 Chat、工具回传和思考分流均通过。
[YaRN MRoPE 实现](https://github.com/sgl-project/sglang/blob/v0.5.19/python/sglang/srt/layers/rotary_embedding/mrope.py)

### 分档容量和前缀缓存

每档冷、热各一条，输出预算 256。vLLM 列来自历史原始记录。两边每条都取回前中尾证据。

| 输入 tokens | vLLM 冷 / 热 TTFT | SGLang 冷 / 热 TTFT | SGLang 热命中 | SGLang 实际输出 |
| ---: | ---: | ---: | ---: | ---: |
| 261,888 | 47.941 / 0.878 s | 48.422 / 2.886 s | 253,952 | 256 |
| 524,288 | 143.228 / 1.677 s | 142.764 / 5.470 s | 516,096 | 256 |
| 786,432 | 284.893 / 2.402 s | 282.536 / 8.084 s | 778,240 | 256 |
| 900,000 | 360.436 / 2.833 s | 357.640 / 3.575 s | 899,968 | 256 |
| 999,744 | 434.605 / 3.083 s | 430.203 / 4.141 s | 999,424 | 254 |

vLLM 末档冷 TPOT 为 20.212 ms，SGLang 为 21.299 ms。SGLang 末档因两位内部预算未达到
严格输出目标，实际处理 999,998 tokens。SGLang 单卡显存峰值 63,852 MiB，历史 vLLM 约
65,092 MiB，均含预分配的 KV 池。
[历史 vLLM 分档](qwen-million-20261123.jsonl)

### 固定长输出

每格一条。两边均关闭思考，取证均通过，结束原因为 `length`。vLLM 列来自历史原始记录。

| 用例 | vLLM 实际输出 / TPOT / E2E | SGLang 实际输出 / TPOT / E2E |
| --- | ---: | ---: |
| 131,072 输入，冷 | 8,192 / 10.34 ms / 102.82 s | 8,192 / 12.15 ms / 118.07 s |
| 983,616 输入，冷 | 16,384 / 21.65 ms / 777.47 s | 16,382 / 21.04 ms / 763.20 s |
| 983,616 输入，热 | 16,384 / 21.67 ms / 357.95 s | 16,382 / 21.04 ms / 349.05 s |

近满窗长输出同样受两位内部预算限制。SGLang 冷、热 TTFT 分别为 418.56 和 4.45 秒，
重放命中 983,040 tokens。历史 vLLM 为 422.68 和 2.99 秒，重放命中 983,424。
SGLang 此档的 KV 池峰值为 57.59%，历史 vLLM 为 28.27%，分母为各引擎自身的缓存池。
[历史 vLLM 长输出](long-output-1m-20261124.jsonl)

### 自然交付与 DSH

983,616 输入的关联台账采用 `medium` 思考。SGLang 冷、热两轮都算对余额并自然结束，
每轮输出 5,011 tokens，其中 413 为思考，耗时 523.37 和 109.18 秒。历史 vLLM 同样通过，
两轮各输出 4,415 tokens，其中 845 为思考，耗时 514.19 和 95.00 秒。
[历史 vLLM 台账](qwen-million-20261123.jsonl)

自然输出用相同种子和验收条件。下表每格一条，vLLM 列来自历史记录。五组均取回前中尾证据，
均自然结束。

| 任务 / 种子 | vLLM 输出 / 交付 | SGLang 输出 / 交付 |
| --- | --- | --- |
| 64K 多文件代码 / 1947 | 6,139 / 通过 | 7,955 / 通过 |
| 64K 多文件代码 / 1948 | 6,175 / 缺测试函数 | 7,336 / 通过 |
| 192K 审计 / 1947 | 13,498 / 217/224 | 13,945 / 211/224 |
| 192K 审计 / 1948 | 14,963 / 224/224，通过 | 15,051 / 224/224，通过 |
| 983,616 输入审计 / 1947 | 15,043 / 217/224 | 14,890 / 211/224 |

近满窗审计的 SGLang TTFT 为 418.60 秒，E2E 730.93 秒。历史 vLLM 为 423.14 和 749.73 秒。
两份报告均未达到 224 项全对的交付要求。
[历史 vLLM 自然任务](long-output-1m-20261124.jsonl)

服务器 DSH SDK 各执行一次六轮开发。第六轮均触发压缩，两边都在压缩后继续编辑。

| 引擎 | 峰值输入 | 调用数 / 累计输出 | 最后一条回复 | 全流程 | 验收 |
| --- | ---: | ---: | ---: | ---: | --- |
| vLLM，历史 | 937,306 | 40 / 12,652 | 4 tokens | 644.46 s | 最终测试、发布编号与交接未通过 |
| SGLang | 938,509 | 38 / 14,049 | 388 tokens | 684.78 s | 发布编号与交接通过，最终专项测试未通过 |

SGLang 记录到两个子 Agent 和最多三条 SDK 流。发布编号、交接和受保护测试文件检查均通过。
完整六轮开发要求最后的专项测试也全部通过，因此两次均判为未通过。
[六轮任务与历史 vLLM 结果](long-context-output.md#dsh-六轮开发与自动压缩)

## CUDA Graph、张量并行与推测解码

后续算子级复测复现了本节默认路径的四卡 Decode 排序，并核实该环境中的 SGLang 自定义
归约曾因 CUDA driver 链接失败回退到 NCCL。实验配置恢复自定义归约时，8K/512 的排序发生
变化。长上下文 MTP 的底层分析也在同一报告中补充。
 [算子路径及通信、Attention 消融](qwen-engine-profiling.md)

SGLang TP4 的 8K 输入、2K 输出冷测中，Eager 和 Decode Graph 各三条且全部达标。
Eager 冷 TPOT 中位数为 84.874 ms，三次范围 84.753–85.576 ms。Decode Graph 中位数为
10.760 ms，解码速率由 11.78 提升到 92.94 tokens/s。两组各自重放三次，8,192 输入仍无前缀命中。

SGLang TP2 纯 Graph 的同一 8K 用例冷测 TPOT 中位数为 14.145 ms，约 70.70 tokens/s。
历史 vLLM TP2 为 13.152 ms、76.04 tokens/s。两边各三条冷测。
双卡近 256K 冷测中，SGLang TTFT 为 88.08 秒，重放为 4.75 秒。历史 vLLM 为 88.24 和
1.09 秒。SGLang 使用 253,952 个缓存 tokens，历史 vLLM 使用 261,248 个。
[历史 vLLM 等长输出与缓存](inference-optimization.md#等长输出与缓存)

双卡 245,760 输入、16,384 输出预算的冷测中，SGLang 实际输出 16,382，TPOT 19.00 ms，
E2E 391.07 秒。热批命中 237,568 tokens，E2E 315.96 秒。历史 vLLM 冷批完整输出 16,384，
TPOT 18.15 ms，E2E 376.9 秒。
[历史 vLLM 长输出容量](long-context-output.md#容量与显存)

双卡纯 Graph 的 128K 加三条 32K 混跑，短请求先开始，每条实际生成 2,048。
SGLang 冷批 91.78 秒，短流最长停顿 2.66 秒。历史 vLLM 为 93.79 秒和 0.70 秒。
SGLang 重放耗时 42.17 秒，历史 vLLM 为 39.84 秒。每边一批冷测和重放。
[历史 vLLM 长短混跑](single-user-turbo-20261123.jsonl)

双卡近 256K 加三条 32K 的两组冷批分别用时 115.35 和 115.19 秒，短流最长停顿约 3.92 秒。
两组主请求均输出 254 tokens 并通过取证。双卡满载取消复现了四卡的现象，取消进行中的流后
35 秒内仍观察到 4 运行、3 排队，预期为 4 运行、2 排队。

### TP2 Eager 与 Prefill Graph

SGLang 的分段档采用原生 `breakable` Prefill Graph 和 Full Decode Graph。日志确认实际重放，
包括 8,192-token 块。Prefill 图捕获耗时 51.85 秒，报告每卡额外占用 3.26 GB。
近 256K 冷首字及长短混跑每格一批。

| SGLang TP2 | 8K / 2K 冷 TPOT，三条中位数 | 近 256K 冷 TTFT | 近 256K 冷混跑 E2E |
| --- | ---: | ---: | ---: |
| Eager | 83.345 ms | 87.68 s | 145.94 s |
| Decode Graph | 14.145 ms | 88.08 s | 115.35 s |
| Breakable Prefill + Full Decode | 14.056 ms | 87.77 s | 115.09 s |

三档近 256K 主请求都取回证据，实际输出均为 254。三个冷混跑中的短流最长停顿均约 3.9 秒。

SGLang 把固定分块从 8,192 改为 832 后，近 256K 冷混跑从 115.35 增至 133.63 秒，
最长短流停顿从 3.92 降至 0.54 秒。历史 vLLM 同场景的 832 长分块为 133.35 秒和 0.59 秒。
两边的分块作用范围各异。SGLang 832 的两批冷测取证全对，两批热重放有 3/8 条取证失败，
因此这档保留作实验对照。
[历史 vLLM 分块记录](../performance-20261121.jsonl)

### TP4 MTP3

SGLang 以 EAGLE 三步、`topk=1` 加载 checkpoint 自带的 FP8 MTP 头，日志确认捕获目标验证、
草稿解码与扩展图。下表是冷测，8K 档每边三条取中位数，其余每格一条。

| 实际输入 / 输出 | vLLM MTP3 TPOT，历史 | SGLang MTP3 TPOT | SGLang TTFT |
| --- | ---: | ---: | ---: |
| 8,192 / 2,048 | 5.138 ms | 4.804 ms | 0.870 s |
| 32,768 / 4,096 | 10.766 ms | 4.888 ms | 3.696 s |
| 131,072 / 4,096 | 32.193 ms | 5.605 ms | 19.124 s |
| 261,882 / 256，给验证步留余量 | — | 5.745 ms | 50.328 s |

8K 三条冷流的解码中位数分别为 194.63 和 208.15 tokens/s。SGLang 提议 5,409 个草稿，
接受 4,342 个，接受率 80.27%，平均每次验证产出 3.41 tokens。历史 vLLM 为 4,418/5,172，
接受率 85.42%。SGLang 的 32K、128K 和近满窗用例均达到实际输出预算并通过前中尾取证。
[历史 vLLM MTP3 原始数据](single-user-turbo-20261123.jsonl)

四条 8K 短请求各生成 1,024 tokens。SGLang TP4 在一批中从纯 Graph 的 256.86 提升至
MTP3 的 478.47 tokens/s，批时长从 15.95 降至 8.56 秒。最长 SSE 停顿从 0.79 增至 1.72 秒。
MTP3 单卡峰值 65,614 MiB，对应纯 Graph 为 63,916 MiB。

SGLang MTP3 通过 Chat 与工具烟测，再完成三子 Agent 和 128K 历史 Fork 各一轮。
耗时分别为 69.78 和 92.35 秒，均同时观测到三个子 Agent 和四路 SDK 流，实际交接输出
5,259 和 4,806 tokens。128K 组的实际 Fork 输入为 149,213 tokens，命中 148,992。

MTP3 冷测混跑用了 261,626 和三条 32,768 输入，每条实际生成 512。未启用混合分块时，
批时长 67.49 秒，其中两路短流最长分别停顿 48.40 和 51.89 秒。原样重放整批 7.79 秒，
这一组的最长停顿为 1.16 秒。
采用相同请求启用 SGLang `--enable-mixed-chunk` 后，冷批 64.87 秒，短流最长停顿 2.23 秒，
三条短流 TPOT 为 102.67–116.97 ms。热批 5.98 秒，短流最长停顿 150.21 ms。两档各一批
冷测和重放，均通过计数和取证。真实 DSH 验收使用未启用混合分块的 MTP3 档。
混合分块这一档停止时，部分 rank 超过控制脚本的 60 秒回收限时，随后由 SGLang 清理退出。
已核对四张卡上的实验计算进程全部释放。

### TP2 MTP

SGLang MTP3 的 8K 输入、2K 输出冷解码中位数为 170.54 tokens/s，历史 vLLM MTP3 为
147.50 tokens/s。两边各三条。SGLang 共提议 5,247 个草稿并接受 4,397 个。
32K 和 128K 输入、实际输出 4,096 的冷 TPOT，SGLang 分别为 5.877、6.802 ms，历史
vLLM MTP3 为 12.971、36.168 ms，均各一条。SGLang 在 261,882 输入、256 输出时
TTFT 91.28 秒、TPOT 7.253 ms，三处取证通过。

未启用混合分块的双卡 MTP3，近 256K 加三条 32K 冷混跑四条都输出了 512，但最长短流停顿
达到 88.83 秒，原样重放则为 1.90 秒。该用例各一批。
[历史 vLLM MTP3 原始数据](single-user-turbo-20261123.jsonl)

| TP2 模式 | SGLang 8K / 2K TPOT 中位数 | SGLang 三条冷测合计接受率 | SGLang 8K / 512 TPOT | 历史 vLLM 8K / 512 TPOT | SGLang 261,882 / 256 TPOT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graph + MTP1 | 9.015 ms | 93.14% | 9.292 ms | 10.450 ms | 11.582 ms |
| Graph + MTP3 | 5.864 ms | 83.80% | 5.725 ms | 6.444 ms | 7.253 ms |
| Graph + MTP5 | 5.237 ms | 72.27% | 5.032 ms | 5.622 ms | 5.593 ms |
| Eager + MTP3 | 28.755 ms | 83.80% | 28.198 ms | 19.433 ms | 26.481 ms |

8K / 2K 各有三条冷测，其余各一次冷测。近 256K 样本给草稿池留出余量，SGLang 三档均达到
实际 256 输出和取证要求。MTP5 的 DSH 与共享场景未复测。
[历史 vLLM 草稿步数对照](inference-optimization.md#mtp)

### TP1 资源边界

固定 8K 输入、2K 输出各三条冷测，SGLang TP1 的解码中位数为 49.33 tokens/s，历史 vLLM
为 48.42 tokens/s。SGLang 每卡峰值 64,498 MiB。
SGLang 单卡 `mem-fraction-static=0.75` 时池容量为 258,871 tokens。服务声明 262,144 窗口，
261,888 输入的冷、热测试都在 SSE 中返回 400 错误，均未获得有效输出。
调到 0.80 后，池容量为 292,836，261,888 输入的两条请求均取证成功，实际输出 254。
采用 261,886 输入、256 输出后，冷、热两条均完整通过，首字分别用时 164.80 和 1.069 秒，
热重放命中 261,824。该档的冷首字超过历史单用户服务的 120 秒目标。
[历史 vLLM TP1 样本](single-user-turbo-20261123.jsonl)

## 选型

- **共享日常继续用 vLLM TP2×2 Decode Graph。** 普通与持续负载的整批时间接近。两长四短混跑时，
  同为双副本的 vLLM 给出更早的短任务首字。vLLM 通过了满载取消验收，也能用满原生 262,144。
- **单用户重任务保留 SGLang TP4 MTP3 实验档。** 固定 8K 短解码中位数超过 200 tokens/s，128K 冷 TPOT
  为 5.61 ms，三子 Agent 和 128K Fork 均通过。长短冷混跑对混合分块敏感，该变体已有一轮 API
  压测结果，完整 DSH 和共享负载仍待验证。
- **1M 继续使用已有的 vLLM 入口。** 两边的长输入冷 TTFT 与长解码接近。vLLM 通过严格满窗
  固定输出。近满窗审计和六轮开发在两边均未达到完整交付标准。

## 本轮原始数据

2026-11-30 实际运行 17 档 SGLang 配置，共 139 个矩阵用例，含单卡 0.80 容量补测。
同批还保留两项 SGLang 早期诊断、47 个已执行的 vLLM 参照用例及实例异常事件。
JSONL 共 335 行，保留请求指标、工作流验收、结束原因及失败样本。质量结论以各条的
`pass`、交付判定和取证字段为准。`exit_code` 记录基准进程返回值。
[本轮 JSONL](qwen-engine-comparison-20261130.jsonl)

## 复现

运行前确认目标 GPU 和回环端口空闲。服务器已有 SGLang 环境时可以直接运行基准。
重建环境时，先安装固定 Torch 版本及源码构建依赖，再单独构建 SGLang wheel，让 pip
为 transitive 依赖使用各自的构建隔离。以下安装命令仅在准备环境时使用。

```bash
umask 077
setup=$(mktemp -d)
sg=/mnt/data2/yxj/conda/envs/sglang
/home/yxj/miniconda3/bin/conda create -y -p "$sg" python=3.12 pip
sgpy="$sg/bin/python"
git clone --branch v0.5.19 --depth 1 https://github.com/sgl-project/sglang.git "$setup/src"
test "$(git -C "$setup/src" rev-parse HEAD)" = 0bcd822377da7b5718e674eaf9c870d349424dd1
CUDA_VISIBLE_DEVICES='' "$sgpy" -m pip install 'setuptools>=61' 'setuptools-rust>=1.11' \
  'setuptools-scm>=8' wheel torch==2.13.0 torchaudio==2.11.0 torchvision==0.28.0
CUDA_VISIBLE_DEVICES='' SGLANG_BUILD_RUST_EXTS=none "$sgpy" -m pip wheel --no-build-isolation \
  --no-deps --wheel-dir "$setup" "$setup/src/python"
CUDA_VISIBLE_DEVICES='' "$sgpy" -m pip install "$setup/sglang-0.5.19-py3-none-any.whl"
"$sgpy" -m pip check
```

用 Conda `infer` 启动基准客户端及控制脚本。
实验矩阵中的 `sglang-host-toolchain` 指向本机兼容的 GCC/G++ 工具链目录。

```bash
cd /mnt/data2/yxj/LLM_infer
umask 077
run=$(mktemp -d "$HOME/.local/state/llm-infer/qwen-engines.XXXXXX")
py=/mnt/data2/yxj/conda/envs/infer/bin/python
"$py" -B scripts/bench_qwen_engines.py --run-dir "$run" --dry-run
"$py" -Bu scripts/bench_qwen_engines.py --run-dir "$run" --backend sglang --profile tp4 --case decode-8k
"$py" -Bu scripts/bench_qwen_engines.py --run-dir "$run" --backend sglang --profile tp4-mtp3 --case agent-three
```

执行完整 SGLang 矩阵时保留 `--backend sglang`，省略 `--profile` 和 `--case`。
用相同的私有目录续跑时，逐组状态文件用于跳过已执行的用例。重新测量已完成的用例时使用新目录。
长时间运行可把控制命令放入 tmux。每组结束后控制器停止本组实例。
[实验矩阵](../../configs/experiments/qwen-engines.yaml) · [基准入口](../../scripts/bench_qwen_engines.py)
