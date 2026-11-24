# 配置归档

日常 Graph 和 Eager 的启停、切换见[项目 README](../../README.md#切换-cuda-graph-和-eager)。
这里保留性能对照用的配置，方便复现实测和继续实验。

## 原 Eager 基线

[`baseline/vllm-eager.yaml`](baseline/vllm-eager.yaml) 是归档前的完整主配置，使用两张 A100、
TP2 和 256K 上下文。它包含当时的模型、服务、调度和 DSH 参数，可用 `--config` 加载。

## 实验配置

`experiments/` 下注明为主配置的文件用 `--config` 加载。覆盖文件用 `--overlay` 加到主配置上。

| 文件 | 用途与验证范围 |
| --- | --- |
| [vllm-mtp3.yaml](experiments/vllm-mtp3.yaml) | 开启 MTP，模型每步最多尝试 3 个草稿 token。Graph 和 Eager 两组都做过 API 基准，长输入解码的取舍见性能报告。 |
| [vllm-tp4.yaml](experiments/vllm-tp4.yaml) | 使用 GPU 0、1、4、5，TP4。可分别搭配日常 Graph 或原 Eager 基线，复现两种四卡对照。 |
| [vllm-graph-piecewise.yaml](experiments/vllm-graph-piecewise.yaml) | 启用 `FULL_AND_PIECEWISE`，对照纯解码 Graph 的支持范围、速度和显存用量。已做 API 基准。 |
| [vllm-graph-prefill832.yaml](experiments/vllm-graph-prefill832.yaml) | 把混跑中的长预填充分块缩为 832 tokens，实测单次输出停顿更短，整组完成时间更长。 |
| [vllm-single.yaml](experiments/vllm-single.yaml) | 只允许一条推理序列，总在途上限为 2，用于近 256K 的单请求验收。 |
| [vllm-deepseek-eager.yaml](experiments/vllm-deepseek-eager.yaml) | 加到 DeepSeek 主配置，复现八卡 Eager、0.87 显存预算和原生 1M 验收。日常 Graph、Turbo 和共享入口见 [项目 README](../../README.md#deepseek-v41-flash)。 |

## 如何复现

从项目根目录执行。四卡 Graph 对照使用日常主配置，只叠加四卡参数。它使用日常服务名和端口，
先停掉相同服务，再启动。

```bash
cd /mnt/data2/yxj/LLM_infer
./scripts/serve_qwen.sh --overlay configs/archive/experiments/vllm-tp4.yaml start
```

要复现 Eager + MTP3，选原 Eager 基线，再叠加 MTP 参数。复现四卡 Eager 时，同样用
原 Eager 基线，把下面的 MTP 文件换成四卡文件。

```bash
./scripts/serve_qwen.sh --config configs/archive/baseline/vllm-eager.yaml \
  --overlay configs/archive/experiments/vllm-mtp3.yaml start
```

复现原单请求验收以原 Eager 基线为主配置。已经验收的 TP4 YaRN 配置迁至
[vllm-long.yaml](../vllm-long.yaml)，启停方式见[根 README](../../README.md#百万上下文)。

API 和性能回归用现有脚本，从项目根目录运行。

```bash
conda activate infer
python -B scripts/smoke_qwen_api.py
python -B scripts/smoke_qwen_api.py --scheduler
python -B scripts/bench_qwen_api.py --group 261888
```

基准用 `--output` 保存 JSONL，`--warm` 重放同一前缀。`--output-tokens 512 --full-output`
固定常规输出长度，接近上限的请求按剩余 token 预算生成。
完整结果与复现步骤见[单实例性能报告](../../docs/experiments/inference-optimization.md#复现单实例性能)。
