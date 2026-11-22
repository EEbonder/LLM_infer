"""用 vLLM 在单张 GPU 上连续试问本地模型。

在 scripts 目录运行以下命令（0 是 GPU 编号，可按需更换）。
    conda activate infer
    CUDA_VISIBLE_DEVICES=0 python VLLM_infer.py

每条输入独立生成，输入空行退出。
在启动命令前加 VLLM_LOGGING_LEVEL=INFO 可查看详细日志。
"""

import logging
import os
from pathlib import Path
from time import perf_counter


def configure_logging():
    level = os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING").upper()
    if level in ("INFO", "DEBUG"):
        return

    known_warnings = {
        "torch._opaque_base": ("torch._opaque_base is deprecated,",),
        "torch._library.opaque_object": (
            "register_opaque_type is deprecated,",
            "typ='value' is deprecated,",
        ),
        "vllm.config.vllm": ("Enforce eager set, disabling torch.compile",),
        "vllm.utils.system_utils": ("We must use the `spawn` multiprocessing start method.",),
        "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8": (
            "Your GPU does not have native support for FP8 computation but FP8 quantization is being used.",
        ),
    }

    def keep_log(record):
        if record.levelno != logging.WARNING:
            return True
        message = record.getMessage()
        if not message.startswith(known_warnings[record.name]):
            return True
        if record.name == "vllm.utils.system_utils":
            return not message.endswith("Reasons: CUDA is initialized")
        return False

    for logger_name in known_warnings:
        logging.getLogger(logger_name).addFilter(keep_log)


def main():
    print("正在加载模型…", flush=True)
    from vllm import LLM, SamplingParams

    model_dir = Path(__file__).resolve().parents[1] / "models" / "Qwen3.8-27B-FP8"

    # 试跑用较短的上下文，只启用文本输入，并跳过 CUDA Graph 捕获。
    start = perf_counter()
    llm = LLM(
        model=str(model_dir),
        max_model_len=2048,
        max_num_seqs=1,
        gpu_memory_utilization=0.60,
        language_model_only=True,
        enforce_eager=True,
        use_tqdm_on_load=False,
        disable_log_stats=False,  # 采集每个请求的计时数据。
    )
    print(f"模型加载与初始化耗时 {perf_counter() - start:.2f} s")
    print("输入空行退出\n")

    sampling_params = SamplingParams(temperature=0, max_tokens=128)
    while True:
        prompt = input("input: ").strip()
        if not prompt:
            break

        start = perf_counter()
        result = llm.chat(
            [{"role": "user", "content": prompt}],
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        )[0]
        elapsed = perf_counter() - start

        stats = result.metrics
        token_count = stats.num_generation_tokens
        tpot = "—"
        if token_count > 1:
            # 首 token 到末 token 的间隔平均到后续 token。
            decode_ms = (stats.last_token_ts - stats.first_token_ts) * 1000
            tpot = f"{decode_ms / (token_count - 1):.1f} ms/token"

        print(result.outputs[0].text)
        print(
            f"总耗时 {elapsed:.2f} s | TTFT {stats.first_token_latency * 1000:.1f} ms"
            f" | TPOT {tpot} | 生成 {token_count} tokens\n"
        )


# spawn 子进程会以 __mp_main__ 导入脚本，也要在加载依赖前配置日志。
if __name__ in ("__main__", "__mp_main__"):
    configure_logging()

if __name__ == "__main__":
    main()
