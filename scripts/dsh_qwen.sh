#!/usr/bin/env bash
# 在当前工作目录启动本地 Qwen 的 DeepSeek Harness。
set -eu
scripts_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec /mnt/data2/yxj/conda/envs/infer/bin/python -B "$scripts_dir/dsh_qwen.py" "$@"
