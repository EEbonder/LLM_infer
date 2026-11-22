#!/usr/bin/env bash
# 用现有 infer 环境管理共享网关与它自己的 vLLM 实例。
set -eu
scripts_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec /mnt/data2/yxj/conda/envs/infer/bin/python -B "$scripts_dir/qwen_cluster.py" "$@"
