#!/usr/bin/env bash
# 用现有 infer 环境管理 tmux 中的 Qwen API。
set -eu
scripts_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec /mnt/data2/yxj/conda/envs/infer/bin/python -B "$scripts_dir/qwen_service.py" "$@"
