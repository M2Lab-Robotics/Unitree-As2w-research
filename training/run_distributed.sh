#!/usr/bin/env bash
# Two GPUs train one shared policy. --num_envs is the count on EACH GPU.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv-train/bin/python"
[[ -x "$PY" ]] || { echo "请先执行 bash training/setup_server.sh" >&2; exit 1; }
CHECK_ARGS=()
if [[ "${1:-}" == --check-only ]]; then
    shift
    CHECK_ARGS=(--num_envs 8 --max_iterations 2 --run_name distributed_check)
fi
if [[ "${1:-}" == --gpus ]]; then
    [[ "${2:-}" =~ ^[0-9]+,[0-9]+$ ]] || { echo "--gpus 需要两个 GPU 编号，例如 0,4" >&2; exit 1; }
    gpu_uuids="$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader | paste -sd, -)"
    export CUDA_VISIBLE_DEVICES="$gpu_uuids"
    shift 2
fi
"$PY" -c 'import torch; assert torch.cuda.device_count() >= 2, "双卡训练需要至少两张可见的 NVIDIA GPU"'
"$PY" training/scripts/preflight.py --environment
exec "$PY" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node=2 \
    training/scripts/train.py --distributed --headless \
    "${CHECK_ARGS[@]}" "$@"
