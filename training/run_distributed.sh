#!/usr/bin/env bash
# Two GPUs train one shared policy. --num_envs is the count on EACH GPU.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv-train/bin/python"
[[ -x "$PY" ]] || { echo "请先执行 bash training/setup_server.sh" >&2; exit 1; }
"$PY" training/scripts/preflight.py --environment
env -u CUDA_VISIBLE_DEVICES "$PY" -c 'import torch; assert torch.cuda.device_count() >= 2, "双卡训练需要至少两张可见的 NVIDIA GPU"'
CHECK_ARGS=()
if [[ "${1:-}" == --check-only ]]; then
    shift
    CHECK_ARGS=(--num_envs 8 --max_iterations 2 --run_name distributed_check)
fi
exec env -u CUDA_VISIBLE_DEVICES "$PY" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node=2 \
    training/scripts/train.py --distributed --task AS2W-Flat-v0 --headless \
    "${CHECK_ARGS[@]}" "$@"
