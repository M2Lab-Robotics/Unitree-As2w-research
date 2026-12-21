#!/usr/bin/env bash
# NPROC_PER_NODE GPUs train one shared policy. --num_envs is the count on EACH GPU.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv-train/bin/python"
[[ -x "$PY" ]] || { echo "请先执行 bash training/setup_server.sh" >&2; exit 1; }
if [[ "${1:-}" == --nproc ]]; then
    [[ -n "${2:-}" ]] || { echo "--nproc 需要指定 GPU 数量" >&2; exit 1; }
    NPROC_PER_NODE="$2"
    shift 2
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ && "$NPROC_PER_NODE" -ge 2 ]] || {
    echo "NPROC_PER_NODE 必须为至少 2 的整数" >&2; exit 1;
}
HOST_LIBS="$ROOT/.deps/host-libs/usr/lib/x86_64-linux-gnu"
if [[ -d "$HOST_LIBS" && ":${LD_LIBRARY_PATH:-}:" != *":$HOST_LIBS:"* ]]; then
    export LD_LIBRARY_PATH="$HOST_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -d "$ROOT/.deps/runtime" ]]; then
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$ROOT/.deps/runtime}"
fi
"$PY" training/scripts/preflight.py --environment
"$PY" -c 'import sys, torch; n = int(sys.argv[1]); assert torch.cuda.device_count() >= n, f"需要 {n} 张可见的 NVIDIA GPU，当前只有 {torch.cuda.device_count()} 张"' "$NPROC_PER_NODE"
CHECK_ARGS=()
if [[ "${1:-}" == --check-only ]]; then
    shift
    CHECK_ARGS=(--num_envs 8 --max_iterations 2 --run_name distributed_check)
fi
exec "$PY" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
    training/scripts/train.py --distributed --headless \
    "${CHECK_ARGS[@]}" "$@"
