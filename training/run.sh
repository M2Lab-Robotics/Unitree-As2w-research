#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv-train/bin/python"
[[ -x "$PY" ]] || { echo "请先执行 bash training/setup_server.sh" >&2; exit 1; }
HOST_LIBS="$ROOT/.deps/host-libs/usr/lib/x86_64-linux-gnu"
if [[ -d "$HOST_LIBS" && ":${LD_LIBRARY_PATH:-}:" != *":$HOST_LIBS:"* ]]; then
    export LD_LIBRARY_PATH="$HOST_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -d "$ROOT/.deps/runtime" ]]; then
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$ROOT/.deps/runtime}"
fi
"$PY" training/scripts/preflight.py --environment
if [[ "${1:-}" == --check-only ]]; then
    shift
    exec "$PY" training/scripts/train.py --num_envs 8 --max_iterations 1 --headless --run_name server_check "$@"
fi
exec "$PY" training/scripts/train.py --headless "$@"
