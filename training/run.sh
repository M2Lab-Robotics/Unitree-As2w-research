#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv-train/bin/python"
[[ -x "$PY" ]] || { echo "请先执行 bash training/setup_server.sh" >&2; exit 1; }
"$PY" training/scripts/preflight.py --environment
if [[ "${1:-}" == --check-only ]]; then
    shift
    exec "$PY" training/scripts/train.py --task AS2W-Flat-v0 --num_envs 8 --max_iterations 1 --headless --run_name server_check "$@"
fi
exec "$PY" training/scripts/train.py --task AS2W-Flat-v0 --headless "$@"
