#!/usr/bin/env bash
# Unified 6-GPU resume wrapper delegating to as2w.py + experiments/archive/him-allterrain/config.yaml.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
RESUME_EXP="${RESUME_EXP:-him-allterrain}"
RESUME_RUN="${RESUME_RUN:-2026-12-21_08-12-36_resume4000_allterrain_6gpu}"
RESUME_CKPT="${RESUME_CKPT:-6750}"
RUN_NAME="${RUN_NAME:-v2_from6750_allterrain_6gpu}"
CHECKPOINT="logs/rsl_rl/$RESUME_EXP/$RESUME_RUN/model_${RESUME_CKPT}.pt"
[[ -f "$CHECKPOINT" ]] || { echo "缺少续训检查点：$CHECKPOINT" >&2; exit 1; }
# Align CUDA's mixed-model enumeration with the Vulkan/Isaac physical GPU order.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export PYTHONUNBUFFERED=1
# The installed Isaac Sim is already used by this experiment; avoid six interactive startup prompts.
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
if [[ -d "$ROOT/.deps/host-libs/usr/lib/x86_64-linux-gnu" ]]; then
    export LD_LIBRARY_PATH="$ROOT/.deps/host-libs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$ROOT/.deps/runtime}"
mkdir -p "$XDG_RUNTIME_DIR"
exec "$ROOT/.venv-train/bin/python" as2w.py train \
    --exp him-allterrain --gpus 6 \
    --resume-exp "$RESUME_EXP" --run "$RESUME_RUN" --ckpt "$RESUME_CKPT" \
    --reset-optimizer --run-name "$RUN_NAME" "$@"
