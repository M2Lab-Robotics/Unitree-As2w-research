#!/usr/bin/env bash
# 从任意目录执行；环境和 Isaac Lab 引擎独立安装在本仓库内。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v uv >/dev/null || { echo "请先安装 uv：https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
command -v git >/dev/null
command -v nvidia-smi >/dev/null || { echo "请先安装 NVIDIA 驱动，确保 nvidia-smi 正常。" >&2; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "仅支持 Linux x86_64 训练服务器" >&2; exit 1; }
LAB_COMMIT=c91a125c73c8b574878419a9583afc0b63b99f0a
LAB="$ROOT/.deps/IsaacLab"
mkdir -p "$ROOT/.deps"
if [[ ! -d "$LAB" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/isaac-sim/IsaacLab.git "$LAB"
    git -C "$LAB" checkout --detach "$LAB_COMMIT"
fi
[[ "$(git -C "$LAB" rev-parse HEAD)" == "$LAB_COMMIT" ]] || { echo "Isaac Lab 提交与固定版本不符，请检查 .deps/IsaacLab" >&2; exit 1; }
[[ -z "$(git -C "$LAB" status --porcelain --untracked-files=no)" ]] || { echo "Isaac Lab 存在本地修改，请先检查" >&2; exit 1; }
if [[ ! -d .venv-train ]]; then
    uv venv --no-project --python 3.11 --seed .venv-train
fi
PY="$ROOT/.venv-train/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,11), "训练环境必须为 Python 3.11"'
"$PY" -m pip install pip==25.2 setuptools==80.9.0 wheel==0.45.1 toml==0.10.2
"$PY" -m pip install -c training/constraints.txt torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -c training/constraints.txt 'isaacsim[all,extscache]==5.0.0' --extra-index-url https://pypi.nvidia.com
"$PY" -m pip install --no-build-isolation -c training/constraints.txt \
    -e "$LAB/source/isaaclab" -e "$LAB/source/isaaclab_assets" \
    -e "$LAB/source/isaaclab_tasks" -e "$LAB/source/isaaclab_rl[rsl_rl]" \
    -r training/requirements.txt
"$PY" -m pip check
"$PY" training/scripts/preflight.py --environment
"$PY" -m pip freeze > .deps/training-installed.txt
printf '%s\n' '安装完成。下一步执行：bash training/run.sh --check-only' '首次启动 Isaac Sim 时请阅读并按提示处理 NVIDIA 许可。'
