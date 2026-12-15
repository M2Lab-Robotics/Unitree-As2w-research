#!/usr/bin/env bash
# Reproducible local installation of CycloneDDS (0.10.x) and pinned unitree_sdk2py
# into this repository's isolated .deps/ and .venv/ (no system /usr/local writes).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPS_DIR="${ROOT_DIR}/.deps"
CYCLONE_SRC="${DEPS_DIR}/cyclonedds"
CYCLONE_INSTALL="${CYCLONE_SRC}/install"
SDK_SRC="${DEPS_DIR}/unitree_sdk2_python"
SDK_COMMIT="814556d15970dd2ecf1c9984e845ca02ab07e206"
VENV_PY="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "[ERROR] .venv not found. Run 'uv sync --locked' in ${ROOT_DIR} first." >&2
  exit 1
fi

mkdir -p "${DEPS_DIR}"

if [[ ! -d "${CYCLONE_SRC}/.git" ]]; then
  echo "[1/4] Cloning Eclipse CycloneDDS (releases/0.10.x)..."
  git clone --depth 1 -b releases/0.10.x https://github.com/eclipse-cyclonedds/cyclonedds.git "${CYCLONE_SRC}"
fi

if [[ ! -f "${CYCLONE_INSTALL}/lib/libddsc.so" ]]; then
  echo "[2/4] Building CycloneDDS C library into .deps/cyclonedds/install..."
  cmake -S "${CYCLONE_SRC}" -B "${CYCLONE_SRC}/build" \
    -DCMAKE_INSTALL_PREFIX="${CYCLONE_INSTALL}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_IDLC=ON \
    -DBUILD_DDSPERF=OFF \
    -DENABLE_SECURITY=OFF \
    -DENABLE_SSL=OFF
  cmake --build "${CYCLONE_SRC}/build" -j"$(nproc)"
  cmake --install "${CYCLONE_SRC}/build"
else
  echo "[2/4] CycloneDDS already installed at ${CYCLONE_INSTALL}; skipping C build."
fi

if [[ ! -d "${SDK_SRC}/.git" ]]; then
  echo "[3/4] Cloning unitree_sdk2_python..."
  git clone https://github.com/unitreerobotics/unitree_sdk2_python.git "${SDK_SRC}"
fi
git -C "${SDK_SRC}" fetch --quiet origin || true
git -C "${SDK_SRC}" checkout --quiet "${SDK_COMMIT}"

echo "[4/4] Installing cyclonedds==0.10.5 and pinned unitree_sdk2py into .venv..."
CYCLONEDDS_HOME="${CYCLONE_INSTALL}" \
  uv pip install --python "${VENV_PY}" --no-binary cyclonedds cyclonedds==0.10.5
uv pip install --python "${VENV_PY}" --no-deps -e "${SDK_SRC}"

echo "[VERIFY] Testing unitree_sdk2py + CycloneDDS import..."
"${VENV_PY}" -c "import cyclonedds, unitree_sdk2py; from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, LowCmd_; print('OK:', cyclonedds.__file__)"
echo ""
echo "Done! Note: use '.venv/bin/python' (or 'uv run --no-sync python') when running SDK scripts;"
echo "running 'uv run --locked' will resync .venv to uv.lock and remove optional SDK packages."
