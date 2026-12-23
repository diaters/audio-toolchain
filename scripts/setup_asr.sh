#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/audio_toolchain_work}"
REPO_DIR="${REPO_DIR:-/content/audio_toolchain}"
GIT_REPO_URL="${GIT_REPO_URL:-https://github.com/diaters/audio-toolchain.git}"
GIT_BRANCH="${GIT_BRANCH:-main}"
SKIP_GIT_SYNC="${SKIP_GIT_SYNC:-0}"

export LD_LIBRARY_PATH="/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
nvidia-smi || true

export MODELSCOPE_CACHE="${WORK_ROOT}/cache/modelscope"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
mkdir -p "${MODELSCOPE_CACHE}" "${HF_HOME}"

if [[ "${SKIP_GIT_SYNC}" != "1" ]]; then
  if [[ -d "${REPO_DIR}/.git" ]]; then
    git -C "${REPO_DIR}" pull origin "${GIT_BRANCH}"
  else
    git clone -b "${GIT_BRANCH}" "${GIT_REPO_URL}" "${REPO_DIR}"
  fi
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y ffmpeg
fi

pip install -q -U "${REPO_DIR}[asr]"

atc --root "${WORK_ROOT}" init
atc --root "${WORK_ROOT}" doctor --pipeline asr
echo "[setup_asr] Ready. WORK_ROOT=${WORK_ROOT}"
