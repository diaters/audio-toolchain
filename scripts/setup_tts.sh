#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/audio_toolchain_work}"
REPO_DIR="${REPO_DIR:-/content/audio_toolchain}"
COSYVOICE_DIR="${COSYVOICE_DIR:-/content/CosyVoice}"
GIT_REPO_URL="${GIT_REPO_URL:-https://github.com/diaters/audio-toolchain.git}"
GIT_BRANCH="${GIT_BRANCH:-main}"
SKIP_GIT_SYNC="${SKIP_GIT_SYNC:-0}"
COSYVOICE_MODEL_ID="${COSYVOICE_MODEL_ID:-FunAudioLLM/Fun-CosyVoice3-0.5B-2512}"
MODEL_HUB="${MODEL_HUB:-hf}"

export LD_LIBRARY_PATH="/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}"
export MODELSCOPE_CACHE="${WORK_ROOT}/cache/modelscope"
export HF_HOME="${WORK_ROOT}/cache/huggingface"
export HF_HUB_DISABLE_PROGRESS_BARS=1
export COSYVOICE_DIR
mkdir -p "${MODELSCOPE_CACHE}" "${HF_HOME}" "${WORK_ROOT}/cache/cosyvoice"

nvidia-smi || true

if [[ "${SKIP_GIT_SYNC}" != "1" ]]; then
  if [[ -d "${REPO_DIR}/.git" ]]; then
    git -C "${REPO_DIR}" pull origin "${GIT_BRANCH}"
  else
    git clone -b "${GIT_BRANCH}" "${GIT_REPO_URL}" "${REPO_DIR}"
  fi
fi

if [[ ! -d "${COSYVOICE_DIR}" ]]; then
  git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git "${COSYVOICE_DIR}"
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v sox >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y ffmpeg sox libsox-dev
fi

# Curated inference-only dependencies (never install upstream CosyVoice/requirements.txt).
REQ_COLAB="${REPO_DIR}/configs/requirements-cosyvoice3-colab.txt"
if [[ ! -f "${REQ_COLAB}" ]]; then
  echo "Missing curated requirements file: ${REQ_COLAB}" >&2
  exit 1
fi
pip install --prefer-binary -r "${REQ_COLAB}"
pip install -q wget pyworld

python3 - <<'PY'
import hyperpyyaml, onnxruntime, whisper, x_transformers  # noqa: F401
import transformers

if transformers.__version__ != "4.51.3":
    raise RuntimeError(
        f"Expected transformers==4.51.3 for CosyVoice 3, got {transformers.__version__}."
    )
print("Verified CosyVoice 3 runtime dependencies (transformers==4.51.3).")
PY

if [[ "${MODEL_HUB}" == "hf" ]]; then
  pip install -q huggingface_hub
else
  pip install -q modelscope
fi

pip install -q -U "${REPO_DIR}[tts]"
atc --root "${WORK_ROOT}" init

WORK_ROOT="${WORK_ROOT}" COSYVOICE_DIR="${COSYVOICE_DIR}" COSYVOICE_MODEL_ID="${COSYVOICE_MODEL_ID}" MODEL_HUB="${MODEL_HUB}" python3 - <<'PY'
import os
import shutil
from pathlib import Path
from audio_toolchain.tts.runner import is_cosyvoice_model_complete

work_root = Path(os.environ["WORK_ROOT"])
cv_dir = Path(os.environ["COSYVOICE_DIR"])
model_id = os.environ["COSYVOICE_MODEL_ID"]
model_hub = os.environ["MODEL_HUB"].lower().strip()

# Seed default demo voice if tts/voices has no audio files yet.
voices_dir = work_root / "tts" / "voices"
voices_dir.mkdir(parents=True, exist_ok=True)
existing_audio = [
    p for p in voices_dir.iterdir()
    if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac"}
]
demo_src = cv_dir / "asset" / "zero_shot_prompt.wav"
if not existing_audio and demo_src.exists():
    demo_dst = voices_dir / "default_demo.wav"
    shutil.copy2(demo_src, demo_dst)
    (voices_dir / "voices.yaml").write_text(
        "default_voice: default_demo\n"
        "voices:\n"
        "  default_demo:\n"
        "    prompt_audio: default_demo.wav\n"
        "    prompt_text: '希望你以后能够做的比我还好呦。'\n"
        "    description: 'CosyVoice 官方示例参考音频（自动初始化，仅用于开箱测试）'\n"
        "    default_instruct: ''\n"
        "    default_speed: 1.0\n",
        encoding="utf-8",
    )
    print(f"[setup_tts] Seeded default demo voice at {demo_dst}")

# Download / verify Fun-CosyVoice3-0.5B weights.
model_dir = work_root / "cache" / "cosyvoice" / "Fun-CosyVoice3-0.5B"
marker = model_dir / ".download_complete"
complete, missing = is_cosyvoice_model_complete(model_dir)
if not complete or not marker.exists():
    print(f"[setup_tts] Downloading {model_id} from {model_hub} (missing={missing}) ...")
    if model_hub == "hf":
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
        snapshot_download(repo_id=model_id, local_dir=str(model_dir))
    else:
        from modelscope import snapshot_download

        snapshot_download(model_id, local_dir=str(model_dir))

    complete, missing = is_cosyvoice_model_complete(model_dir)
    if not complete:
        raise RuntimeError(f"CosyVoice 3 model download incomplete, missing: {missing}")
    marker.write_text(f"{model_hub}:{model_id}\n", encoding="utf-8")
    print(f"[setup_tts] Download verified: {model_dir}")
else:
    print(f"[setup_tts] Reusing cached model at {model_dir}")
PY

atc --root "${WORK_ROOT}" doctor --pipeline tts
echo "[setup_tts] Ready. WORK_ROOT=${WORK_ROOT}"
