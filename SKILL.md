---
name: audio-toolchain
description: Use this skill when transcribing podcast/video audio to text with FunASR (speaker diarization, timestamps, punctuation, hotwords) or synthesizing single/multi-speaker podcasts from scripts with CosyVoice 3 using Google Colab CLI (`colab new` / `colab ssh` / `colab upload` / `colab download` / `colab stop`) with a Local-first architecture (no Colab notebooks, no Google Drive). Covers local CLI (`atc`) validation, remote setup scripts, single-session safety rules, single-job and batch execution, and downstream podcast summary/script generation.
---

# Audio Toolchain (FunASR + CosyVoice 3 via Colab SSH)

A **Local-first** podcast audio toolchain powered by **`google-colab-cli`** (`colab new` / `colab ssh` / `colab upload` / `colab download` / `colab stop`) — **no Colab notebooks and no Google Drive mount required**:

- **Audio → Text (FunASR)**: `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` speaker diarization + hotwords.
- **Text → Audio (CosyVoice 3)**: `Fun-CosyVoice3-0.5B-2512` zero-shot voice cloning, per-segment `instruct` control, segment cache/resume, `-16 LUFS` loudness normalization, optional intro/outro BGM.

Repo: `https://github.com/diaters/audio-toolchain`

## 1. Hard Rules for Agents

1. **Colab-only inference**: Do **NOT** install GPU/model dependencies (`funasr`, `CosyVoice`, `torch`, `modelscope`) locally, and do **NOT** run `atc asr`, `atc tts`, `atc run-asr`, or `atc run-tts` on the local machine. All transcription and synthesis must execute on a remote Colab GPU via `colab ssh`.
2. **Single active Colab session (anti-abuse)**: Never open more than **1 active Colab session** at any time. Always run `colab sessions` first; if any session is active, stop it (`colab stop -s <name>` or `colab stop --all`) before creating a new one. Keep ASR (`atc-asr`) and TTS (`atc-tts`) in separate sessions to avoid dependency conflicts (e.g., CosyVoice 3 pins `transformers==4.51.3`).
3. **Release immediately**: Immediately after downloading outputs from the VM, run `colab stop -s <name>` to release the GPU and save compute units (unless the user explicitly asks to keep the session alive for multi-turn debugging).
4. **Local pre-validation for TTS**: Always run `atc validate-tts <script> --voices <voices.yaml>` locally before provisioning a Colab GPU for TTS.
5. **GPU default & upgrade**: Default to `--gpu T4` (best CU efficiency for 0.5B sequential inference; ~4.2 GB VRAM peak). Only switch to `--gpu L4` when explicitly requested for larger models, native `bfloat16`, or high-concurrency batching.
6. **Remote workspace layout**: Default VM-local workspace root is `/content/audio_toolchain_work` (override with `--root` / `WORK_ROOT`). Model weights are downloaded from HuggingFace directly to the VM's local cache.

## 2. End-to-End Workflows (`colab ssh`)

Check local tooling if needed:
- Local CLI: `pip install -e ".[dev]"`
- Colab CLI: `uv tool install google-colab-cli` (or `pip install google-colab-cli`)

### A. Single ASR Job (Audio/Video/URL → Text)

```bash
# 0) Enforce single-session rule
colab sessions
# If any stale session exists:
# colab stop --all

# 1) Provision GPU session (default T4)
colab new -s atc-asr --gpu T4

# 2) Bootstrap FunASR environment on the VM (idempotent)
colab ssh -s atc-asr -- bash -s < scripts/setup_asr.sh

# 3) (Optional) Upload local audio and/or hotwords file
colab upload -s atc-asr ./ep001.mp3 /content/audio_toolchain_work/asr/inbox/ep001.mp3
# colab upload -s atc-asr ./hotwords.txt /content/audio_toolchain_work/hotwords/hotwords.txt

# 4) Run single-job ASR (supports URL, local audio, or .json/.yaml job file)
colab ssh -s atc-asr -- atc asr /content/audio_toolchain_work/asr/inbox/ep001.mp3 \
  --job-id ep001 \
  --title "第001期示例" \
  --speaker spk_0=主播 --speaker spk_1=嘉宾 \
  --srt \
  -o /content/audio_toolchain_work/asr/outputs/ep001

# 5) Download outputs to local machine
mkdir -p ./outputs/ep001
colab download -s atc-asr /content/audio_toolchain_work/asr/outputs/ep001/ep001.md ./outputs/ep001/ep001.md
colab download -s atc-asr /content/audio_toolchain_work/asr/outputs/ep001/ep001.json ./outputs/ep001/ep001.json
# If --srt was passed:
colab download -s atc-asr /content/audio_toolchain_work/asr/outputs/ep001/ep001.srt ./outputs/ep001/ep001.srt

# 6) Release GPU immediately
colab stop -s atc-asr
```

For URLs (direct audio, RSS feed, or `yt-dlp`-supported platforms), skip step 3 and pass the URL directly to `atc asr "<URL>"`.

For **batch queue** execution, upload multiple job files/audio files into `/content/audio_toolchain_work/asr/inbox/` and run:
```bash
colab ssh -s atc-asr -- atc run-asr --device cuda:0 --hub hf
```

### B. Single TTS Job (Script → Podcast Audio)

```bash
# 0) Validate script locally BEFORE allocating a GPU
atc validate-tts ./ep001_out.md --voices ./voices/voices.yaml

# 1) Enforce single-session rule and provision GPU session
colab sessions
# colab stop --all  # if any active session exists
colab new -s atc-tts --gpu T4

# 2) Bootstrap CosyVoice 3 environment and download weights (idempotent)
colab ssh -s atc-tts -- bash -s < scripts/setup_tts.sh

# 3) Upload script (and custom voices / BGM if not using the auto-seeded default_demo voice)
colab upload -s atc-tts ./ep001_out.md /content/audio_toolchain_work/tts/inbox/ep001_out.md
# colab upload -s atc-tts ./voices/voices.yaml /content/audio_toolchain_work/tts/voices/voices.yaml
# colab upload -s atc-tts ./voices/host_a.wav /content/audio_toolchain_work/tts/voices/host_a.wav

# 4) Run single-job TTS (relative prompt_audio resolves next to --voices first)
colab ssh -s atc-tts -- atc tts /content/audio_toolchain_work/tts/inbox/ep001_out.md \
  --voices /content/audio_toolchain_work/tts/voices/voices.yaml \
  -o /content/audio_toolchain_work/tts/outputs/ep001_out

# 5) Download outputs to local machine
mkdir -p ./outputs/ep001_out
colab download -s atc-tts /content/audio_toolchain_work/tts/outputs/ep001_out/ep001_out.mp3 ./outputs/ep001_out/ep001_out.mp3
colab download -s atc-tts /content/audio_toolchain_work/tts/outputs/ep001_out/ep001_out.script.json ./outputs/ep001_out/ep001_out.script.json

# 6) Release GPU immediately
colab stop -s atc-tts
```

For **batch queue** execution, upload multiple `.md`/`.yaml`/`.json` scripts into `/content/audio_toolchain_work/tts/inbox/` and run:
```bash
colab ssh -s atc-tts -- atc run-tts
```

### C. Syncing Unpushed Local Code Changes

By default, `scripts/setup_asr.sh` and `scripts/setup_tts.sh` run `git clone/pull` from `GIT_REPO_URL` (`GIT_BRANCH=main`). To test unpushed local changes without pushing to GitHub:

```bash
tar --exclude='.git' --exclude='__pycache__' --exclude='.pytest_cache' -czf /tmp/atc_local.tar.gz .
colab upload -s <name> /tmp/atc_local.tar.gz /content/atc_local.tar.gz
colab ssh -s <name> -- bash -lc 'rm -rf /content/audio_toolchain && mkdir -p /content/audio_toolchain && tar -xzf /content/atc_local.tar.gz -C /content/audio_toolchain'
colab ssh -s <name> -- env SKIP_GIT_SYNC=1 bash -s < scripts/setup_asr.sh   # or setup_tts.sh
```

## 3. Input Formats

### ASR Job (`asr/inbox/<job_id>.json`)
```json
{
  "job_id": "ep001",
  "source": "https://example.com/ep001.mp3",
  "title": "第001期",
  "language": "auto",
  "enable_diarization": true,
  "output_srt": false,
  "hotwords": ["FunASR", "CosyVoice 3"],
  "speaker_map": { "spk_0": "主播", "spk_1": "嘉宾" }
}
```
- `source`: local path/filename in `asr/inbox/`, direct audio URL, RSS feed URL (fetches latest `<enclosure>`), or platform URL handled by `yt-dlp`.

### TTS Markdown Script (`tts/inbox/<job_id>.md`)
```markdown
---
job_id: ep001_out
title: "第001期"
speaker_voices:
  主播: default_demo
  嘉宾: default_demo
post:
  output_format: mp3
  normalize_loudness: true
  target_lufs: -16.0
  intro_bgm: ""
  outro_bgm: ""
---

主播 [轻松热情]: 大家好，欢迎收听今天的节目！
嘉宾: 嗨，今天我们来聊聊这个话题。
[pause: 700]
主播: 我们马上开始。
```
- If `tts/voices/` has no audio files yet, `scripts/setup_tts.sh` automatically seeds `/content/CosyVoice/asset/zero_shot_prompt.wav` as `default_demo.wav` (`prompt_text`: `希望你以后能够做的比我还好呦。`).
- Inline `[instruct]` uses `inference_instruct2`; omitting it uses `inference_zero_shot` with `voices.yaml` `prompt_text`.

## 4. VM Workspace Layout

Default root on the Colab VM: `/content/audio_toolchain_work`

```text
audio_toolchain_work/
├── cache/
│   ├── modelscope/
│   ├── huggingface/
│   └── cosyvoice/Fun-CosyVoice3-0.5B/
├── asr/
│   ├── inbox/
│   ├── processing/
│   ├── done/
│   ├── failed/       # Contains *.error.txt on failure
│   └── outputs/<job_id>/<job_id>.{md,json,srt}
├── tts/
│   ├── voices/       # Reference WAVs + voices.yaml
│   ├── bgm/          # Optional intro/outro audio
│   ├── inbox/
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/<job_id>/<job_id>.{mp3,wav} + _segments_cache/
└── hotwords/hotwords.txt
```

## 5. Downstream Prompt Templates

- **Podcast Summary**: Use `prompts/podcast_summary.md` with `<job_id>.md`.
- **Podcast Script Generation**: Use `prompts/podcast_script_gen.md` to turn notes/articles into a valid `tts/inbox/*.md` dialogue script.

## 6. Troubleshooting

- **Auth errors (401 / 403) on `colab` commands**: Run `colab sessions` or `colab whoami` to inspect active credentials/scopes. For headless agent runs, prefer `--auth=adc` (after minting ADC with `openid`, `cloud-platform`, `userinfo.email`, and `colaboratory` scopes).
- **HTTP 429 on `colab ssh`**: A stale SSH connection is still open on the runtime. Reconnect with `colab ssh --force -s <name> -- ...`.
- **Job failures in batch mode**: Inspect `<WORK_ROOT>/{asr,tts}/failed/<job_id>.error.txt` and `<WORK_ROOT>/{asr,tts}/_last_run.json` rather than re-running blindly.
- **Verify outputs before stopping**: Always verify downloaded local output files exist and are non-empty before declaring completion, then run `colab stop -s <name>`.
