---
name: audio-toolchain
description: Use this skill when transcribing podcast/video audio to text with FunASR (speaker diarization, timestamps, punctuation, hotwords) or synthesizing single/multi-speaker podcasts from scripts with CosyVoice 3 using Google Colab Pro (L4) and Google Drive as a shared queue. Covers local CLI (`atc`) job creation, script validation, Drive workspace layout, Colab execution links, and downstream podcast summary/script generation.
---

# Audio Toolchain (FunASR + CosyVoice 3 on Colab Pro)

A hybrid local-CLI + Google Colab Pro (L4 24GB) toolchain for podcast workflows:
- **Audio → Text (FunASR)**: `paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++` speaker diarization + hotwords.
- **Text → Audio (CosyVoice 3)**: `Fun-CosyVoice3-0.5B-2512` zero-shot voice cloning, per-segment `instruct` control, segment cache/resume, `-16 LUFS` loudness normalization, optional intro/outro BGM.

Repo: `https://github.com/diaters/audio-toolchain`

## 1. Shared Google Drive Layout

Default root in Colab: `/content/drive/MyDrive/audio_toolchain`

```text
audio_toolchain/
├── cache/
│   ├── modelscope/
│   ├── huggingface/
│   └── cosyvoice/Fun-CosyVoice3-0.5B/
├── asr/
│   ├── inbox/        # Put local audio/video or *.json/*.yaml ASR jobs
│   ├── processing/
│   ├── done/
│   ├── failed/       # Contains *.error.txt on failure
│   └── outputs/<job_id>/<job_id>.{md,json,srt}
├── tts/
│   ├── voices/       # Reference WAVs + voices.yaml
│   ├── bgm/          # Optional intro/outro audio
│   ├── inbox/        # Put *.md, *.yaml, or *.json scripts
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/<job_id>/<job_id>.{mp3,wav} + _segments_cache/
└── hotwords/hotwords.txt
```

## 2. Fast CLI Commands (`atc`)

Install locally if not available: `pip install -e ".[dev]"`

```bash
# 1) Initialize workspace (local staging or mounted Drive)
atc --root <ROOT> init

# 2) Enqueue an ASR job (local filename in asr/inbox OR URL: direct/RSS/yt-dlp)
atc --root <ROOT> new-asr \
  --job-id <JOB_ID> \
  --source "<URL_OR_FILENAME>" \
  --title "<TITLE>" \
  --speaker spk_0=主播 --speaker spk_1=嘉宾 \
  --hotword "专有名词" \
  --srt

# 3) Validate a TTS script before uploading/running on Colab
atc validate-tts <SCRIPT_PATH> --voices <ROOT>/tts/voices/voices.yaml

# 4) Execute queues — COLAB ONLY (do NOT run these on the local machine)
# Run via the Colab Pro notebooks listed in Section 4.
atc --root <ROOT> run-asr --device cuda:0
atc --root <ROOT> run-tts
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
- If `tts/voices/` has no audio files yet, the Colab TTS notebook automatically seeds `/content/CosyVoice/asset/zero_shot_prompt.wav` as `default_demo.wav` (`prompt_text`: `希望你以后能够做的比我还好呦。`).
- Inline `[instruct]` uses `inference_instruct2`; omitting it uses `inference_zero_shot` with `voices.yaml` `prompt_text`.

## 4. Colab Pro Notebooks (L4 24GB)

- **FunASR (ASR)**: https://colab.research.google.com/github/diaters/audio-toolchain/blob/main/notebooks/asr_funasr.ipynb
- **CosyVoice 3 (TTS)**: https://colab.research.google.com/github/diaters/audio-toolchain/blob/main/notebooks/tts_cosyvoice3.ipynb

Set `AUTO_DISCONNECT = True` in cell 1 for unattended batch runs so Colab Pro compute units are released automatically after finishing.

## 5. Downstream Prompt Templates

- **Podcast Summary**: Use `prompts/podcast_summary.md` with `asr/outputs/<job_id>/<job_id>.md`.
- **Podcast Script Generation**: Use `prompts/podcast_script_gen.md` to turn notes/articles into a valid `tts/inbox/*.md` dialogue script.

## 6. Agent Guidelines

- **Colab-only inference (hard rule)**: Do **NOT** install GPU/model dependencies (`funasr`, `CosyVoice`, `torch`, `modelscope`) locally, and do **NOT** run `atc run-asr` or `atc run-tts` on the local machine. All transcription and speech synthesis must execute inside the corresponding Google Colab Pro (L4) notebook.
- **Local agent scope**: Only run lightweight local commands (`atc init`, `atc new-asr`, `atc validate-tts`), prepare/upload files into Google Drive `inbox/`, and read finished artifacts from `outputs/`.
- Never combine FunASR and CosyVoice 3 into one Colab runtime; keep them in their separate notebooks to avoid dependency conflicts.
- Always run `atc validate-tts` locally before asking the user to spend Colab compute units on a TTS script.
- On job failure, inspect `<ROOT>/{asr,tts}/failed/<job_id>.error.txt` rather than re-running blindly.
- Verify output files exist under `<ROOT>/{asr,tts}/outputs/<job_id>/` before declaring completion.
