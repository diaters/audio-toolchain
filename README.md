# 音频工具链（Colab SSH + FunASR + CosyVoice 3）

基于 **Local-first 架构 + 官方 `google-colab-cli`（`colab ssh`）** 的播客音频工具链，彻底摆脱 Colab Notebook 与 Google Drive 挂载，适合 Agent 全自动无人值守调用：

- **音频 → 文字（FunASR）**：支持本地音视频、任务 JSON 与播客/视频 URL（小宇宙 / RSS / YouTube / 直链），开启 **CAM++ 说话人分离 + 标点恢复 + 句级时间戳 + 热词表**，输出结构化 `JSON` 与适合 LLM 总结的 `Markdown` 文稿（可选 `SRT`）。
- **文字 → 音频（CosyVoice 3）**：支持结构化 `JSON/YAML` 与简易 `Markdown` 对话稿（`主播 [轻松热情]: ...` + `[pause: 700]`），基于参考音频库做零样本音色克隆、多人对话编排与按段 `instruct` 控制；内置分段缓存断点续传、`-16 LUFS` 响度归一化与可选片头/片尾 BGM 拼接。

## 目录结构

```text
.
├── configs/                  # 配置与任务示例（hotwords / voices / ASR JSON / TTS YAML & MD）
├── scripts/
│   ├── setup_asr.sh          # Colab VM 幂等安装脚本（FunASR）
│   └── setup_tts.sh          # Colab VM 幂等安装脚本（CosyVoice 3 + 精简依赖 + 模型校验下载）
├── prompts/                  # 下游播客总结 & 对话稿生成参考 Prompt 模板
├── src/audio_toolchain/      # 核心 Python 包与 `atc` CLI
└── tests/                    # 单元测试
```

## VM 本地工作目录规范

默认根目录：`/content/audio_toolchain_work`（可通过 `--root` 或 `WORK_ROOT` 覆盖）

```text
/content/audio_toolchain_work/
├── cache/                    # ModelScope / HuggingFace / CosyVoice 权重缓存（按会话拉取）
├── asr/
│   ├── inbox/                # 批量队列：放入音频/视频或任务 JSON
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/              # <job_id>/<job_id>.md / .json / 可选 .srt
├── tts/
│   ├── voices/               # 参考音频与 voices.yaml
│   ├── bgm/                  # 可选片头/片尾 BGM
│   ├── inbox/                # 批量队列：放入 .md / .yaml / .json 播客稿
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/              # <job_id>/<job_id>.mp3 / .wav 与 _segments_cache
└── hotwords/hotwords.txt     # FunASR 专有名词热词表
```

## 安装

```bash
# 本地轻量 CLI 与测试依赖（不要在本地安装 GPU/模型依赖）
pip install -e ".[dev]"

# 安装官方 Google Colab CLI
uv tool install google-colab-cli
```

## 单会话安全约束

- 任意时刻**最多只允许打开 1 个活跃 Colab session**（防止被判定为滥用）。
- 创建新会话前先检查 `colab sessions` 并停止旧会话；任务完成并拉回产物后**立即执行 `colab stop -s <name>`**。
- ASR（`atc-asr`）与 TTS（`atc-tts`）分别在独立会话运行，避免依赖冲突。

## 常用工作流（Colab SSH）

### 1. 本地预校验与任务创建

```bash
# 校验 TTS 播客文稿格式与音色映射（申请 GPU 前必做）
atc validate-tts configs/tts_script.example.md --voices configs/voices.example.yaml

# （可选）初始化本地或远端队列目录、创建 ASR 任务 JSON
atc --root ./work init
atc --root ./work new-asr \
  --job-id ep001 \
  --source "https://example.com/podcast/ep001.mp3" \
  --title "第001期示例" \
  --speaker spk_0=主播 --speaker spk_1=嘉宾 \
  --srt
```

### 2. 远端 ASR 单任务转写

```bash
colab sessions
colab new -s atc-asr --gpu L4
colab ssh -s atc-asr -- bash -s < scripts/setup_asr.sh
colab upload -s atc-asr ./ep001.mp3 /content/audio_toolchain_work/asr/inbox/ep001.mp3
colab ssh -s atc-asr -- atc asr /content/audio_toolchain_work/asr/inbox/ep001.mp3 \
  --job-id ep001 --srt -o /content/audio_toolchain_work/asr/outputs/ep001
colab download -s atc-asr /content/audio_toolchain_work/asr/outputs/ep001/ep001.md ./ep001.md
colab stop -s atc-asr
```

批量队列模式：`colab ssh -s atc-asr -- atc run-asr --device cuda:0 --hub hf`。

### 3. 远端 TTS 单任务合成

```bash
colab sessions
colab new -s atc-tts --gpu L4
colab ssh -s atc-tts -- bash -s < scripts/setup_tts.sh
colab upload -s atc-tts ./ep001_out.md /content/audio_toolchain_work/tts/inbox/ep001_out.md
colab ssh -s atc-tts -- atc tts /content/audio_toolchain_work/tts/inbox/ep001_out.md \
  -o /content/audio_toolchain_work/tts/outputs/ep001_out
colab download -s atc-tts /content/audio_toolchain_work/tts/outputs/ep001_out/ep001_out.mp3 ./ep001_out.mp3
colab stop -s atc-tts
```

批量队列模式：`colab ssh -s atc-tts -- atc run-tts`。

完整的 Agent 执行规范、未推送本地改动同步方式与排错指引见 [SKILL.md](./SKILL.md)。

## 下游衔接

- `prompts/podcast_summary.md`：把 `<job_id>.md` 喂给任意 LLM/Agent 生成带时间轴的播客总结。
- `prompts/podcast_script_gen.md`：把文章/笔记/总结改写为可直接用于 `atc tts` / `tts/inbox/` 的双人播客 Markdown 对话稿。
