# 音频工具链（Colab Pro + FunASR + CosyVoice 3）

基于 **Google Colab Pro（默认 L4 24GB）** + **Google Drive 持久化队列与缓存** 的播客音频工具链：

- **音频 → 文字（FunASR）**：支持本地音视频与播客/视频 URL（小宇宙 / RSS / YouTube / 直链），开启 **CAM++ 说话人分离 + 标点恢复 + 句级时间戳 + 热词表**，输出结构化 `JSON` 与适合 LLM 总结的 `Markdown` 文稿（可选 `SRT`）。
- **文字 → 音频（CosyVoice 3）**：支持结构化 `JSON/YAML` 与简易 `Markdown` 对话稿（`主播 [轻松热情]: ...` + `[pause: 700]`），基于 Drive 参考音频库做零样本音色克隆、多人对话编排与按段 `instruct` 控制；内置分段缓存断点续传、`-16 LUFS` 响度归一化与可选片头/片尾 BGM 拼接。

## 目录结构

```text
.
├── configs/                  # 配置与任务示例（hotwords / voices / ASR JSON / TTS YAML & MD）
├── notebooks/
│   ├── asr_funasr.ipynb      # Colab FunASR 独立工作台
│   └── tts_cosyvoice3.ipynb  # Colab CosyVoice 3 独立工作台
├── prompts/                  # 下游播客总结 & 对话稿生成参考 Prompt 模板
├── src/audio_toolchain/      # 核心 Python 包与 `atc` CLI
└── tests/                    # 单元测试
```

## Google Drive 共享目录规范

```text
MyDrive/audio_toolchain/
├── cache/                    # ModelScope / HuggingFace / CosyVoice 权重缓存
├── asr/
│   ├── inbox/                # 放入音频/视频或任务 JSON
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/              # <job_id>/<job_id>.md / .json / 可选 .srt
├── tts/
│   ├── voices/               # 参考音频与 voices.yaml
│   ├── bgm/                  # 可选片头/片尾 BGM
│   ├── inbox/                # 放入 .md / .yaml / .json 播客稿
│   ├── processing/
│   ├── done/
│   ├── failed/
│   └── outputs/              # <job_id>/<job_id>.mp3 / .wav 与 _segments_cache
└── hotwords/hotwords.txt     # FunASR 专有名词热词表
```

## 本地安装与常用命令

```bash
pip install -e ".[dev]"

# 初始化工作目录（本地测试或 Drive 挂载盘）
atc --root ./work init

# 创建一个 URL 转写任务
atc --root ./work new-asr \
  --job-id ep001 \
  --source "https://example.com/podcast/ep001.mp3" \
  --title "第001期示例" \
  --speaker spk_0=主播 --speaker spk_1=嘉宾 \
  --srt

# 校验 TTS 播客文稿格式与音色映射
atc validate-tts configs/tts_script.example.md --voices configs/voices.example.yaml
```

## Colab Pro 使用流程

1. 将本仓库推送到 GitHub（或上传到 Google Drive 的 `audio_toolchain_repo` 作为回退）。
2. 在 Colab 中打开对应 Notebook：
   - 转写任务：`notebooks/asr_funasr.ipynb`
   - 合成任务：`notebooks/tts_cosyvoice3.ipynb`
3. 选择 GPU 运行时（默认推荐 **L4**），填入 `GIT_REPO_URL` 后依次执行即可。
4. 批处理跑完后可勾选 `AUTO_DISCONNECT=True`，自动释放运行时节省 200 CU/月 的计算单元。

## 下游衔接

- `prompts/podcast_summary.md`：把 `asr/outputs/<job_id>/<job_id>.md` 喂给任意 LLM/Agent 生成带时间轴的播客总结。
- `prompts/podcast_script_gen.md`：把文章/笔记/总结改写为可直接丢进 `tts/inbox/` 的双人播客 Markdown 对话稿。
