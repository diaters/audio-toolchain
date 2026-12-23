"""Local and Colab VM workspace directory specification and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_WORK_ROOT = Path("/content/audio_toolchain_work")
# Backwards-compatible alias for older scripts/imports.
DEFAULT_DRIVE_ROOT = DEFAULT_WORK_ROOT


@dataclass(frozen=True)
class WorkspacePaths:
    """Canonical directory layout shared between local CLI and Colab VM sessions."""

    root: Path

    # Persistent model caches
    cache: Path
    cache_modelscope: Path
    cache_huggingface: Path
    cache_cosyvoice: Path

    # ASR (FunASR)
    asr_inbox: Path
    asr_processing: Path
    asr_done: Path
    asr_failed: Path
    asr_outputs: Path

    # TTS (CosyVoice 3)
    tts_voices: Path
    tts_bgm: Path
    tts_inbox: Path
    tts_processing: Path
    tts_done: Path
    tts_failed: Path
    tts_outputs: Path
    tts_segments_cache: Path

    # Shared hotwords
    hotwords: Path

    @classmethod
    def from_root(cls, root: str | Path = DEFAULT_WORK_ROOT) -> "WorkspacePaths":
        base = Path(root).expanduser().resolve()
        return cls(
            root=base,
            cache=base / "cache",
            cache_modelscope=base / "cache" / "modelscope",
            cache_huggingface=base / "cache" / "huggingface",
            cache_cosyvoice=base / "cache" / "cosyvoice",
            asr_inbox=base / "asr" / "inbox",
            asr_processing=base / "asr" / "processing",
            asr_done=base / "asr" / "done",
            asr_failed=base / "asr" / "failed",
            asr_outputs=base / "asr" / "outputs",
            tts_voices=base / "tts" / "voices",
            tts_bgm=base / "tts" / "bgm",
            tts_inbox=base / "tts" / "inbox",
            tts_processing=base / "tts" / "processing",
            tts_done=base / "tts" / "done",
            tts_failed=base / "tts" / "failed",
            tts_outputs=base / "tts" / "outputs",
            tts_segments_cache=base / "tts" / "outputs" / "_segments_cache",
            hotwords=base / "hotwords",
        )

    def all_dirs(self) -> list[Path]:
        return [
            self.root,
            self.cache,
            self.cache_modelscope,
            self.cache_huggingface,
            self.cache_cosyvoice,
            self.asr_inbox,
            self.asr_processing,
            self.asr_done,
            self.asr_failed,
            self.asr_outputs,
            self.tts_voices,
            self.tts_bgm,
            self.tts_inbox,
            self.tts_processing,
            self.tts_done,
            self.tts_failed,
            self.tts_outputs,
            self.tts_segments_cache,
            self.hotwords,
        ]

    def ensure_dirs(self) -> "WorkspacePaths":
        for d in self.all_dirs():
            d.mkdir(parents=True, exist_ok=True)
        return self

    def voices_manifest(self) -> Path:
        return self.tts_voices / "voices.yaml"

    def default_hotwords_file(self) -> Path:
        return self.hotwords / "hotwords.txt"
