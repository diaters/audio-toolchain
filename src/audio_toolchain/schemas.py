"""Data schemas and loaders for ASR jobs, TTS scripts, and voice registry."""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".mp4",
    ".flac",
    ".ogg",
    ".aac",
    ".webm",
    ".mkv",
}


def load_structured_file(path: Path) -> dict[str, Any]:
    """Load a JSON or YAML mapping file."""
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported structured file format: {path}")
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping object in {path}, got {type(data).__name__}")
    return data


def dump_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class ASRJob:
    """Represents a single FunASR transcription task."""

    job_id: str
    source: str  # Local filename/path relative to inbox, OR HTTP(S) URL
    title: str = ""
    language: str = "auto"
    enable_diarization: bool = True
    output_srt: bool = False
    hotwords: list[str] = field(default_factory=list)
    speaker_map: dict[str, str] = field(default_factory=dict)  # e.g. {"spk_0": "主播"}
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_url(self) -> bool:
        return self.source.startswith(("http://", "https://"))

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_id: str = "asr_job") -> "ASRJob":
        source = str(data.get("source") or data.get("url") or data.get("file") or "").strip()
        if not source:
            raise ValueError("ASRJob requires 'source' (or 'url' / 'file').")
        return cls(
            job_id=str(data.get("job_id") or default_id).strip(),
            source=source,
            title=str(data.get("title") or "").strip(),
            language=str(data.get("language") or "auto").strip(),
            enable_diarization=bool(data.get("enable_diarization", True)),
            output_srt=bool(data.get("output_srt", False)),
            hotwords=[str(x).strip() for x in data.get("hotwords", []) if str(x).strip()],
            speaker_map={str(k): str(v) for k, v in (data.get("speaker_map") or {}).items()},
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def from_file(cls, path: Path) -> "ASRJob":
        if path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS:
            return cls(job_id=path.stem, source=str(path), title=path.stem)
        data = load_structured_file(path)
        return cls.from_dict(data, default_id=path.stem)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VoiceProfile:
    """Zero-shot reference voice definition stored in voices.yaml."""

    voice_id: str
    prompt_audio: str  # Relative to tts/voices/ or absolute path
    prompt_text: str = ""
    description: str = ""
    default_instruct: str = ""
    default_speed: float = 1.0

    @classmethod
    def from_dict(cls, voice_id: str, data: dict[str, Any]) -> "VoiceProfile":
        prompt_audio = str(data.get("prompt_audio") or "").strip()
        if not prompt_audio:
            raise ValueError(f"Voice '{voice_id}' is missing 'prompt_audio'.")
        return cls(
            voice_id=voice_id,
            prompt_audio=prompt_audio,
            prompt_text=str(data.get("prompt_text") or "").strip(),
            description=str(data.get("description") or "").strip(),
            default_instruct=str(data.get("default_instruct") or "").strip(),
            default_speed=float(data.get("default_speed", 1.0)),
        )


@dataclass
class VoiceRegistry:
    """Collection of speaker voice profiles loaded from voices.yaml."""

    voices: dict[str, VoiceProfile] = field(default_factory=dict)
    default_voice: str = ""

    @classmethod
    def from_file(cls, path: Path) -> "VoiceRegistry":
        if not path.exists():
            return cls()
        data = load_structured_file(path)
        raw_voices = data.get("voices") or {}
        if not isinstance(raw_voices, dict):
            raise ValueError("'voices' in voices.yaml must be a mapping.")
        voices = {
            str(vid): VoiceProfile.from_dict(str(vid), cfg)
            for vid, cfg in raw_voices.items()
        }
        return cls(
            voices=voices,
            default_voice=str(data.get("default_voice") or (next(iter(voices)) if voices else "")),
        )

    def resolve(self, speaker_or_voice: str, *, strict: bool = False) -> VoiceProfile:
        if speaker_or_voice in self.voices:
            return self.voices[speaker_or_voice]
        if strict:
            raise KeyError(
                f"Voice '{speaker_or_voice}' not found in registry (strict mode). "
                f"Available voices: {sorted(self.voices.keys())}"
            )
        if self.default_voice and self.default_voice in self.voices:
            warnings.warn(
                f"Voice '{speaker_or_voice}' not found in voices.yaml; "
                f"falling back to default_voice '{self.default_voice}'. "
                f"Available voices: {sorted(self.voices.keys())}",
                UserWarning,
                stacklevel=2,
            )
            return self.voices[self.default_voice]
        raise KeyError(
            f"Voice '{speaker_or_voice}' not found in registry. "
            f"Available voices: {sorted(self.voices.keys())}"
        )


@dataclass
class TTSSegment:
    """Single utterance synthesized by CosyVoice 3."""

    text: str
    speaker: str
    voice: str = ""
    instruct: str = ""
    speed: float = 1.0
    pause_after_ms: int = 350

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AudioPostConfig:
    """Post-processing settings for stitched podcast audio."""

    output_format: str = "mp3"  # mp3 or wav
    sample_rate: int = 24000
    target_lufs: float = -16.0
    normalize_loudness: bool = True
    intro_bgm: str = ""
    outro_bgm: str = ""
    bgm_gain_db: float = -12.0
    default_pause_ms: int = 350
    speaker_change_pause_ms: int = 550

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AudioPostConfig":
        d = data or {}
        fmt = str(d.get("output_format") or "mp3").lower().lstrip(".")
        if fmt not in {"mp3", "wav"}:
            raise ValueError(f"Unsupported output_format: {fmt}")
        return cls(
            output_format=fmt,
            sample_rate=int(d.get("sample_rate", 24000)),
            target_lufs=float(d.get("target_lufs", -16.0)),
            normalize_loudness=bool(d.get("normalize_loudness", True)),
            intro_bgm=str(d.get("intro_bgm") or "").strip(),
            outro_bgm=str(d.get("outro_bgm") or "").strip(),
            bgm_gain_db=float(d.get("bgm_gain_db", -12.0)),
            default_pause_ms=int(d.get("default_pause_ms", 350)),
            speaker_change_pause_ms=int(d.get("speaker_change_pause_ms", 550)),
        )


@dataclass
class TTSScript:
    """Structured podcast script ready for CosyVoice 3 batch synthesis."""

    job_id: str
    title: str
    segments: list[TTSSegment]
    speaker_voices: dict[str, str] = field(default_factory=dict)
    post: AudioPostConfig = field(default_factory=AudioPostConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolve_voice_id(self, segment: TTSSegment) -> str:
        return segment.voice or self.speaker_voices.get(segment.speaker) or segment.speaker

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "title": self.title,
            "speaker_voices": self.speaker_voices,
            "post": asdict(self.post),
            "segments": [s.to_dict() for s in self.segments],
            "metadata": self.metadata,
        }
