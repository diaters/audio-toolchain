"""Parsers for structured JSON/YAML and simple Markdown podcast dialogue scripts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from audio_toolchain.schemas import (
    AudioPostConfig,
    TTSScript,
    TTSSegment,
    load_structured_file,
)

# Matches: "主播: 你好" or "主播 [轻松, 热情]: 你好" or "Host A：Hello"
_DIALOGUE_LINE_RE = re.compile(
    r"^\s*(?:\*\*)?([^:\[：\n*]{1,32}?)(?:\*\*)?\s*(?:\[([^\]]+)\])?\s*[:：]\s*(.+?)\s*$"
)
# Matches: "[pause: 800]" or "[停顿: 800ms]" or "[pause 1200]"
_PAUSE_RE = re.compile(
    r"^\s*\[(?:pause|停顿)\s*[:：]?\s*(\d+)\s*(?:ms)?\]\s*$",
    re.IGNORECASE,
)


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    stripped = text.lstrip("\ufeff")
    if not stripped.startswith("---\n"):
        return {}, stripped
    end_idx = stripped.find("\n---", 4)
    if end_idx == -1:
        return {}, stripped
    fm_text = stripped[4:end_idx]
    body = stripped[end_idx + 4 :]
    if body.startswith("\n"):
        body = body[1:]
    meta = yaml.safe_load(fm_text) or {}
    if not isinstance(meta, dict):
        meta = {}
    return meta, body


def parse_markdown_script(text: str, *, default_id: str = "podcast") -> TTSScript:
    """Parse a Markdown podcast dialogue script into a TTSScript.

    Supported syntax:
    - Optional YAML frontmatter for `job_id`, `title`, `speaker_voices`, `post`, `metadata`.
    - `# Title` heading.
    - Dialogue lines: `主播: 内容` or `主播 [轻松自然]: 内容` (supports full-width `：`).
    - Pause markers: `[pause: 800]` or `[停顿: 800ms]`.
    - Multi-line continuation lines append to the previous speaker segment.
    """
    frontmatter, body = _split_frontmatter(text)
    post = AudioPostConfig.from_dict(frontmatter.get("post"))
    title = str(frontmatter.get("title") or "").strip()
    job_id = str(frontmatter.get("job_id") or default_id).strip()
    speaker_voices = {
        str(k): str(v) for k, v in (frontmatter.get("speaker_voices") or {}).items()
    }
    metadata = dict(frontmatter.get("metadata") or {})

    segments: list[TTSSegment] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("<!--"):
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if not title and heading:
                title = heading
            continue

        pause_match = _PAUSE_RE.match(line)
        if pause_match:
            if segments:
                segments[-1].pause_after_ms = int(pause_match.group(1))
            continue

        dlg_match = _DIALOGUE_LINE_RE.match(line)
        if dlg_match:
            speaker = dlg_match.group(1).strip()
            instruct = (dlg_match.group(2) or "").strip()
            utterance = dlg_match.group(3).strip()
            if segments and segments[-1].speaker != speaker:
                if segments[-1].pause_after_ms == post.default_pause_ms:
                    segments[-1].pause_after_ms = post.speaker_change_pause_ms
            segments.append(
                TTSSegment(
                    text=utterance,
                    speaker=speaker,
                    voice=speaker_voices.get(speaker, ""),
                    instruct=instruct,
                    speed=1.0,
                    pause_after_ms=post.default_pause_ms,
                )
            )
            continue

        # Continuation line for previous segment
        if segments:
            segments[-1].text = f"{segments[-1].text} {line}".strip()
        else:
            segments.append(
                TTSSegment(
                    text=line,
                    speaker=str(frontmatter.get("default_speaker") or "narrator"),
                    voice=str(frontmatter.get("default_voice") or ""),
                    pause_after_ms=post.default_pause_ms,
                )
            )

    if not segments:
        raise ValueError(f"No dialogue segments found in Markdown script '{job_id}'.")

    return TTSScript(
        job_id=job_id,
        title=title or job_id,
        segments=segments,
        speaker_voices=speaker_voices,
        post=post,
        metadata=metadata,
    )


def parse_structured_script(data: dict[str, Any], *, default_id: str = "podcast") -> TTSScript:
    """Parse a JSON/YAML dictionary into a TTSScript."""
    post = AudioPostConfig.from_dict(data.get("post"))
    job_id = str(data.get("job_id") or default_id).strip()
    title = str(data.get("title") or job_id).strip()
    speaker_voices = {str(k): str(v) for k, v in (data.get("speaker_voices") or {}).items()}
    raw_segments = data.get("segments") or []
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError(f"TTSScript '{job_id}' must contain a non-empty 'segments' list.")

    segments: list[TTSSegment] = []
    for idx, item in enumerate(raw_segments):
        if not isinstance(item, dict):
            raise ValueError(f"Segment #{idx + 1} must be a mapping.")
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        speaker = str(item.get("speaker") or data.get("default_speaker") or "narrator").strip()
        next_speaker = (
            str(raw_segments[idx + 1].get("speaker") or speaker).strip()
            if idx + 1 < len(raw_segments) and isinstance(raw_segments[idx + 1], dict)
            else speaker
        )
        default_pause = (
            post.speaker_change_pause_ms if next_speaker != speaker else post.default_pause_ms
        )
        pause_after = int(item.get("pause_after_ms", default_pause))
        segments.append(
            TTSSegment(
                text=text,
                speaker=speaker,
                voice=str(item.get("voice") or speaker_voices.get(speaker) or "").strip(),
                instruct=str(item.get("instruct") or "").strip(),
                speed=float(item.get("speed", 1.0)),
                pause_after_ms=pause_after,
            )
        )

    if not segments:
        raise ValueError(f"TTSScript '{job_id}' has no non-empty text segments.")

    return TTSScript(
        job_id=job_id,
        title=title,
        segments=segments,
        speaker_voices=speaker_voices,
        post=post,
        metadata=dict(data.get("metadata") or {}),
    )


def parse_tts_script(path: Path) -> TTSScript:
    """Load a TTS podcast script from `.md`, `.markdown`, `.json`, `.yaml`, or `.yml`."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown_script(path.read_text(encoding="utf-8"), default_id=path.stem)
    if suffix in {".json", ".yaml", ".yml"}:
        data = load_structured_file(path)
        return parse_structured_script(data, default_id=path.stem)
    raise ValueError(f"Unsupported TTS script file format: {path}")
