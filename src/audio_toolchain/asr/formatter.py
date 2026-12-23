"""Formatters for converting FunASR outputs to JSON, LLM-friendly Markdown, and SRT."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TranscriptSegment:
    """Single diarized transcript utterance."""

    index: int
    speaker: str
    start_ms: int
    end_ms: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TranscriptDocument:
    """Normalized transcription output shared across Markdown, JSON, and SRT writers."""

    job_id: str
    title: str
    source: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    language: str = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        if not self.segments:
            return 0
        return max(s.end_ms for s in self.segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "title": self.title,
            "source": self.source,
            "language": self.language,
            "duration_ms": self.duration_ms,
            "full_text": self.full_text,
            "segments": [s.to_dict() for s in self.segments],
            "metadata": self.metadata,
        }


def format_timestamp_ms(ms: int, srt: bool = False) -> str:
    """Format milliseconds as HH:MM:SS or HH:MM:SS,mmm (for SRT)."""
    ms = max(0, int(ms))
    total_seconds, millis = divmod(ms, 1000)
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if srt:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _speaker_label(raw_spk: Any, speaker_map: dict[str, str] | None = None) -> str:
    if raw_spk is None or raw_spk == "":
        key = "spk_0"
    elif isinstance(raw_spk, int):
        key = f"spk_{raw_spk}"
    else:
        s = str(raw_spk).strip()
        key = s if s.startswith("spk_") else f"spk_{s}"
    if speaker_map and key in speaker_map:
        return speaker_map[key]
    if speaker_map and str(raw_spk) in speaker_map:
        return speaker_map[str(raw_spk)]
    return f"SPEAKER {key.replace('spk_', '')}"


def _merge_adjacent_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Merge consecutive utterances by the same speaker for cleaner podcast transcripts."""
    if not segments:
        return []
    merged: list[TranscriptSegment] = [
        TranscriptSegment(
            index=1,
            speaker=segments[0].speaker,
            start_ms=segments[0].start_ms,
            end_ms=segments[0].end_ms,
            text=segments[0].text,
        )
    ]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.speaker == prev.speaker and (seg.start_ms - prev.end_ms) <= 1500:
            prev.end_ms = max(prev.end_ms, seg.end_ms)
            prev.text = f"{prev.text} {seg.text}".strip()
        else:
            merged.append(
                TranscriptSegment(
                    index=len(merged) + 1,
                    speaker=seg.speaker,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    text=seg.text,
                )
            )
    return merged


def parse_funasr_result(
    raw_result: list[dict[str, Any]] | dict[str, Any],
    *,
    job_id: str,
    title: str = "",
    source: str = "",
    language: str = "auto",
    speaker_map: dict[str, str] | None = None,
    merge_same_speaker: bool = True,
    metadata: dict[str, Any] | None = None,
) -> TranscriptDocument:
    """Parse raw FunASR AutoModel output into a normalized TranscriptDocument."""
    items = [raw_result] if isinstance(raw_result, dict) else list(raw_result or [])
    segments: list[TranscriptSegment] = []
    full_texts: list[str] = []

    for item in items:
        text = str(item.get("text") or "").strip()
        if text:
            full_texts.append(text)
        sentence_info = item.get("sentence_info") or []
        for s in sentence_info:
            seg_text = str(s.get("text") or "").strip()
            if not seg_text:
                continue
            start_ms = int(s.get("start", 0))
            end_ms = int(s.get("end", start_ms))
            speaker = _speaker_label(s.get("spk"), speaker_map)
            segments.append(
                TranscriptSegment(
                    index=len(segments) + 1,
                    speaker=speaker,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=seg_text,
                )
            )

    if not segments and full_texts:
        segments.append(
            TranscriptSegment(
                index=1,
                speaker=_speaker_label(0, speaker_map),
                start_ms=0,
                end_ms=0,
                text="\n".join(full_texts),
            )
        )

    if merge_same_speaker:
        segments = _merge_adjacent_segments(segments)

    return TranscriptDocument(
        job_id=job_id,
        title=title or job_id,
        source=source,
        segments=segments,
        full_text="\n".join(full_texts).strip() or "\n".join(s.text for s in segments),
        language=language,
        metadata=dict(metadata or {}),
    )


def format_markdown(doc: TranscriptDocument) -> str:
    """Render TranscriptDocument as clean Markdown tailored for LLM podcast summarization."""
    speakers = sorted({s.speaker for s in doc.segments})
    lines = [
        f"# {doc.title}",
        "",
        f"- **Job ID**: `{doc.job_id}`",
        f"- **Source**: {doc.source or 'N/A'}",
        f"- **Duration**: {format_timestamp_ms(doc.duration_ms)}",
        f"- **Speakers**: {', '.join(speakers) if speakers else 'N/A'}",
        "",
        "## Transcript",
        "",
    ]
    for seg in doc.segments:
        ts = format_timestamp_ms(seg.start_ms)
        lines.append(f"**[{ts}] {seg.speaker}:** {seg.text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def format_srt(doc: TranscriptDocument) -> str:
    """Render TranscriptDocument as SRT subtitles."""
    blocks: list[str] = []
    for idx, seg in enumerate(doc.segments, start=1):
        start = format_timestamp_ms(seg.start_ms, srt=True)
        end = format_timestamp_ms(max(seg.end_ms, seg.start_ms + 500), srt=True)
        blocks.append(f"{idx}\n{start} --> {end}\n[{seg.speaker}] {seg.text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
