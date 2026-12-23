"""Audio post-processing via ffmpeg: stitching, pauses, BGM intro/outro, and -16 LUFS."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from audio_toolchain.schemas import AudioPostConfig


def _require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for audio post-processing but was not found.")
    return ffmpeg


def _run_ffmpeg(args: list[str]) -> None:
    ffmpeg = _require_ffmpeg()
    try:
        subprocess.run(
            [ffmpeg, "-y", *args],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        stderr_text = ""
        if exc.stderr:
            raw = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, (bytes, bytearray))
                else str(exc.stderr)
            )
            tail = "\n".join(raw.splitlines()[-20:])
            stderr_text = f"\nffmpeg stderr:\n{tail}" if tail else ""
        raise RuntimeError(
            f"ffmpeg failed with exit code {exc.returncode} (args: {' '.join(args[:8])}...){stderr_text}"
        ) from exc


def normalize_clip(src: Path, dest: Path, *, sample_rate: int, gain_db: float = 0.0) -> Path:
    """Resample clip to mono PCM WAV with optional gain adjustment."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    af = f"volume={gain_db}dB" if gain_db != 0.0 else "anull"
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-af",
            af,
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
    )
    return dest


def generate_silence(dest: Path, duration_ms: int, *, sample_rate: int) -> Path:
    """Create a silent mono WAV clip of the given duration."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    seconds = max(0.0, duration_ms / 1000.0)
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sample_rate}:cl=mono",
            "-t",
            f"{seconds:.3f}",
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
    )
    return dest


def stitch_podcast_audio(
    segment_wavs: list[Path],
    pauses_ms: list[int],
    output_path: Path,
    post: AudioPostConfig,
    *,
    bgm_dir: Path | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Concatenate synthesized segments with pauses, optional BGM, and loudness normalization."""
    if not segment_wavs:
        raise ValueError("No segment audio files provided for stitching.")

    tmp = work_dir or (output_path.parent / "_post_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    concat_items: list[Path] = []

    def _resolve_bgm(name: str) -> Path | None:
        if not name:
            return None
        p = Path(name)
        if not p.is_absolute() and bgm_dir is not None:
            p = bgm_dir / name
        return p if p.exists() else None

    intro = _resolve_bgm(post.intro_bgm)
    if intro is not None:
        intro_wav = tmp / "intro_bgm.wav"
        normalize_clip(intro, intro_wav, sample_rate=post.sample_rate, gain_db=post.bgm_gain_db)
        concat_items.append(intro_wav)
        intro_gap = tmp / "intro_gap.wav"
        generate_silence(intro_gap, 400, sample_rate=post.sample_rate)
        concat_items.append(intro_gap)

    for idx, seg_wav in enumerate(segment_wavs):
        norm_seg = tmp / f"seg_{idx:04d}.wav"
        normalize_clip(seg_wav, norm_seg, sample_rate=post.sample_rate)
        concat_items.append(norm_seg)
        pause = pauses_ms[idx] if idx < len(pauses_ms) else post.default_pause_ms
        if pause > 0 and idx < len(segment_wavs) - 1:
            sil = tmp / f"pause_{idx:04d}.wav"
            generate_silence(sil, pause, sample_rate=post.sample_rate)
            concat_items.append(sil)

    outro = _resolve_bgm(post.outro_bgm)
    if outro is not None:
        outro_gap = tmp / "outro_gap.wav"
        generate_silence(outro_gap, 400, sample_rate=post.sample_rate)
        concat_items.append(outro_gap)
        outro_wav = tmp / "outro_bgm.wav"
        normalize_clip(outro, outro_wav, sample_rate=post.sample_rate, gain_db=post.bgm_gain_db)
        concat_items.append(outro_wav)

    concat_list = tmp / "concat.txt"
    lines = [f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in concat_items]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stitched_raw = tmp / "stitched_raw.wav"
    _run_ffmpeg(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "pcm_s16le",
            str(stitched_raw),
        ]
    )

    af_filters: list[str] = []
    if post.normalize_loudness:
        af_filters.append(f"loudnorm=I={post.target_lufs:.1f}:TP=-1.5:LRA=11")
    af = ",".join(af_filters) if af_filters else "anull"

    codec_args = (
        ["-c:a", "libmp3lame", "-b:a", "192k"]
        if post.output_format == "mp3"
        else ["-c:a", "pcm_s16le"]
    )
    tmp_out = output_path.with_name(f".{output_path.name}.tmp.{post.output_format}")
    try:
        _run_ffmpeg(["-i", str(stitched_raw), "-af", af, "-ar", str(post.sample_rate), *codec_args, str(tmp_out)])
        if not tmp_out.exists() or tmp_out.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg produced an empty output file: {tmp_out}")
        os.replace(tmp_out, output_path)
    except Exception:
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
        raise

    if work_dir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    return output_path
