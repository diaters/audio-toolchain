"""Audio downloader and normalizer for ASR jobs (local files, direct URLs, RSS, yt-dlp)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import urlparse

from audio_toolchain.schemas import SUPPORTED_AUDIO_EXTENSIONS

T = TypeVar("T")


def _retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 2.0,
    label: str = "download",
) -> T:
    """Retry a callable with exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= attempts:
                break
            delay = base_delay * (2**attempt)
            print(f"[retry] {label} attempt {attempt + 1}/{attempts} failed: {exc}; retrying in {delay:.1f}s")
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _is_direct_audio_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in SUPPORTED_AUDIO_EXTENSIONS)


def _is_rss_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return path.endswith((".xml", ".rss")) or "feed" in path


def extract_latest_rss_enclosure(rss_url: str) -> str:
    """Fetch an RSS feed and return the first (latest) audio enclosure URL."""
    req = urllib.request.Request(rss_url, headers={"User-Agent": "audio-toolchain/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    for enclosure in root.iter("enclosure"):
        enc_url = enclosure.attrib.get("url")
        if enc_url:
            return enc_url
    raise ValueError(f"No <enclosure url='...'> found in RSS feed: {rss_url}")


def _download_direct(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "audio-toolchain/0.1"})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
            shutil.copyfileobj(resp, f)
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


def _download_with_ytdlp(url: str, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        raise RuntimeError(
            "yt-dlp is required to download this URL. Install it via `pip install yt-dlp`."
        )
    template = str(out_dir / f"{stem}.%(ext)s")
    cmd = [
        ytdlp,
        "--no-playlist",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "-o",
        template,
        url,
    ]
    subprocess.run(cmd, check=True)
    candidates = sorted(out_dir.glob(f"{stem}.*"))
    audio_candidates = [p for p in candidates if p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS]
    if not audio_candidates:
        raise FileNotFoundError(f"yt-dlp finished but no audio file was found for {url}")
    return audio_candidates[0]


def convert_to_wav_16k(src: Path, dest: Path) -> Path:
    """Convert any audio/video file to 16kHz mono PCM WAV for FunASR."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for audio conversion but was not found on PATH.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(dest),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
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
            f"ffmpeg conversion failed with exit code {exc.returncode} for {src}{stderr_text}"
        ) from exc
    return dest


def resolve_asr_audio(source: str, inbox_dir: Path, work_dir: Path, job_id: str) -> Path:
    """Resolve a local file or remote URL into a local 16kHz mono WAV file."""
    work_dir.mkdir(parents=True, exist_ok=True)
    target_wav = work_dir / f"{job_id}_16k.wav"

    if source.startswith(("http://", "https://")):
        if _is_rss_url(source):
            enc_url = _retry(lambda: extract_latest_rss_enclosure(source), label=f"rss({job_id})")
            ext = Path(urlparse(enc_url).path).suffix or ".mp3"
            raw_dest = work_dir / f"{job_id}_raw{ext}"
            raw_path = _retry(lambda: _download_direct(enc_url, raw_dest), label=f"download({job_id})")
        elif _is_direct_audio_url(source):
            ext = Path(urlparse(source).path).suffix or ".mp3"
            raw_dest = work_dir / f"{job_id}_raw{ext}"
            raw_path = _retry(lambda: _download_direct(source, raw_dest), label=f"download({job_id})")
        else:
            raw_path = _retry(
                lambda: _download_with_ytdlp(source, work_dir, f"{job_id}_raw"),
                label=f"yt-dlp({job_id})",
            )
    else:
        raw_path = Path(source)
        if not raw_path.is_absolute():
            raw_path = inbox_dir / source
        if not raw_path.exists():
            raise FileNotFoundError(f"ASR source audio not found: {raw_path}")

    return convert_to_wav_16k(raw_path, target_wav)
