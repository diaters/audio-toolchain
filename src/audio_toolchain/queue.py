"""Unified queue state management, safe Drive file moves, and failure recovery."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.schemas import SUPPORTED_AUDIO_EXTENSIONS

ASR_QUEUE_EXTENSIONS = {".json", ".yaml", ".yml"} | SUPPORTED_AUDIO_EXTENSIONS
TTS_QUEUE_EXTENSIONS = {".md", ".markdown", ".json", ".yaml", ".yml"}


@dataclass(frozen=True)
class PipelineQueue:
    """Directory specification for a single pipeline's file-based job queue."""

    name: str
    inbox: Path
    processing: Path
    done: Path
    failed: Path
    extensions: set[str]

    def ensure_dirs(self) -> None:
        for d in (self.inbox, self.processing, self.done, self.failed):
            d.mkdir(parents=True, exist_ok=True)


def asr_queue(paths: WorkspacePaths) -> PipelineQueue:
    return PipelineQueue(
        name="asr",
        inbox=paths.asr_inbox,
        processing=paths.asr_processing,
        done=paths.asr_done,
        failed=paths.asr_failed,
        extensions=ASR_QUEUE_EXTENSIONS,
    )


def tts_queue(paths: WorkspacePaths) -> PipelineQueue:
    return PipelineQueue(
        name="tts",
        inbox=paths.tts_inbox,
        processing=paths.tts_processing,
        done=paths.tts_done,
        failed=paths.tts_failed,
        extensions=TTS_QUEUE_EXTENSIONS,
    )


def safe_move(src: Path, dst_dir: Path, *, overwrite: bool = True) -> Path:
    """Move a file into `dst_dir`, avoiding Google Drive FUSE name-collision errors."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.resolve() == src.resolve():
        return dst
    if dst.exists():
        if overwrite:
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        else:
            raise FileExistsError(f"Destination already exists: {dst}")
    shutil.move(str(src), str(dst))
    return dst


def list_queue_items(directory: Path, extensions: set[str]) -> list[Path]:
    """Return sorted non-hidden regular files matching `extensions` in `directory`."""
    if not directory.exists():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and not p.name.endswith(".error.txt")
        and p.suffix.lower() in extensions
    )


def recover_processing(queue: PipelineQueue) -> list[str]:
    """Recover jobs stranded in `processing/` back into `inbox/` and clean `_tmp_*` dirs."""
    queue.ensure_dirs()
    recovered: list[str] = []
    for entry in sorted(queue.processing.iterdir()):
        if entry.is_dir() and entry.name.startswith("_tmp_"):
            shutil.rmtree(entry, ignore_errors=True)
            continue
        if (
            entry.is_file()
            and not entry.name.startswith(".")
            and entry.suffix.lower() in queue.extensions
        ):
            safe_move(entry, queue.inbox, overwrite=True)
            recovered.append(entry.name)
    return recovered


def retry_failed(
    queue: PipelineQueue,
    *,
    job_ids: list[str] | None = None,
) -> list[str]:
    """Move failed jobs back to `inbox/` and remove their stale `.error.txt` logs."""
    queue.ensure_dirs()
    wanted = {j.strip() for j in job_ids if j.strip()} if job_ids else None
    requeued: list[str] = []
    for entry in list_queue_items(queue.failed, queue.extensions):
        if wanted is not None and entry.stem not in wanted and entry.name not in wanted:
            continue
        safe_move(entry, queue.inbox, overwrite=True)
        err_log = queue.failed / f"{entry.stem}.error.txt"
        if err_log.exists():
            err_log.unlink()
        requeued.append(entry.name)
    return requeued


def _last_error_line(err_path: Path) -> str:
    try:
        lines = [
            line.strip()
            for line in err_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        return lines[-1] if lines else ""
    except OSError:
        return ""


def inspect_queue(queue: PipelineQueue) -> dict[str, Any]:
    """Inspect queue directories and return counts, filenames, and latest error summaries."""
    inbox_items = [p.name for p in list_queue_items(queue.inbox, queue.extensions)]
    processing_items = [p.name for p in list_queue_items(queue.processing, queue.extensions)]
    done_items = [p.name for p in list_queue_items(queue.done, queue.extensions)]
    failed_files = list_queue_items(queue.failed, queue.extensions)
    failed_items = [p.name for p in failed_files]

    failed_errors: dict[str, str] = {}
    for p in failed_files:
        err_log = queue.failed / f"{p.stem}.error.txt"
        if err_log.exists():
            failed_errors[p.stem] = _last_error_line(err_log)

    return {
        "pipeline": queue.name,
        "counts": {
            "inbox": len(inbox_items),
            "processing": len(processing_items),
            "done": len(done_items),
            "failed": len(failed_items),
        },
        "inbox": inbox_items,
        "processing": processing_items,
        "done": done_items,
        "failed": failed_items,
        "failed_errors": failed_errors,
    }


def write_session_log(
    target_dir: Path,
    payload: dict[str, Any],
    filename: str = "_last_run.json",
) -> Path:
    """Atomically write a JSON run summary (e.g. `_last_run.json`) to `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    dest = target_dir / filename
    tmp = target_dir / f".{filename}.tmp.{os.getpid()}"
    try:
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest
