"""FunASR runner and Google Drive batch queue processor."""

from __future__ import annotations

import os
import shutil
import traceback
from pathlib import Path
from typing import Any

from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.schemas import ASRJob, SUPPORTED_AUDIO_EXTENSIONS, dump_json

from .downloader import resolve_asr_audio
from .formatter import format_markdown, format_srt, parse_funasr_result

DEFAULT_ASR_MODEL_HF = "funasr/paraformer-zh"
DEFAULT_VAD_MODEL_HF = "funasr/fsmn-vad"
DEFAULT_PUNC_MODEL_HF = "funasr/ct-punc"
DEFAULT_SPK_MODEL_HF = "funasr/campplus"

DEFAULT_ASR_MODEL_MS = "paraformer-zh"
DEFAULT_VAD_MODEL_MS = "fsmn-vad"
DEFAULT_PUNC_MODEL_MS = "ct-punc"
DEFAULT_SPK_MODEL_MS = "cam++"

# Backwards-compatible aliases
DEFAULT_ASR_MODEL = DEFAULT_ASR_MODEL_HF
DEFAULT_VAD_MODEL = DEFAULT_VAD_MODEL_HF
DEFAULT_PUNC_MODEL = DEFAULT_PUNC_MODEL_HF
DEFAULT_SPK_MODEL = DEFAULT_SPK_MODEL_HF


def load_hotwords(hotwords_file: Path | None, extra_hotwords: list[str] | None = None) -> str:
    """Load hotwords from file and merge with per-job hotwords into a space-delimited string."""
    words: list[str] = []
    if hotwords_file and hotwords_file.exists():
        for line in hotwords_file.read_text(encoding="utf-8").splitlines():
            w = line.strip()
            if w and not w.startswith("#"):
                words.append(w)
    if extra_hotwords:
        for w in extra_hotwords:
            w = w.strip()
            if w:
                words.append(w)
    # Deduplicate preserving order
    seen: set[str] = set()
    unique = [w for w in words if not (w in seen or seen.add(w))]
    return " ".join(unique)


class FunASRRunner:
    """Wrapper around FunASR AutoModel optimized for Colab Pro (L4 24GB)."""

    def __init__(
        self,
        paths: WorkspacePaths,
        *,
        hub: str = "hf",
        asr_model: str | None = None,
        vad_model: str | None = None,
        punc_model: str | None = None,
        spk_model: str | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.paths = paths
        self.hub = hub.lower().strip()
        if self.hub == "hf":
            self.asr_model = asr_model or DEFAULT_ASR_MODEL_HF
            self.vad_model = vad_model or DEFAULT_VAD_MODEL_HF
            self.punc_model = punc_model or DEFAULT_PUNC_MODEL_HF
            self.spk_model = spk_model or DEFAULT_SPK_MODEL_HF
        else:
            self.asr_model = asr_model or DEFAULT_ASR_MODEL_MS
            self.vad_model = vad_model or DEFAULT_VAD_MODEL_MS
            self.punc_model = punc_model or DEFAULT_PUNC_MODEL_MS
            self.spk_model = spk_model or DEFAULT_SPK_MODEL_MS
        self.device = device
        self._model_with_spk: Any = None
        self._model_no_spk: Any = None

        # Redirect ModelScope / HF caches to Google Drive for fast cold starts
        self.paths.ensure_dirs()
        os.environ.setdefault("MODELSCOPE_CACHE", str(self.paths.cache_modelscope))
        os.environ.setdefault("HF_HOME", str(self.paths.cache_huggingface))

    def _get_model(self, enable_diarization: bool) -> Any:
        from funasr import AutoModel  # type: ignore[import-not-found]

        if enable_diarization:
            if self._model_with_spk is None:
                self._model_with_spk = AutoModel(
                    model=self.asr_model,
                    vad_model=self.vad_model,
                    punc_model=self.punc_model,
                    spk_model=self.spk_model,
                    hub=self.hub,
                    device=self.device,
                    disable_update=True,
                )
            return self._model_with_spk
        if self._model_no_spk is None:
            self._model_no_spk = AutoModel(
                model=self.asr_model,
                vad_model=self.vad_model,
                punc_model=self.punc_model,
                hub=self.hub,
                device=self.device,
                disable_update=True,
            )
        return self._model_no_spk

    def run_job(self, job: ASRJob, *, work_dir: Path | None = None) -> dict[str, Path]:
        """Execute a single ASRJob and write Markdown, JSON, and optional SRT outputs."""
        tmp_dir = work_dir or (self.paths.asr_processing / job.job_id)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        wav_path = resolve_asr_audio(job.source, self.paths.asr_inbox, tmp_dir, job.job_id)

        hotwords_str = load_hotwords(self.paths.default_hotwords_file(), job.hotwords)
        model = self._get_model(job.enable_diarization)

        kwargs: dict[str, Any] = {
            "input": str(wav_path),
            "batch_size_s": 300,
        }
        if hotwords_str:
            kwargs["hotword"] = hotwords_str

        raw_result = model.generate(**kwargs)
        doc = parse_funasr_result(
            raw_result,
            job_id=job.job_id,
            title=job.title or job.job_id,
            source=job.source,
            language=job.language,
            speaker_map=job.speaker_map,
            metadata=job.metadata,
        )

        out_dir = self.paths.asr_outputs / job.job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        json_path = out_dir / f"{job.job_id}.json"
        dump_json(json_path, doc.to_dict())
        written["json"] = json_path

        md_path = out_dir / f"{job.job_id}.md"
        md_path.write_text(format_markdown(doc), encoding="utf-8")
        written["markdown"] = md_path

        if job.output_srt:
            srt_path = out_dir / f"{job.job_id}.srt"
            srt_path.write_text(format_srt(doc), encoding="utf-8")
            written["srt"] = srt_path

        return written

    def process_inbox(self, *, cleanup_work_dir: bool = True) -> list[dict[str, Any]]:
        """Process all pending job files and audio files in `asr/inbox`."""
        self.paths.ensure_dirs()
        candidates = sorted(
            p
            for p in self.paths.asr_inbox.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and (
                p.suffix.lower() in {".json", ".yaml", ".yml"}
                or p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
            )
        )
        results: list[dict[str, Any]] = []
        for entry in candidates:
            work_item = self.paths.asr_processing / entry.name
            shutil.move(str(entry), str(work_item))
            try:
                job = ASRJob.from_file(work_item)
                tmp_dir = self.paths.asr_processing / f"_tmp_{job.job_id}"
                outputs = self.run_job(job, work_dir=tmp_dir)
                if cleanup_work_dir and tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                shutil.move(str(work_item), str(self.paths.asr_done / entry.name))
                results.append(
                    {
                        "job_id": job.job_id,
                        "status": "done",
                        "outputs": {k: str(v) for k, v in outputs.items()},
                    }
                )
            except Exception as exc:
                err_log = self.paths.asr_failed / f"{entry.stem}.error.txt"
                err_log.write_text(traceback.format_exc(), encoding="utf-8")
                shutil.move(str(work_item), str(self.paths.asr_failed / entry.name))
                results.append({"job_id": entry.stem, "status": "failed", "error": str(exc)})
        return results
