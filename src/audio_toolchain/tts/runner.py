"""CosyVoice 3 runner with preflight checks, atomic segment caching, and queue recovery."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import shutil
import sys
import traceback
import types
import wave
from pathlib import Path
from typing import Any

from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.queue import (
    list_queue_items,
    recover_processing as _recover_processing,
    retry_failed as _retry_failed,
    safe_move,
    tts_queue,
    write_session_log,
)
from audio_toolchain.schemas import TTSScript, TTSSegment, VoiceProfile, VoiceRegistry, dump_json

from .audio_post import stitch_podcast_audio
from .script_parser import parse_tts_script

COSYVOICE3_REQUIRED_FILES = ("cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt")


def is_cosyvoice_model_complete(model_dir: Path) -> tuple[bool, list[str]]:
    """Verify that `model_dir` contains all required non-empty CosyVoice 3 files."""
    missing: list[str] = []
    if not model_dir.exists() or not model_dir.is_dir():
        return False, list(COSYVOICE3_REQUIRED_FILES)
    for rel in COSYVOICE3_REQUIRED_FILES:
        f = model_dir / rel
        if not f.is_file() or f.stat().st_size == 0:
            missing.append(rel)
    return len(missing) == 0, missing


def _ensure_modelscope_shim(model_dir: Path) -> bool:
    """Install a minimal `modelscope` stub when running HF-only without `modelscope`.

    Returns True if a shim was installed, False if `modelscope` is already available.
    """
    if "modelscope" in sys.modules:
        return False
    if importlib.util.find_spec("modelscope") is not None:
        return False

    shim = types.ModuleType("modelscope")
    shim.__spec__ = importlib.machinery.ModuleSpec("modelscope", loader=None)

    def _snapshot_download(
        model_id: str,
        *,
        local_dir: str | None = None,
        cache_dir: str | None = None,
        **_: Any,
    ) -> str:
        candidate = Path(local_dir) if local_dir else model_dir
        if candidate.is_dir():
            return str(candidate)
        if local_dir is None and model_dir.is_dir():
            return str(model_dir)
        raise RuntimeError(
            "modelscope is not installed (HF-only mode) and no local CosyVoice model "
            f"directory was found for '{model_id}'. Download the weights via HuggingFace "
            "or install `modelscope`."
        )

    shim.snapshot_download = _snapshot_download  # type: ignore[attr-defined]
    sys.modules["modelscope"] = shim
    return True


def _is_valid_wav(path: Path) -> bool:
    """Return True if `path` is a readable non-empty WAV file."""
    try:
        if not path.is_file() or path.stat().st_size <= 44:
            return False
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0
    except Exception:
        return False


def _segment_cache_key(segment: TTSSegment, voice: VoiceProfile, model_name: str) -> str:
    payload = "|".join(
        [
            model_name,
            voice.voice_id,
            voice.prompt_audio,
            voice.prompt_text,
            segment.instruct or voice.default_instruct,
            f"{segment.speed or voice.default_speed:.2f}",
            segment.text,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class CosyVoice3Runner:
    """Wrapper around Fun-CosyVoice3 optimized for Colab Pro (L4 24GB)."""

    def __init__(
        self,
        paths: WorkspacePaths,
        *,
        model_dir: str | Path | None = None,
        fp16: bool = True,
        strict_voices: bool = False,
    ) -> None:
        self.paths = paths
        self.paths.ensure_dirs()
        self.model_dir = Path(model_dir) if model_dir else (paths.cache_cosyvoice / "Fun-CosyVoice3-0.5B")
        self.fp16 = fp16
        self.strict_voices = strict_voices
        self._model: Any = None
        self._sample_rate: int = 24000

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        # Auto-wire CosyVoice source paths so fresh `colab ssh -- atc tts ...` processes
        # can import `cosyvoice` without persistent Jupyter kernel state.
        cv_dir = Path(os.environ.get("COSYVOICE_DIR", "/content/CosyVoice"))
        for candidate in (cv_dir, cv_dir / "third_party" / "Matcha-TTS"):
            if candidate.is_dir() and str(candidate) not in sys.path:
                sys.path.append(str(candidate))
        _ensure_modelscope_shim(self.model_dir)
        from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore[import-not-found]

        self._model = AutoModel(model_dir=str(self.model_dir), fp16=self.fp16)
        self._sample_rate = int(getattr(self._model, "sample_rate", 24000))
        return self._model

    def preflight(
        self,
        *,
        load_model: bool = True,
        voices_manifest: Path | None = None,
    ) -> dict[str, Any]:
        """Validate environment, voices registry, and model completeness before synthesis."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is required for TTS post-processing but was not found on PATH.")

        manifest_path = Path(voices_manifest).expanduser().resolve() if voices_manifest else self.paths.voices_manifest()
        registry = VoiceRegistry.from_file(manifest_path)
        if not registry.voices:
            raise RuntimeError(
                f"No voices configured in {manifest_path}. "
                "Add at least one reference voice before running TTS."
            )

        complete, missing = is_cosyvoice_model_complete(self.model_dir)
        if not complete:
            raise FileNotFoundError(
                f"CosyVoice 3 model directory is incomplete ({self.model_dir}); "
                f"missing or empty files: {missing}"
            )

        if load_model:
            self._get_model()

        return {
            "model_dir": str(self.model_dir),
            "voices": sorted(registry.voices.keys()),
            "model_loaded": self._model is not None,
        }

    def _resolve_prompt_audio(self, profile: VoiceProfile, *, voices_dir: Path | None = None) -> Path:
        p = Path(profile.prompt_audio)
        if not p.is_absolute():
            if voices_dir is not None:
                candidate = Path(voices_dir) / profile.prompt_audio
                if candidate.exists():
                    return candidate
            p = self.paths.tts_voices / profile.prompt_audio
        if not p.exists():
            raise FileNotFoundError(
                f"Reference audio for voice '{profile.voice_id}' not found: {p}"
            )
        return p

    def _synthesize_segment(
        self,
        segment: TTSSegment,
        voice: VoiceProfile,
        out_wav: Path,
        *,
        voices_dir: Path | None = None,
    ) -> tuple[Path, bool]:
        """Synthesize a single segment with CosyVoice 3 atomically (returns path, cache_hit)."""
        if out_wav.exists():
            if _is_valid_wav(out_wav):
                return out_wav, True
            print(f"[cache] removing corrupted segment cache: {out_wav.name}")
            out_wav.unlink(missing_ok=True)

        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]

        model = self._get_model()
        prompt_audio = str(self._resolve_prompt_audio(voice, voices_dir=voices_dir))
        instruct = (segment.instruct or voice.default_instruct).strip()
        speed = segment.speed if segment.speed != 1.0 else voice.default_speed

        # CosyVoice 3 instruct prompt convention
        if instruct:
            instruct_prompt = (
                instruct
                if "<|endofprompt|>" in instruct
                else f"You are a helpful assistant. {instruct}<|endofprompt|>"
            )
            chunks = model.inference_instruct2(
                segment.text,
                instruct_prompt,
                prompt_audio,
                stream=False,
                speed=speed,
            )
        else:
            prompt_text = (
                voice.prompt_text
                if "<|endofprompt|>" in voice.prompt_text
                else f"You are a helpful assistant.<|endofprompt|>{voice.prompt_text}"
            )
            chunks = model.inference_zero_shot(
                segment.text,
                prompt_text,
                prompt_audio,
                stream=False,
                speed=speed,
            )

        waveforms = [chunk["tts_speech"] for chunk in chunks]
        if not waveforms:
            raise RuntimeError(f"CosyVoice 3 returned no audio for text: {segment.text[:40]}")
        full_wav = torch.cat(waveforms, dim=-1)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_name(f".{out_wav.name}.tmp.wav")
        try:
            torchaudio.save(str(tmp_wav), full_wav.cpu(), self._sample_rate)
            if not _is_valid_wav(tmp_wav):
                raise RuntimeError(f"Synthesized WAV is invalid or empty: {tmp_wav}")
            os.replace(tmp_wav, out_wav)
        except Exception:
            if tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)
            raise
        return out_wav, False

    def run_script(
        self,
        script: TTSScript,
        *,
        registry: VoiceRegistry | None = None,
        use_cache: bool = True,
        output_dir: Path | None = None,
        voices_dir: Path | None = None,
    ) -> dict[str, Path]:
        """Synthesize all segments in a TTSScript and stitch into a final podcast file."""
        voice_registry = registry or VoiceRegistry.from_file(self.paths.voices_manifest())
        job_cache_dir = self.paths.tts_segments_cache / script.job_id
        job_cache_dir.mkdir(parents=True, exist_ok=True)

        # Pre-resolve all voices and prompt audio files before spending GPU time.
        resolved_voices: list[VoiceProfile] = []
        for seg in script.segments:
            voice_id = script.resolve_voice_id(seg)
            voice = voice_registry.resolve(voice_id, strict=self.strict_voices)
            self._resolve_prompt_audio(voice, voices_dir=voices_dir)
            resolved_voices.append(voice)

        seg_wavs: list[Path] = []
        pauses_ms: list[int] = []
        model_tag = self.model_dir.name
        total = len(script.segments)

        for idx, (seg, voice) in enumerate(zip(script.segments, resolved_voices)):
            key = _segment_cache_key(seg, voice, model_tag)
            seg_path = job_cache_dir / f"{idx:04d}_{key}.wav"
            if not use_cache and seg_path.exists():
                seg_path.unlink()
            _, cached = self._synthesize_segment(seg, voice, seg_path, voices_dir=voices_dir)
            status = "cached" if cached else "synthesized"
            print(f"[{script.job_id}] ({idx + 1}/{total}) {status}: {seg.speaker} ({len(seg.text)} chars)")
            seg_wavs.append(seg_path)
            pauses_ms.append(seg.pause_after_ms)

        out_dir = Path(output_dir).expanduser().resolve() if output_dir else (self.paths.tts_outputs / script.job_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        final_audio = out_dir / f"{script.job_id}.{script.post.output_format}"
        stitch_podcast_audio(
            seg_wavs,
            pauses_ms,
            final_audio,
            script.post,
            bgm_dir=self.paths.tts_bgm,
        )

        manifest_path = out_dir / f"{script.job_id}.script.json"
        dump_json(manifest_path, script.to_dict())

        return {
            "audio": final_audio,
            "script": manifest_path,
        }

    def process_inbox(
        self,
        *,
        use_cache: bool = True,
        recover_processing: bool = True,
        retry_failed: bool = False,
    ) -> list[dict[str, Any]]:
        """Process all pending `.md`, `.json`, `.yaml` scripts in `tts/inbox`."""
        self.paths.ensure_dirs()
        queue = tts_queue(self.paths)
        recovered = _recover_processing(queue) if recover_processing else []
        requeued = _retry_failed(queue) if retry_failed else []
        if recovered:
            print(f"[tts] recovered from processing/: {recovered}")
        if requeued:
            print(f"[tts] requeued from failed/: {requeued}")

        candidates = list_queue_items(queue.inbox, queue.extensions)
        if not candidates:
            return []

        try:
            self.preflight(load_model=True)
        except Exception as exc:
            write_session_log(
                self.paths.root / "tts",
                {
                    "pipeline": "tts",
                    "status": "preflight_failed",
                    "error": str(exc),
                    "recovered": recovered,
                    "requeued": requeued,
                    "results": [],
                },
            )
            raise

        registry = VoiceRegistry.from_file(self.paths.voices_manifest())
        results: list[dict[str, Any]] = []
        for entry in candidates:
            work_item = safe_move(entry, queue.processing, overwrite=True)
            try:
                script = parse_tts_script(work_item)
                outputs = self.run_script(script, registry=registry, use_cache=use_cache)
                safe_move(work_item, queue.done, overwrite=True)
                results.append(
                    {
                        "job_id": script.job_id,
                        "status": "done",
                        "outputs": {k: str(v) for k, v in outputs.items()},
                    }
                )
            except Exception as exc:
                err_log = queue.failed / f"{entry.stem}.error.txt"
                err_log.write_text(traceback.format_exc(), encoding="utf-8")
                safe_move(work_item, queue.failed, overwrite=True)
                results.append({"job_id": entry.stem, "status": "failed", "error": str(exc)})

        write_session_log(
            self.paths.root / "tts",
            {
                "pipeline": "tts",
                "status": "completed" if all(r["status"] == "done" for r in results) else "completed_with_errors",
                "recovered": recovered,
                "requeued": requeued,
                "results": results,
            },
        )
        return results
