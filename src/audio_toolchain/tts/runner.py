"""CosyVoice 3 runner with per-segment caching/resume and Google Drive queue processing."""

from __future__ import annotations

import hashlib
import shutil
import traceback
from pathlib import Path
from typing import Any

from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.schemas import TTSScript, TTSSegment, VoiceProfile, VoiceRegistry, dump_json

from .audio_post import stitch_podcast_audio
from .script_parser import parse_tts_script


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
    ) -> None:
        self.paths = paths
        self.paths.ensure_dirs()
        self.model_dir = Path(model_dir) if model_dir else (paths.cache_cosyvoice / "Fun-CosyVoice3-0.5B")
        self.fp16 = fp16
        self._model: Any = None
        self._sample_rate: int = 24000

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore[import-not-found]

        self._model = AutoModel(model_dir=str(self.model_dir), fp16=self.fp16)
        self._sample_rate = int(getattr(self._model, "sample_rate", 24000))
        return self._model

    def _resolve_prompt_audio(self, profile: VoiceProfile) -> Path:
        p = Path(profile.prompt_audio)
        if not p.is_absolute():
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
    ) -> Path:
        """Synthesize a single segment with CosyVoice 3 (uses cached WAV if present)."""
        if out_wav.exists() and out_wav.stat().st_size > 1000:
            return out_wav

        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]

        model = self._get_model()
        prompt_audio = str(self._resolve_prompt_audio(voice))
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
        torchaudio.save(str(out_wav), full_wav.cpu(), self._sample_rate)
        return out_wav

    def run_script(
        self,
        script: TTSScript,
        *,
        registry: VoiceRegistry | None = None,
        use_cache: bool = True,
    ) -> dict[str, Path]:
        """Synthesize all segments in a TTSScript and stitch into a final podcast file."""
        voice_registry = registry or VoiceRegistry.from_file(self.paths.voices_manifest())
        job_cache_dir = self.paths.tts_segments_cache / script.job_id
        job_cache_dir.mkdir(parents=True, exist_ok=True)

        seg_wavs: list[Path] = []
        pauses_ms: list[int] = []
        model_tag = self.model_dir.name

        for idx, seg in enumerate(script.segments):
            voice_id = script.resolve_voice_id(seg)
            voice = voice_registry.resolve(voice_id)
            key = _segment_cache_key(seg, voice, model_tag)
            seg_path = job_cache_dir / f"{idx:04d}_{key}.wav"
            if not use_cache and seg_path.exists():
                seg_path.unlink()
            self._synthesize_segment(seg, voice, seg_path)
            seg_wavs.append(seg_path)
            pauses_ms.append(seg.pause_after_ms)

        out_dir = self.paths.tts_outputs / script.job_id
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

    def process_inbox(self, *, use_cache: bool = True) -> list[dict[str, Any]]:
        """Process all pending `.md`, `.json`, `.yaml` scripts in `tts/inbox`."""
        self.paths.ensure_dirs()
        registry = VoiceRegistry.from_file(self.paths.voices_manifest())
        candidates = sorted(
            p
            for p in self.paths.tts_inbox.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in {".md", ".markdown", ".json", ".yaml", ".yml"}
        )
        results: list[dict[str, Any]] = []
        for entry in candidates:
            work_item = self.paths.tts_processing / entry.name
            shutil.move(str(entry), str(work_item))
            try:
                script = parse_tts_script(work_item)
                outputs = self.run_script(script, registry=registry, use_cache=use_cache)
                shutil.move(str(work_item), str(self.paths.tts_done / entry.name))
                results.append(
                    {
                        "job_id": script.job_id,
                        "status": "done",
                        "outputs": {k: str(v) for k, v in outputs.items()},
                    }
                )
            except Exception as exc:
                err_log = self.paths.tts_failed / f"{entry.stem}.error.txt"
                err_log.write_text(traceback.format_exc(), encoding="utf-8")
                shutil.move(str(work_item), str(self.paths.tts_failed / entry.name))
                results.append({"job_id": entry.stem, "status": "failed", "error": str(exc)})
        return results
