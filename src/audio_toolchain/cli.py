"""CLI entrypoint (`atc`) for local workspace management and Colab SSH execution."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from audio_toolchain.paths import DEFAULT_WORK_ROOT, WorkspacePaths
from audio_toolchain.queue import (
    asr_queue,
    inspect_queue,
    recover_processing,
    retry_failed,
    tts_queue,
)
from audio_toolchain.schemas import ASRJob, VoiceRegistry, dump_json
from audio_toolchain.tts.script_parser import parse_tts_script


def _cmd_init(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    voices_path = paths.voices_manifest()
    if not voices_path.exists():
        voices_path.write_text(
            "default_voice: host_a\n"
            "voices:\n"
            "  host_a:\n"
            "    prompt_audio: host_a.wav\n"
            "    prompt_text: '大家好，欢迎来到今天的节目。'\n"
            "    description: '默认主播男声/女声参考音频'\n"
            "    default_instruct: ''\n"
            "    default_speed: 1.0\n",
            encoding="utf-8",
        )
    hotwords_path = paths.default_hotwords_file()
    if not hotwords_path.exists():
        hotwords_path.write_text(
            "# 每行一个热词，用于提升 FunASR 专有名词识别率\n"
            "FunASR\n"
            "CosyVoice\n"
            "大模型\n",
            encoding="utf-8",
        )
    print(f"Initialized workspace at: {paths.root}")
    return 0


def _parse_speaker_map(pairs: list[str] | None) -> dict[str, str]:
    speaker_map: dict[str, str] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Invalid --speaker mapping '{pair}', expected spk_0=主播")
        k, v = pair.split("=", 1)
        speaker_map[k.strip()] = v.strip()
    return speaker_map


def _read_hotwords_file(path: Path) -> list[str]:
    words: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.append(w)
    return words


def _cmd_new_asr(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    speaker_map = _parse_speaker_map(args.speaker)
    job = ASRJob(
        job_id=args.job_id,
        source=args.source,
        title=args.title or args.job_id,
        enable_diarization=not args.no_diarization,
        output_srt=args.srt,
        hotwords=list(args.hotword or []),
        speaker_map=speaker_map,
    )
    out = paths.asr_inbox / f"{job.job_id}.json"
    dump_json(out, job.to_dict())
    print(f"Created ASR job: {out}")
    return 0


def _cmd_asr(args: argparse.Namespace) -> int:
    from audio_toolchain.asr.runner import FunASRRunner

    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    raw_source = str(args.source).strip()
    source_path = Path(raw_source).expanduser()
    speaker_overrides = _parse_speaker_map(args.speaker)

    if not raw_source.startswith(("http://", "https://")) and source_path.is_file() and source_path.suffix.lower() in {".json", ".yaml", ".yml"}:
        job = ASRJob.from_file(source_path.resolve())
        if args.job_id:
            job.job_id = args.job_id
        if args.title:
            job.title = args.title
        if args.no_diarization:
            job.enable_diarization = False
        if args.srt:
            job.output_srt = True
        if args.hotword:
            job.hotwords.extend(args.hotword)
        if speaker_overrides:
            job.speaker_map.update(speaker_overrides)
    else:
        if raw_source.startswith(("http://", "https://")):
            default_id = "asr_job"
            resolved_source = raw_source
        else:
            default_id = source_path.stem or "asr_job"
            resolved_source = str(source_path.resolve()) if source_path.exists() else raw_source
        job_id = args.job_id or default_id
        job = ASRJob(
            job_id=job_id,
            source=resolved_source,
            title=args.title or job_id,
            enable_diarization=not args.no_diarization,
            output_srt=args.srt,
            hotwords=list(args.hotword or []),
            speaker_map=speaker_overrides,
        )

    if args.hotwords_file:
        hw_path = Path(args.hotwords_file).expanduser().resolve()
        if not hw_path.is_file():
            raise FileNotFoundError(f"Hotwords file not found: {hw_path}")
        job.hotwords.extend(_read_hotwords_file(hw_path))

    runner = FunASRRunner(paths, device=args.device, hub=args.hub)
    runner.preflight(load_model=True, enable_diarization=job.enable_diarization)

    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    work_dir = paths.asr_processing / f"_tmp_{job.job_id}"
    try:
        outputs = runner.run_job(job, work_dir=work_dir, output_dir=out_dir)
    finally:
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    result = {
        "job_id": job.job_id,
        "status": "done",
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_tts(args: argparse.Namespace) -> int:
    from audio_toolchain.tts.runner import CosyVoice3Runner

    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    script_path = Path(args.script).expanduser().resolve()
    script = parse_tts_script(script_path)
    voices_path = Path(args.voices).expanduser().resolve() if args.voices else paths.voices_manifest()
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None

    runner = CosyVoice3Runner(
        paths,
        model_dir=args.model_dir,
        fp16=not args.fp32,
        strict_voices=args.strict_voices,
    )
    runner.preflight(load_model=True, voices_manifest=voices_path)
    registry = VoiceRegistry.from_file(voices_path)
    outputs = runner.run_script(
        script,
        registry=registry,
        use_cache=not args.no_cache,
        output_dir=out_dir,
        voices_dir=voices_path.parent,
    )
    result = {
        "job_id": script.job_id,
        "status": "done",
        "outputs": {k: str(v) for k, v in outputs.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_validate_tts(args: argparse.Namespace) -> int:
    script_path = Path(args.script).expanduser().resolve()
    script = parse_tts_script(script_path)
    speakers = sorted({s.speaker for s in script.segments})
    print(f"OK: {script.job_id} ({len(script.segments)} segments, speakers={speakers})")
    if args.voices:
        reg = VoiceRegistry.from_file(Path(args.voices).expanduser().resolve())
        missing: list[str] = []
        for seg in script.segments:
            vid = script.resolve_voice_id(seg)
            try:
                reg.resolve(vid, strict=True)
            except KeyError:
                missing.append(vid)
        if missing:
            print(f"WARNING: Unregistered voices: {sorted(set(missing))}", file=sys.stderr)
            return 2
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.from_root(args.root)
    report = {
        "root": str(paths.root),
        "asr": inspect_queue(asr_queue(paths)),
        "tts": inspect_queue(tts_queue(paths)),
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(f"Workspace: {paths.root}")
    for name in ("asr", "tts"):
        info = report[name]
        c = info["counts"]
        print(
            f"\n[{name.upper()}] inbox={c['inbox']} processing={c['processing']} "
            f"done={c['done']} failed={c['failed']}"
        )
        for bucket in ("inbox", "processing", "failed"):
            items = info[bucket]
            if items:
                print(f"  {bucket}: {', '.join(items)}")
        if info["failed_errors"]:
            for stem, msg in info["failed_errors"].items():
                print(f"  error[{stem}]: {msg}")
    return 0


def _cmd_retry(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    targets = [asr_queue(paths), tts_queue(paths)] if args.pipeline == "all" else [
        asr_queue(paths) if args.pipeline == "asr" else tts_queue(paths)
    ]
    summary: dict[str, Any] = {}
    for q in targets:
        recovered = recover_processing(q) if args.include_processing else []
        requeued = retry_failed(q, job_ids=args.job_id or None)
        summary[q.name] = {"recovered_processing": recovered, "requeued_failed": requeued}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from audio_toolchain.tts.runner import is_cosyvoice_model_complete

    paths = WorkspacePaths.from_root(args.root)
    checks: list[dict[str, str]] = []

    def _add(name: str, ok: bool, detail: str, *, critical: bool = True) -> None:
        status = "ok" if ok else ("error" if critical else "warn")
        checks.append({"check": name, "status": status, "detail": detail})

    _add("workspace_root", paths.root.exists(), str(paths.root), critical=True)
    ffmpeg_path = shutil.which("ffmpeg")
    _add("ffmpeg", bool(ffmpeg_path), ffmpeg_path or "not found on PATH", critical=True)
    ytdlp_path = shutil.which("yt-dlp")
    _add("yt-dlp", bool(ytdlp_path), ytdlp_path or "not found (needed for non-direct URLs)", critical=False)

    def _has_real_module(name: str) -> bool:
        try:
            spec = importlib.util.find_spec(name)
            return spec is not None and spec.loader is not None
        except (ValueError, ModuleNotFoundError):
            return False

    if args.pipeline in ("asr", "all"):
        hw = paths.default_hotwords_file()
        _add("hotwords_file", hw.exists(), str(hw), critical=False)
        has_funasr = _has_real_module("funasr")
        _add(
            "pkg:funasr",
            has_funasr,
            "installed" if has_funasr else "missing (install in Colab)",
            critical=(args.pipeline == "asr"),
        )

    if args.pipeline in ("tts", "all"):
        voices_path = paths.voices_manifest()
        if voices_path.exists():
            try:
                reg = VoiceRegistry.from_file(voices_path)
                _add("voices_yaml", bool(reg.voices), f"{len(reg.voices)} voices loaded", critical=True)
                for vid, profile in reg.voices.items():
                    p = Path(profile.prompt_audio)
                    if not p.is_absolute():
                        p = paths.tts_voices / profile.prompt_audio
                    _add(f"voice_audio:{vid}", p.exists(), str(p), critical=False)
            except Exception as exc:
                _add("voices_yaml", False, str(exc), critical=True)
        else:
            _add("voices_yaml", False, f"missing: {voices_path}", critical=True)

        model_dir = Path(args.model_dir) if args.model_dir else (paths.cache_cosyvoice / "Fun-CosyVoice3-0.5B")
        complete, missing = is_cosyvoice_model_complete(model_dir)
        _add(
            "cosyvoice3_model",
            complete,
            f"complete ({model_dir})" if complete else f"incomplete ({model_dir}), missing: {missing}",
            critical=(args.pipeline == "tts"),
        )
        has_ms = _has_real_module("modelscope")
        _add(
            "pkg:modelscope",
            has_ms,
            "installed" if has_ms else "not installed (HF shim supported)",
            critical=False,
        )

    has_error = any(c["status"] == "error" for c in checks)
    for c in checks:
        tag = c["status"].upper().ljust(5)
        print(f"[{tag}] {c['check']}: {c['detail']}")
    return 1 if has_error else 0


def _cmd_run_asr(args: argparse.Namespace) -> int:
    from audio_toolchain.asr.runner import FunASRRunner

    paths = WorkspacePaths.from_root(args.root)
    runner = FunASRRunner(paths, device=args.device, hub=args.hub)
    results = runner.process_inbox(
        recover_processing=not args.no_recover,
        retry_failed=args.retry_failed,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r["status"] == "done" for r in results) else 1


def _cmd_run_tts(args: argparse.Namespace) -> int:
    from audio_toolchain.tts.runner import CosyVoice3Runner

    paths = WorkspacePaths.from_root(args.root)
    runner = CosyVoice3Runner(
        paths,
        model_dir=args.model_dir,
        fp16=not args.fp32,
        strict_voices=args.strict_voices,
    )
    results = runner.process_inbox(
        use_cache=not args.no_cache,
        recover_processing=not args.no_recover,
        retry_failed=args.retry_failed,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r["status"] == "done" for r in results) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atc",
        description="Local-first, Colab SSH-powered FunASR & CosyVoice 3 podcast audio toolchain.",
    )
    parser.add_argument(
        "--root",
        default=str(DEFAULT_WORK_ROOT),
        help=f"Workspace root directory (default: {DEFAULT_WORK_ROOT})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create local or Colab VM workspace directories.")
    p_init.set_defaults(func=_cmd_init)

    p_asr = sub.add_parser("asr", help="Transcribe a single audio/video, URL, or ASR job file.")
    p_asr.add_argument("source", help="Local audio/video path, .json/.yaml job file, or HTTP(S) URL.")
    p_asr.add_argument("--job-id", default="", help="Override job identifier.")
    p_asr.add_argument("--title", default="", help="Human-readable episode title.")
    p_asr.add_argument("-o", "--output-dir", default=None, help="Override output directory.")
    p_asr.add_argument("--no-diarization", action="store_true", help="Disable CAM++ diarization.")
    p_asr.add_argument("--srt", action="store_true", help="Also generate SRT subtitles.")
    p_asr.add_argument("--hotword", action="append", help="Extra hotword (repeatable).")
    p_asr.add_argument("--hotwords-file", default=None, help="Extra hotwords file to merge.")
    p_asr.add_argument("--speaker", action="append", help="Speaker rename, e.g. spk_0=主播.")
    p_asr.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    p_asr.add_argument(
        "--hub",
        default="hf",
        choices=["hf", "ms"],
        help="Model download hub: hf (HuggingFace, fast on Colab) or ms (ModelScope).",
    )
    p_asr.set_defaults(func=_cmd_asr)

    p_tts = sub.add_parser("tts", help="Synthesize a single TTS script (.md/.json/.yaml).")
    p_tts.add_argument("script", help="Path to the TTS script file.")
    p_tts.add_argument("--voices", default=None, help="Optional path to voices.yaml.")
    p_tts.add_argument("-o", "--output-dir", default=None, help="Override output directory.")
    p_tts.add_argument("--model-dir", default=None, help="Override CosyVoice 3 model directory.")
    p_tts.add_argument("--fp32", action="store_true", help="Disable fp16 inference.")
    p_tts.add_argument("--no-cache", action="store_true", help="Re-synthesize cached segments.")
    p_tts.add_argument("--strict-voices", action="store_true", help="Error on unregistered speaker voices.")
    p_tts.set_defaults(func=_cmd_tts)

    p_new_asr = sub.add_parser("new-asr", help="Create an ASR task JSON in asr/inbox.")
    p_new_asr.add_argument("--job-id", required=True, help="Unique job identifier.")
    p_new_asr.add_argument("--source", required=True, help="Local filename in inbox or HTTP(S) URL.")
    p_new_asr.add_argument("--title", default="", help="Human-readable episode title.")
    p_new_asr.add_argument("--no-diarization", action="store_true", help="Disable CAM++ diarization.")
    p_new_asr.add_argument("--srt", action="store_true", help="Also generate SRT subtitles.")
    p_new_asr.add_argument("--hotword", action="append", help="Extra hotword (repeatable).")
    p_new_asr.add_argument("--speaker", action="append", help="Speaker rename, e.g. spk_0=主播.")
    p_new_asr.set_defaults(func=_cmd_new_asr)

    p_val = sub.add_parser("validate-tts", help="Validate a TTS script (.md/.json/.yaml).")
    p_val.add_argument("script", help="Path to the TTS script file.")
    p_val.add_argument("--voices", default="", help="Optional path to voices.yaml.")
    p_val.set_defaults(func=_cmd_validate_tts)

    p_status = sub.add_parser("status", help="Show ASR and TTS queue counts and latest errors.")
    p_status.add_argument("--json", action="store_true", help="Output status as JSON.")
    p_status.set_defaults(func=_cmd_status)

    p_retry = sub.add_parser("retry", help="Requeue failed (and optionally processing) jobs.")
    p_retry.add_argument("--pipeline", default="all", choices=["asr", "tts", "all"])
    p_retry.add_argument("--job-id", action="append", help="Specific job_id or filename to retry.")
    p_retry.add_argument(
        "--include-processing",
        action="store_true",
        help="Also recover jobs stranded in processing/ back to inbox/.",
    )
    p_retry.set_defaults(func=_cmd_retry)

    p_doctor = sub.add_parser("doctor", help="Check workspace configuration, binaries, and caches.")
    p_doctor.add_argument("--pipeline", default="all", choices=["asr", "tts", "all"])
    p_doctor.add_argument("--model-dir", default=None, help="Override CosyVoice 3 model directory.")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_run_asr = sub.add_parser("run-asr", help="Process all pending jobs in asr/inbox using FunASR.")
    p_run_asr.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    p_run_asr.add_argument(
        "--hub",
        default="hf",
        choices=["hf", "ms"],
        help="Model download hub: hf (HuggingFace, fast on Colab) or ms (ModelScope).",
    )
    p_run_asr.add_argument("--retry-failed", action="store_true", help="Requeue failed/ jobs before running.")
    p_run_asr.add_argument("--no-recover", action="store_true", help="Do not auto-recover processing/ jobs.")
    p_run_asr.set_defaults(func=_cmd_run_asr)

    p_run_tts = sub.add_parser(
        "run-tts", help="Process all pending scripts in tts/inbox using CosyVoice 3."
    )
    p_run_tts.add_argument("--model-dir", default=None, help="Override CosyVoice 3 model directory.")
    p_run_tts.add_argument("--fp32", action="store_true", help="Disable fp16 inference.")
    p_run_tts.add_argument("--no-cache", action="store_true", help="Re-synthesize cached segments.")
    p_run_tts.add_argument("--strict-voices", action="store_true", help="Error on unregistered speaker voices.")
    p_run_tts.add_argument("--retry-failed", action="store_true", help="Requeue failed/ jobs before running.")
    p_run_tts.add_argument("--no-recover", action="store_true", help="Do not auto-recover processing/ jobs.")
    p_run_tts.set_defaults(func=_cmd_run_tts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
