"""CLI entrypoint (`atc`) for local workspace management and Colab batch execution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audio_toolchain.paths import DEFAULT_DRIVE_ROOT, WorkspacePaths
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


def _cmd_new_asr(args: argparse.Namespace) -> int:
    paths = WorkspacePaths.from_root(args.root).ensure_dirs()
    speaker_map: dict[str, str] = {}
    for pair in args.speaker or []:
        if "=" not in pair:
            raise ValueError(f"Invalid --speaker mapping '{pair}', expected spk_0=主播")
        k, v = pair.split("=", 1)
        speaker_map[k.strip()] = v.strip()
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
                reg.resolve(vid)
            except KeyError:
                missing.append(vid)
        if missing:
            print(f"WARNING: Unregistered voices: {sorted(set(missing))}", file=sys.stderr)
            return 2
    return 0


def _cmd_run_asr(args: argparse.Namespace) -> int:
    from audio_toolchain.asr.runner import FunASRRunner

    paths = WorkspacePaths.from_root(args.root)
    runner = FunASRRunner(paths, device=args.device, hub=args.hub)
    results = runner.process_inbox()
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r["status"] == "done" for r in results) else 1


def _cmd_run_tts(args: argparse.Namespace) -> int:
    from audio_toolchain.tts.runner import CosyVoice3Runner

    paths = WorkspacePaths.from_root(args.root)
    runner = CosyVoice3Runner(paths, model_dir=args.model_dir, fp16=not args.fp32)
    results = runner.process_inbox(use_cache=not args.no_cache)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r["status"] == "done" for r in results) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atc",
        description="Colab-powered FunASR & CosyVoice 3 podcast audio toolchain.",
    )
    parser.add_argument(
        "--root",
        default=str(DEFAULT_DRIVE_ROOT),
        help=f"Workspace root directory (default: {DEFAULT_DRIVE_ROOT})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create the shared Drive/local workspace directories.")
    p_init.set_defaults(func=_cmd_init)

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

    p_run_asr = sub.add_parser("run-asr", help="Process all pending jobs in asr/inbox using FunASR.")
    p_run_asr.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    p_run_asr.add_argument(
        "--hub",
        default="hf",
        choices=["hf", "ms"],
        help="Model download hub: hf (HuggingFace, fast on Colab) or ms (ModelScope).",
    )
    p_run_asr.set_defaults(func=_cmd_run_asr)

    p_run_tts = sub.add_parser(
        "run-tts", help="Process all pending scripts in tts/inbox using CosyVoice 3."
    )
    p_run_tts.add_argument("--model-dir", default=None, help="Override CosyVoice 3 model directory.")
    p_run_tts.add_argument("--fp32", action="store_true", help="Disable fp16 inference.")
    p_run_tts.add_argument("--no-cache", action="store_true", help="Re-synthesize cached segments.")
    p_run_tts.set_defaults(func=_cmd_run_tts)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
