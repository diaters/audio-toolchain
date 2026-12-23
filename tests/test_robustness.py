import json
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from audio_toolchain.asr import downloader
from audio_toolchain.asr.runner import FunASRRunner
from audio_toolchain.cli import main
from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.queue import (
    asr_queue,
    inspect_queue,
    recover_processing,
    retry_failed,
    safe_move,
    tts_queue,
)
from audio_toolchain.schemas import VoiceRegistry
from audio_toolchain.tts import audio_post
from audio_toolchain.tts.runner import (
    COSYVOICE3_REQUIRED_FILES,
    CosyVoice3Runner,
    _ensure_modelscope_shim,
    _is_valid_wav,
    is_cosyvoice_model_complete,
)


def _write_minimal_wav(path: Path, *, frames: int = 160, framerate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(framerate)
        wf.writeframes(b"\x00\x00" * frames)


def test_queue_safe_move_recover_retry_and_inspect(tmp_path: Path) -> None:
    paths = WorkspacePaths.from_root(tmp_path / "ws").ensure_dirs()
    q = tts_queue(paths)

    # safe_move overwrites existing destination file cleanly
    src = tmp_path / "ep01.md"
    src.write_text("new", encoding="utf-8")
    existing = q.done / "ep01.md"
    existing.write_text("old", encoding="utf-8")
    moved = safe_move(src, q.done, overwrite=True)
    assert moved.read_text(encoding="utf-8") == "new"

    # recover_processing moves stranded jobs back and deletes _tmp_* dirs
    stranded = q.processing / "ep02.md"
    stranded.write_text("主播: 你好", encoding="utf-8")
    tmp_dir = q.processing / "_tmp_ep02"
    tmp_dir.mkdir()
    (tmp_dir / "partial.wav").write_bytes(b"123")
    recovered = recover_processing(q)
    assert recovered == ["ep02.md"]
    assert (q.inbox / "ep02.md").exists()
    assert not tmp_dir.exists()

    # retry_failed moves matching failed jobs back and removes .error.txt
    failed_a = q.failed / "ep03.md"
    failed_a.write_text("主播: 测试", encoding="utf-8")
    (q.failed / "ep03.error.txt").write_text("Traceback\nRuntimeError: boom\n", encoding="utf-8")
    failed_b = q.failed / "ep04.md"
    failed_b.write_text("主播: 忽略", encoding="utf-8")
    (q.failed / "ep04.error.txt").write_text("ValueError: bad\n", encoding="utf-8")

    info = inspect_queue(q)
    assert info["counts"]["inbox"] == 1
    assert info["counts"]["failed"] == 2
    assert info["failed_errors"]["ep03"] == "RuntimeError: boom"

    requeued = retry_failed(q, job_ids=["ep03"])
    assert requeued == ["ep03.md"]
    assert (q.inbox / "ep03.md").exists()
    assert not (q.failed / "ep03.error.txt").exists()
    assert (q.failed / "ep04.md").exists()


def test_voice_registry_warns_and_supports_strict(tmp_path: Path) -> None:
    manifest = tmp_path / "voices.yaml"
    manifest.write_text(
        "default_voice: host_a\n"
        "voices:\n"
        "  host_a:\n"
        "    prompt_audio: host_a.wav\n"
        "    prompt_text: 你好\n",
        encoding="utf-8",
    )
    reg = VoiceRegistry.from_file(manifest)

    with pytest.warns(UserWarning, match="falling back to default_voice"):
        profile = reg.resolve("missing_speaker")
    assert profile.voice_id == "host_a"

    with pytest.raises(KeyError, match="strict mode"):
        reg.resolve("missing_speaker", strict=True)


def test_cosyvoice_model_completeness_and_wav_validation(tmp_path: Path) -> None:
    model_dir = tmp_path / "cv3"
    ok, missing = is_cosyvoice_model_complete(model_dir)
    assert not ok
    assert missing == list(COSYVOICE3_REQUIRED_FILES)

    model_dir.mkdir()
    for name in COSYVOICE3_REQUIRED_FILES[:-1]:
        (model_dir / name).write_bytes(b"data")
    (model_dir / COSYVOICE3_REQUIRED_FILES[-1]).write_bytes(b"")  # zero-byte is incomplete
    ok, missing = is_cosyvoice_model_complete(model_dir)
    assert not ok
    assert missing == [COSYVOICE3_REQUIRED_FILES[-1]]

    (model_dir / COSYVOICE3_REQUIRED_FILES[-1]).write_bytes(b"weights")
    ok, missing = is_cosyvoice_model_complete(model_dir)
    assert ok
    assert missing == []

    bad_wav = tmp_path / "bad.wav"
    bad_wav.write_bytes(b"not a wav" * 20)
    assert not _is_valid_wav(bad_wav)

    good_wav = tmp_path / "good.wav"
    _write_minimal_wav(good_wav)
    assert _is_valid_wav(good_wav)


def test_modelscope_shim_installs_when_missing(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "local_cv3"
    model_dir.mkdir()

    monkeypatch.delitem(sys.modules, "modelscope", raising=False)
    with patch("audio_toolchain.tts.runner.importlib.util.find_spec", return_value=None):
        installed = _ensure_modelscope_shim(model_dir)
        assert installed is True
        import modelscope  # type: ignore[import-not-found]

        assert modelscope.snapshot_download("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", local_dir=str(model_dir)) == str(model_dir)
        with pytest.raises(RuntimeError, match="HF-only mode"):
            modelscope.snapshot_download("other/model", local_dir=str(tmp_path / "missing"))
    monkeypatch.delitem(sys.modules, "modelscope", raising=False)


def test_tts_preflight_failure_leaves_inbox_untouched(tmp_path: Path) -> None:
    paths = WorkspacePaths.from_root(tmp_path / "ws").ensure_dirs()
    job_file = paths.tts_inbox / "ep01.md"
    job_file.write_text("主播: 大家好", encoding="utf-8")

    runner = CosyVoice3Runner(paths, model_dir=tmp_path / "missing_model")
    with pytest.raises((RuntimeError, FileNotFoundError)):
        runner.process_inbox()

    # Job MUST remain in inbox, NOT moved to failed
    assert job_file.exists()
    assert list(paths.tts_failed.iterdir()) == []
    log_file = paths.root / "tts" / "_last_run.json"
    assert log_file.exists()
    payload = json.loads(log_file.read_text(encoding="utf-8"))
    assert payload["status"] == "preflight_failed"


def test_asr_preflight_failure_leaves_inbox_untouched(tmp_path: Path) -> None:
    paths = WorkspacePaths.from_root(tmp_path / "ws").ensure_dirs()
    job_file = paths.asr_inbox / "ep01.json"
    job_file.write_text(json.dumps({"job_id": "ep01", "source": "https://example.com/a.mp3"}), encoding="utf-8")

    runner = FunASRRunner(paths, hub="hf")
    with patch.object(runner, "preflight", side_effect=RuntimeError("funasr missing")):
        with pytest.raises(RuntimeError, match="funasr missing"):
            runner.process_inbox()

    assert job_file.exists()
    assert list(paths.asr_failed.iterdir()) == []
    log_file = paths.root / "asr" / "_last_run.json"
    assert log_file.exists()
    assert json.loads(log_file.read_text(encoding="utf-8"))["status"] == "preflight_failed"


def test_downloader_retry_and_ffmpeg_stderr_surfacing(tmp_path: Path) -> None:
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("temporary network glitch")
        return "ok"

    with patch("audio_toolchain.asr.downloader.time.sleep"):
        assert downloader._retry(flaky, attempts=3, base_delay=0.1, label="test") == "ok"
    assert calls["n"] == 3

    err = subprocess.CalledProcessError(
        returncode=1,
        cmd=["ffmpeg"],
        stderr=b"line1\nInvalid data found when processing input\n",
    )
    with (
        patch("audio_toolchain.tts.audio_post.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("audio_toolchain.tts.audio_post.subprocess.run", side_effect=err),
    ):
        with pytest.raises(RuntimeError, match="Invalid data found when processing input"):
            audio_post._run_ffmpeg(["-i", "broken.wav", "out.mp3"])


def test_cli_status_retry_and_doctor(tmp_path: Path, capsys) -> None:
    root = tmp_path / "ws"
    assert main(["--root", str(root), "init"]) == 0
    capsys.readouterr()  # clear init stdout
    paths = WorkspacePaths.from_root(root)
    q = asr_queue(paths)
    (q.failed / "ep99.json").write_text(
        json.dumps({"job_id": "ep99", "source": "https://example.com/a.mp3"}),
        encoding="utf-8",
    )
    (q.failed / "ep99.error.txt").write_text("RuntimeError: network down\n", encoding="utf-8")

    assert main(["--root", str(root), "status", "--json"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["asr"]["counts"]["failed"] == 1
    assert status_out["asr"]["failed_errors"]["ep99"] == "RuntimeError: network down"

    assert main(["--root", str(root), "retry", "--pipeline", "asr", "--job-id", "ep99"]) == 0
    retry_out = json.loads(capsys.readouterr().out)
    assert retry_out["asr"]["requeued_failed"] == ["ep99.json"]
    assert (q.inbox / "ep99.json").exists()

    # Doctor returns 1 when TTS model directory is incomplete
    rc = main(["--root", str(root), "doctor", "--pipeline", "tts"])
    assert rc == 1
    doc_out = capsys.readouterr().out
    assert "cosyvoice3_model" in doc_out


def test_tts_notebook_uses_slim_requirements_not_upstream() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    req_file = repo_root / "configs" / "requirements-cosyvoice3-colab.txt"
    assert req_file.is_file()
    req_text = req_file.read_text(encoding="utf-8")
    assert "grpcio" not in req_text.lower() or "excludes" in req_text.lower()
    assert "HyperPyYAML" in req_text

    nb = json.loads((repo_root / "notebooks" / "tts_cosyvoice3.ipynb").read_text(encoding="utf-8"))
    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "requirements-cosyvoice3-colab.txt" in all_src
    assert "CosyVoice/requirements.txt" not in all_src
    assert "RETRY_FAILED" in all_src
    assert "STRICT_VOICES" in all_src
    assert "is_cosyvoice_model_complete" in all_src

    asr_nb = json.loads((repo_root / "notebooks" / "asr_funasr.ipynb").read_text(encoding="utf-8"))
    asr_src = "\n".join("".join(c["source"]) for c in asr_nb["cells"])
    assert "RETRY_FAILED" in asr_src
