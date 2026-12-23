import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from audio_toolchain.cli import main


def test_cli_init_new_asr_and_validate_tts(tmp_path: Path, capsys) -> None:
    root = tmp_path / "workspace"
    assert main(["--root", str(root), "init"]) == 0
    assert (root / "asr" / "inbox").is_dir()
    assert (root / "tts" / "voices" / "voices.yaml").is_file()

    assert (
        main(
            [
                "--root",
                str(root),
                "new-asr",
                "--job-id",
                "demo01",
                "--source",
                "https://example.com/demo01.mp3",
                "--speaker",
                "spk_0=主播",
                "--srt",
            ]
        )
        == 0
    )
    job_file = root / "asr" / "inbox" / "demo01.json"
    assert job_file.is_file()
    data = json.loads(job_file.read_text(encoding="utf-8"))
    assert data["output_srt"] is True
    assert data["speaker_map"] == {"spk_0": "主播"}

    repo_root = Path(__file__).resolve().parent.parent
    rc = main(
        [
            "validate-tts",
            str(repo_root / "configs" / "tts_script.example.md"),
            "--voices",
            str(repo_root / "configs" / "voices.example.yaml"),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "OK: ep001_md_demo" in out


def test_cli_asr_single_job_url_and_job_file(tmp_path: Path, capsys) -> None:
    root = tmp_path / "ws"
    out_dir = tmp_path / "out_asr"
    hw_file = tmp_path / "extra_hw.txt"
    hw_file.write_text("# comment\nColabSSH\nFunASR\n", encoding="utf-8")

    fake_runner = MagicMock()
    fake_runner.run_job.return_value = {
        "json": out_dir / "ep_url.json",
        "markdown": out_dir / "ep_url.md",
        "srt": out_dir / "ep_url.srt",
    }

    with patch("audio_toolchain.asr.runner.FunASRRunner", return_value=fake_runner):
        rc = main(
            [
                "--root",
                str(root),
                "asr",
                "https://example.com/ep_url.mp3",
                "--job-id",
                "ep_url",
                "--title",
                "URL测试",
                "--speaker",
                "spk_0=主播",
                "--srt",
                "--hotwords-file",
                str(hw_file),
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["job_id"] == "ep_url"
    assert payload["status"] == "done"
    fake_runner.preflight.assert_called_once_with(load_model=True, enable_diarization=True)
    job_arg = fake_runner.run_job.call_args.args[0]
    assert job_arg.source == "https://example.com/ep_url.mp3"
    assert job_arg.speaker_map == {"spk_0": "主播"}
    assert job_arg.output_srt is True
    assert job_arg.hotwords == ["ColabSSH", "FunASR"]
    assert fake_runner.run_job.call_args.kwargs["output_dir"] == out_dir.resolve()

    # JSON job file input with CLI override
    job_file = tmp_path / "my_job.json"
    job_file.write_text(
        json.dumps(
            {
                "job_id": "file_job",
                "source": "https://example.com/file.mp3",
                "speaker_map": {"spk_0": "Host"},
            }
        ),
        encoding="utf-8",
    )
    fake_runner.reset_mock()
    fake_runner.run_job.return_value = {"markdown": out_dir / "file_job.md"}
    with patch("audio_toolchain.asr.runner.FunASRRunner", return_value=fake_runner):
        rc = main(
            [
                "--root",
                str(root),
                "asr",
                str(job_file),
                "--no-diarization",
                "--speaker",
                "spk_1=Guest",
            ]
        )
    assert rc == 0
    job_arg = fake_runner.run_job.call_args.args[0]
    assert job_arg.job_id == "file_job"
    assert job_arg.enable_diarization is False
    assert job_arg.speaker_map == {"spk_0": "Host", "spk_1": "Guest"}


def test_cli_tts_single_job(tmp_path: Path, capsys) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    root = tmp_path / "ws"
    out_dir = tmp_path / "out_tts"
    script_path = repo_root / "configs" / "tts_script.example.md"
    voices_path = repo_root / "configs" / "voices.example.yaml"

    fake_runner = MagicMock()
    fake_runner.run_script.return_value = {
        "audio": out_dir / "ep001_md_demo.mp3",
        "script": out_dir / "ep001_md_demo.script.json",
    }

    with patch("audio_toolchain.tts.runner.CosyVoice3Runner", return_value=fake_runner):
        rc = main(
            [
                "--root",
                str(root),
                "tts",
                str(script_path),
                "--voices",
                str(voices_path),
                "--output-dir",
                str(out_dir),
                "--strict-voices",
            ]
        )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["job_id"] == "ep001_md_demo"
    assert payload["status"] == "done"
    fake_runner.preflight.assert_called_once_with(load_model=True, voices_manifest=voices_path.resolve())
    assert fake_runner.run_script.call_args.kwargs["output_dir"] == out_dir.resolve()
    assert fake_runner.run_script.call_args.kwargs["voices_dir"] == voices_path.resolve().parent
