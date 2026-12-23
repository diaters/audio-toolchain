import json
from pathlib import Path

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


def test_notebooks_are_valid_nbformat() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    for nb_name in ("asr_funasr.ipynb", "tts_cosyvoice3.ipynb"):
        nb_path = repo_root / "notebooks" / nb_name
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
