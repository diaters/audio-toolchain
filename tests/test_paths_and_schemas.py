from pathlib import Path

import pytest

from audio_toolchain.paths import WorkspacePaths
from audio_toolchain.schemas import ASRJob, VoiceRegistry


def test_workspace_ensure_dirs(tmp_path: Path) -> None:
    paths = WorkspacePaths.from_root(tmp_path / "drive").ensure_dirs()
    for d in paths.all_dirs():
        assert d.is_dir()
    assert paths.voices_manifest() == paths.tts_voices / "voices.yaml"
    assert paths.default_hotwords_file() == paths.hotwords / "hotwords.txt"


def test_asr_job_from_audio_and_json(tmp_path: Path) -> None:
    audio = tmp_path / "episode1.mp3"
    audio.write_bytes(b"fake")
    job_audio = ASRJob.from_file(audio)
    assert job_audio.job_id == "episode1"
    assert not job_audio.is_url

    job_url = ASRJob.from_dict(
        {
            "job_id": "ep_url",
            "url": "https://example.com/a.mp3",
            "speaker_map": {"spk_0": "主播"},
        }
    )
    assert job_url.is_url
    assert job_url.speaker_map["spk_0"] == "主播"

    with pytest.raises(ValueError):
        ASRJob.from_dict({})


def test_voice_registry_resolve(tmp_path: Path) -> None:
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
    assert reg.resolve("host_a").prompt_audio == "host_a.wav"
    assert reg.resolve("unknown_falls_back_to_default").voice_id == "host_a"
