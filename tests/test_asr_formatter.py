from pathlib import Path

from audio_toolchain.asr.formatter import (
    format_markdown,
    format_srt,
    format_timestamp_ms,
    parse_funasr_result,
)
from audio_toolchain.asr.runner import load_hotwords


def test_format_timestamp_ms() -> None:
    assert format_timestamp_ms(0) == "00:00"
    assert format_timestamp_ms(65_000) == "01:05"
    assert format_timestamp_ms(3_661_250) == "01:01:01"
    assert format_timestamp_ms(3_661_250, srt=True) == "01:01:01,250"


def test_parse_funasr_result_merges_and_formats() -> None:
    raw = [
        {
            "text": "大家好。欢迎收听。我是嘉宾。",
            "sentence_info": [
                {"spk": 0, "start": 0, "end": 1200, "text": "大家好。"},
                {"spk": 0, "start": 1400, "end": 2600, "text": "欢迎收听。"},
                {"spk": 1, "start": 3000, "end": 4500, "text": "我是嘉宾。"},
            ],
        }
    ]
    doc = parse_funasr_result(
        raw,
        job_id="ep1",
        title="测试播客",
        source="ep1.mp3",
        speaker_map={"spk_0": "主播", "spk_1": "嘉宾"},
    )
    assert len(doc.segments) == 2
    assert doc.segments[0].speaker == "主播"
    assert doc.segments[0].text == "大家好。 欢迎收听。"
    assert doc.segments[1].speaker == "嘉宾"

    md = format_markdown(doc)
    assert "# 测试播客" in md
    assert "**[00:00] 主播:**" in md
    assert "**[00:03] 嘉宾:**" in md

    srt = format_srt(doc)
    assert "00:00:00,000 --> 00:00:02,600" in srt
    assert "[嘉宾] 我是嘉宾。" in srt


def test_load_hotwords_dedup(tmp_path: Path) -> None:
    hw = tmp_path / "hotwords.txt"
    hw.write_text("# comment\nFunASR\nCosyVoice\nFunASR\n", encoding="utf-8")
    assert load_hotwords(hw, ["CosyVoice", "CAM++"]) == "FunASR CosyVoice CAM++"
