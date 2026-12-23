from pathlib import Path

from audio_toolchain.tts.script_parser import parse_markdown_script, parse_tts_script


def test_parse_markdown_script_full_features() -> None:
    md = """---
job_id: ep_test
title: 测试对谈
speaker_voices:
  主播: host_a
  嘉宾: guest_b
post:
  output_format: wav
  default_pause_ms: 300
  speaker_change_pause_ms: 600
---

# 忽略已设置的标题

主播 [轻松热情]: 大家好！
嘉宾：嗨，很高兴来到这里。
[pause: 900]
继续补充一句话。
主播: 那我们开始吧。
"""
    script = parse_markdown_script(md)
    assert script.job_id == "ep_test"
    assert script.title == "测试对谈"
    assert script.post.output_format == "wav"
    assert len(script.segments) == 3

    assert script.segments[0].speaker == "主播"
    assert script.segments[0].voice == "host_a"
    assert script.segments[0].instruct == "轻松热情"
    assert script.segments[0].pause_after_ms == 600

    assert script.segments[1].speaker == "嘉宾"
    assert script.segments[1].voice == "guest_b"
    assert script.segments[1].pause_after_ms == 900
    assert "继续补充一句话。" in script.segments[1].text


def test_parse_example_configs() -> None:
    root = Path(__file__).resolve().parent.parent
    s_yaml = parse_tts_script(root / "configs" / "tts_script.example.yaml")
    s_md = parse_tts_script(root / "configs" / "tts_script.example.md")
    assert len(s_yaml.segments) >= 2
    assert len(s_md.segments) >= 2
