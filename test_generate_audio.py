import tempfile
import os

import pytest
import torch

import generate_audio as ga


def write_script(content):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    f.write(content)
    f.close()
    return f.name


# --- validate_path_within_project / validate_plain_name ---

def test_validate_path_within_project_allows_subdir():
    ga.validate_path_within_project("output/test.wav", "ctx")  # should not raise


def test_validate_path_within_project_allows_plain_name():
    ga.validate_path_within_project("test.wav", "ctx")  # should not raise


def test_validate_path_within_project_rejects_traversal():
    with pytest.raises(SystemExit):
        ga.validate_path_within_project("../evil.wav", "ctx")


def test_validate_path_within_project_rejects_absolute():
    with pytest.raises(SystemExit):
        ga.validate_path_within_project("/etc/evil.wav", "ctx")


def test_validate_plain_name_rejects_slash():
    with pytest.raises(SystemExit):
        ga.validate_plain_name("Sar/ah", "ctx")


def test_validate_plain_name_allows_plain():
    ga.validate_plain_name("Sarah", "ctx")  # should not raise


# --- parse_speaker_tag ---

def test_parse_speaker_tag_no_brackets():
    name, overrides = ga.parse_speaker_tag("Sarah", 1)
    assert name == "Sarah"
    assert overrides == {}


def test_parse_speaker_tag_named_emotion():
    name, overrides = ga.parse_speaker_tag("Sarah [excited]", 1)
    assert name == "Sarah"
    assert overrides == ga.EMOTION_PRESETS["excited"]


def test_parse_speaker_tag_raw_override():
    name, overrides = ga.parse_speaker_tag("Sarah [exaggeration=1.0]", 1)
    assert name == "Sarah"
    assert overrides == {"exaggeration": 1.0}


def test_parse_speaker_tag_mixed_raw_wins_conflict():
    name, overrides = ga.parse_speaker_tag("Sarah [excited, exaggeration=0.1]", 1)
    assert name == "Sarah"
    assert overrides["exaggeration"] == 0.1  # raw override beats the preset's value
    assert overrides["temperature"] == ga.EMOTION_PRESETS["excited"]["temperature"]


def test_parse_speaker_tag_unknown_tag_warns_not_fatal(capsys):
    name, overrides = ga.parse_speaker_tag("Sarah [madeup]", 1)
    assert name == "Sarah"
    assert overrides == {}
    assert "unknown tag" in capsys.readouterr().out


def test_parse_speaker_tag_invalid_float_exits():
    with pytest.raises(SystemExit):
        ga.parse_speaker_tag("Sarah [exaggeration=notanumber]", 1)


# --- parse_output_line ---

def test_parse_output_line_default_is_stitched():
    name, modes = ga.parse_output_line("conversation.wav")
    assert name == "conversation.wav"
    assert modes == {"stitched"}


def test_parse_output_line_appends_wav_extension():
    name, modes = ga.parse_output_line("conversation")
    assert name == "conversation.wav"


def test_parse_output_line_individual_only():
    name, modes = ga.parse_output_line("out.wav [individual]")
    assert modes == {"individual"}


def test_parse_output_line_individual_and_stitched():
    name, modes = ga.parse_output_line("out.wav [individual, stitched]")
    assert modes == {"individual", "stitched"}


def test_parse_output_line_both_keyword():
    name, modes = ga.parse_output_line("out.wav [both]")
    assert modes == {"individual", "stitched"}


def test_parse_output_line_unknown_flag_falls_back_to_stitched(capsys):
    name, modes = ga.parse_output_line("out.wav [bogus]")
    assert modes == {"stitched"}
    assert "unknown OUTPUT flag" in capsys.readouterr().out


def test_parse_output_line_allows_subdir():
    name, modes = ga.parse_output_line("output/out.wav")
    assert name == "output/out.wav"


def test_parse_output_line_rejects_traversal():
    with pytest.raises(SystemExit):
        ga.parse_output_line("../evil.wav")


# --- stitch ---

def test_stitch_concatenates_with_pause_between():
    pause = torch.zeros(1, 4)
    a = torch.ones(1, 2)
    b = torch.ones(1, 3) * 2
    result = ga.stitch([a, b], pause)
    assert result.shape == (1, 2 + 4 + 3)


def test_stitch_single_item_no_pause():
    pause = torch.zeros(1, 4)
    a = torch.ones(1, 2)
    result = ga.stitch([a], pause)
    assert result.shape == (1, 2)


# --- parse_script (integration) ---

VALID_SCRIPT = """OUTPUT: output/test.wav [individual, stitched]

VOICES:
Sarah = voice_samples/sarah.wav

SCRIPT:
Sarah [excited]: Hello there!
"""


def test_parse_script_valid():
    path = write_script(VALID_SCRIPT)
    try:
        voices, lines, output_name, output_modes = ga.parse_script(path)
        assert voices == {"Sarah": "voice_samples/sarah.wav"}
        assert lines == [("Sarah", "Hello there!", ga.EMOTION_PRESETS["excited"])]
        assert output_name == "output/test.wav"
        assert output_modes == {"individual", "stitched"}
    finally:
        os.unlink(path)


def test_parse_script_malformed_voices_line_exits():
    path = write_script("""OUTPUT: test.wav

VOICES:
Sarah voice_samples/sarah.wav

SCRIPT:
Sarah: hi
""")
    try:
        with pytest.raises(SystemExit):
            ga.parse_script(path)
    finally:
        os.unlink(path)


def test_parse_script_malformed_script_line_exits():
    path = write_script("""OUTPUT: test.wav

VOICES:
Sarah = voice_samples/sarah.wav

SCRIPT:
Sarah hi with no colon
""")
    try:
        with pytest.raises(SystemExit):
            ga.parse_script(path)
    finally:
        os.unlink(path)


def test_parse_script_speaker_with_slash_exits():
    path = write_script("""OUTPUT: test.wav

VOICES:
Sar/ah = voice_samples/sarah.wav

SCRIPT:
Sar/ah: hi
""")
    try:
        with pytest.raises(SystemExit):
            ga.parse_script(path)
    finally:
        os.unlink(path)


def test_parse_script_output_path_traversal_exits():
    path = write_script("""OUTPUT: ../evil.wav

VOICES:
Sarah = voice_samples/sarah.wav

SCRIPT:
Sarah: hi
""")
    try:
        with pytest.raises(SystemExit):
            ga.parse_script(path)
    finally:
        os.unlink(path)
