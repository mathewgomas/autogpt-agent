"""Tests for the M8 benchmark experiment harness."""
from m8_runner import MARKER, extract_summary


def test_marker_after_turn_heading_but_before_first_action_passes():
    stdout = (
        "── Turn 1/30 Reasoning & Planning... ──\n"
        f"{MARKER}\n"
        "Action: run_command(pytest)\n"
    )

    result = extract_summary(stdout, "")

    assert result["turn_1_lines"] == [1]
    assert result["marker_lines"] == [2]
    assert result["action_lines"] == [3]
    assert result["marker_before_first_action"] is True


def test_marker_after_first_action_does_not_pass():
    stdout = (
        "── Turn 1/30 Reasoning & Planning... ──\n"
        "Action: run_command(pytest)\n"
        f"{MARKER}\n"
    )

    result = extract_summary(stdout, "")

    assert result["marker_lines"] == [3]
    assert result["action_lines"] == [2]
    assert result["marker_before_first_action"] is False


def test_repr_bytes_output_is_normalized_before_line_parsing():
    original = f"Turn 1/30\n{MARKER}\nAction: run_command(pytest)\n"
    repr_bytes = repr(original.encode("utf-8"))

    result = extract_summary(repr_bytes, "")

    assert result["turn_1_lines"] == [1]
    assert result["marker_lines"] == [2]
    assert result["action_lines"] == [3]
