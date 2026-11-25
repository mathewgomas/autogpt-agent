from agent import compact_message_history


def test_compact_message_history_preserves_head_and_recent_turns():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
    ] + [
        {"role": "tool", "content": f"turn-{i}-" + ("x" * 1200)}
        for i in range(10)
    ]
    compacted = compact_message_history(msgs, keep_recent=4, max_old_chars=200)
    assert len(compacted) == len(msgs)
    assert compacted[0]["content"] == "sys"
    assert compacted[1]["content"] == "goal"
    # Older tool messages are compacted
    assert "[compacted " in compacted[2]["content"]
    assert len(compacted[2]["content"]) < 300
    # Recent 4 messages remain full fidelity
    assert len(compacted[-1]["content"]) > 1200
    assert "[compacted " not in compacted[-4]["content"]
