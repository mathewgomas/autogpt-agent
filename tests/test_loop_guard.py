from agent import check_redundant_file_read, detect_reasoning_loop


def test_detect_reasoning_loop_flags_oscillating_diagnosis():
    history = []
    t1 = (
        "Wait, I think I see the issue now. In storage.py, get_or_create checks now - rec.updated_at >= self.idle_ttl, "
        "which evicts the bucket at exact boundary t=10.0, whereas limiter.py uses rec.last_ts for refill elapsed time."
    )
    t2 = (
        "Wait, I think I finally understand. In storage.py, get_or_create checks now - rec.updated_at >= self.idle_ttl, "
        "which evicts the bucket at exact boundary t=10.0, whereas limiter.py uses rec.last_ts for refill elapsed time."
    )
    assert detect_reasoning_loop(history, t1) is False
    history.append(" ".join(t1.split()))
    assert detect_reasoning_loop(history, t2) is True


def test_check_redundant_file_read_blocks_third_read_until_file_changes(tmp_path):
    target = tmp_path / "storage.py"
    target.write_text("class BucketStore:\n    pass\n", encoding="utf-8")
    counts = {}

    assert check_redundant_file_read(counts, target, max_reads=2) is None
    assert check_redundant_file_read(counts, target, max_reads=2) is None
    blocked = check_redundant_file_read(counts, target, max_reads=2)
    assert blocked is not None
    assert "Loop Guard:" in blocked

    # Modifying the file updates its sha256 digest and resets the read budget
    target.write_text("class BucketStore:\n    def save(self): pass\n", encoding="utf-8")
    assert check_redundant_file_read(counts, target, max_reads=2) is None


def test_detect_reasoning_loop_flags_intra_turn_paragraph_stutter():
    para = (
        "Wait, I think I see the issue now. The problem is that remaining() calls get_or_create() "
        "which updates updated_at to 100.0 instead of preserving the existing timestamp."
    )
    stuttered = "\n\n".join([para] * 4)
    assert detect_reasoning_loop([], stuttered) is True



def _make_mock_response(content=None, tool_calls=None):
    from types import SimpleNamespace
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, role="assistant")
    msg.model_dump = lambda **_: {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in (tool_calls or [])
        ] or None,
    }
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )


def _install_loop_fakes(monkeypatch, tmp_path, scripted_replies):
    from types import SimpleNamespace
    import agent

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "limiter.py").write_text("def allow():\n    return False\n", encoding="utf-8")
    (workspace / "test_limiter.py").write_text("from limiter import allow\ndef test_ok():\n    assert allow()\n", encoding="utf-8")

    calls = {"n": 0}
    replies = list(scripted_replies)

    def fake_create(**kwargs):
        idx = min(calls["n"], len(replies) - 1)
        calls["n"] += 1
        item = replies[idx]
        return item if not isinstance(item, str) else _make_mock_response(content=item)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    answers = iter(["Fix allow() in limiter.py so pytest passes.", str(workspace)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent.Prompt, "ask", lambda *a, **k: next(answers))
    monkeypatch.setattr(agent.Confirm, "ask", lambda *a, **k: False)
    monkeypatch.setattr(agent, "OpenAI", lambda *a, **k: client)
    monkeypatch.setattr(agent, "save_memory", lambda *a, **k: None)
    return calls


def test_loop_guard_aborts_after_three_repeated_reasoning_cycles(monkeypatch, tmp_path):
    import agent

    repeated = (
        "Wait, I think I see the issue now. In storage.py, get_or_create checks now - rec.updated_at >= self.idle_ttl, "
        "which evicts the bucket at exact boundary t=10.0, whereas limiter.py uses rec.last_ts for refill elapsed time."
    )
    calls = _install_loop_fakes(monkeypatch, tmp_path, [repeated] * 10)
    agent.run_coding_agent()
    # Turn 1 seeds recent_reasoning_history; Turns 2, 3, 4 hit Loop Guard (3rd aborts) -> 4 calls total
    assert calls["n"] == 4


def test_loop_guard_resets_after_progress(monkeypatch, tmp_path):
    import agent

    repeated = (
        "Wait, I think I see the issue now. In storage.py, get_or_create checks now - rec.updated_at >= self.idle_ttl, "
        "which evicts the bucket at exact boundary t=10.0, whereas limiter.py uses rec.last_ts for refill elapsed time."
    )
    novel = (
        "Actually, BucketStore.save() receives now=now from TenantLimiter.allow() but discards it without updating "
        "record.updated_at, causing active tenants to expire prematurely."
    )
    from types import SimpleNamespace
    tool_call = SimpleNamespace(
        id="call_read_1",
        type="function",
        function=SimpleNamespace(name="read_file", arguments='{"path": "limiter.py"}'),
    )
    turns = [
        _make_mock_response(content=repeated),                        # Turn 1: seeds history (streak=0)
        _make_mock_response(content=repeated),                        # Turn 2: loop 1 (streak=1)
        _make_mock_response(content=repeated),                        # Turn 3: loop 2 (streak=2)
        _make_mock_response(content=novel, tool_calls=[tool_call]),   # Turn 4: tool progress resets streak=0
        _make_mock_response(content=repeated),                        # Turn 5: loop 1 again (streak=1, must NOT abort yet)
        _make_mock_response(content=repeated),                        # Turn 6: loop 2 again (streak=2)
        _make_mock_response(content=repeated),                        # Turn 7: loop 3 -> aborts at 7 calls
        _make_mock_response(content=repeated),
    ]
    calls = _install_loop_fakes(monkeypatch, tmp_path, turns)
    agent.run_coding_agent()
    assert calls["n"] == 7


def test_detect_repetitive_reasoning_block_catches_single_paragraph_sentence_loop():
    from agent import detect_repetitive_reasoning_block, detect_reasoning_loop

    degenerated = (
        "I see the issue now. "
        + "Let me check if the issue is that get_or_create is being called in remaining() which doesn't update last_ts when now < rec.last_ts. But I already added that logic. "
        * 12
    )
    assert detect_repetitive_reasoning_block(degenerated) is True
    assert detect_reasoning_loop([], degenerated) is True


def test_detect_repetitive_reasoning_block_allows_normal_structured_diagnosis():
    from agent import detect_repetitive_reasoning_block

    normal = (
        "1. `BucketStore.get_or_create` evicts records when `(now - rec.updated_at) >= self.idle_ttl` instead of strictly `>`.\n"
        "2. `BucketStore.save` accepts `now: Optional[float] = None` but never updates `record.updated_at = float(now)`.\n"
        "3. `TenantLimiter.allow` must clamp negative elapsed time to 0.0 and cap refilled tokens at `float(self.capacity)`."
    )
    assert detect_repetitive_reasoning_block(normal) is False


def test_update_non_mutating_streak_increments_and_resets():
    from agent import update_non_mutating_streak

    streak = 0
    streak = update_non_mutating_streak(streak, False)
    streak = update_non_mutating_streak(streak, False)
    streak = update_non_mutating_streak(streak, False)
    assert streak == 3
    streak = update_non_mutating_streak(streak, True)
    assert streak == 0
