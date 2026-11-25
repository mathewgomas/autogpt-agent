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
