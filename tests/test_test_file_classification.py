from pathlib import Path

from agent import failing_test_source, is_test_file


def test_workspace_under_test_directory_is_not_misclassified(tmp_path):
    root = tmp_path / "test" / "proj"
    (root / "app").mkdir(parents=True)
    impl = root / "app" / "limiter.py"
    impl.write_text("x = 1\n", encoding="utf-8")
    assert is_test_file(impl, root) is False
    assert is_test_file(root / "tests" / "test_limiter.py", root) is True


def test_cwd_is_used_when_no_root_is_given(tmp_path, monkeypatch):
    root = tmp_path / "tests" / "proj"
    root.mkdir(parents=True)
    root = root.resolve()
    monkeypatch.chdir(root)
    assert is_test_file(root / "app.py") is False


def test_relative_paths_and_markers_are_still_classified():
    for p in ("tests/test_a.py", "pkg/test_b.py", "pkg/b_test.py", "conftest.py",
              "test/helper.py", "pkg/tests/x.py"):
        assert is_test_file(Path(p)) is True, p
    for p in ("app/limiter.py", "pkg/contest.py", "testing_utils/x.py"):
        assert is_test_file(Path(p)) is False, p


def test_absolute_paths_outside_the_root_keep_the_old_behaviour(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    assert is_test_file(tmp_path / "tests" / "x.py", root) is True


def test_failing_test_source_handles_class_based_and_parametrized_headings(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_io.py").write_text(
        "class TestWriter:\n"
        "    def test_load(self):\n"
        "        assert 1 == 2\n"
        "\n"
        "def test_param(x=1):\n"
        "    assert x == 2\n",
        encoding="utf-8",
    )
    body = failing_test_source(str(tmp_path), "____ TestWriter.test_load ____\n")
    assert body.startswith("    def test_load(self):") and "assert 1 == 2" in body
    assert "def test_param" in failing_test_source(str(tmp_path), "____ test_param[1-2] ____\n")
