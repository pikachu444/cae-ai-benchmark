from types import SimpleNamespace as Box

import pytest
from steady38 import steady


def worker(tmp_path, last, fail):
    (tmp_path / "d.0.log").write_text("Traceback\n" + last + "\n")
    calls = []

    def monitor(digest):
        calls.append(digest)
        if len(calls) <= fail:
            raise RuntimeError("supervisor exit 1, no terminal receipt")
        return "terminal"

    w = Box(inspect=lambda d: None, monitor=monitor, WAVES=tmp_path)
    return steady(steady(w)), calls


def test_a_file_clash_resumes_the_same_run(tmp_path):
    w, calls = worker(tmp_path, r"PermissionError: [Errno 13] Permission denied: 'x\\state.json'", 1)
    assert w.monitor("d") == "terminal" and calls == ["d", "d"]


def test_it_does_not_try_for_ever(tmp_path):
    w, calls = worker(tmp_path, r"PermissionError: [Errno 13] Permission denied: 'x\\state.json'", 99)
    with pytest.raises(RuntimeError):
        w.monitor("d")
    assert len(calls) == 6


def test_any_other_exit_still_stops(tmp_path):
    w, calls = worker(tmp_path, "AssertionError", 1)
    with pytest.raises(RuntimeError):
        w.monitor("d")
    assert calls == ["d"]
