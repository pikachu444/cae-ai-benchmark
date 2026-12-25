import importlib
import sys
from types import SimpleNamespace as Box

import pytest


@pytest.fixture
def phone(monkeypatch, tmp_path):
    import json

    monkeypatch.setitem(sys.modules, "install26", Box(REMOTE="cd x && python"))
    monkeypatch.setitem(sys.modules, "laptop21", Box(HOST="h", SSH=["ssh", "h"]))
    sys.modules.pop("phone38", None)
    m = importlib.import_module("phone38")
    m.BOOK = tmp_path / "book"
    yield m
    sys.modules.pop("phone38", None)


def worker(track, log):
    w = Box(ENTRY="cd x && python station.py")
    w.check_wave = lambda d: dict(claims={"k": dict(spec=dict(id="k", track=track))})
    w.submit = lambda d, a, b: log.append(w.ENTRY)
    return w


def test_other_runs_start_with_the_same_command(phone):
    log = []
    w = phone.light(worker("p1_static", log), limit_of=lambda s: 1 / 0)
    w.submit("d", 0, 0)
    assert log == ["cd x && python station.py"]


def test_phone_run_gets_the_limit_and_the_command_is_restored(phone):
    log = []
    w = phone.light(worker("p2_phone", log), limit_of=lambda s: 0.9)
    w.submit("d", 0, 0)
    assert log[0].startswith("set PYTORCH_CUDA_ALLOC_CONF=garbage") and ":0.90&& cd x" in log[0]
    assert w.ENTRY == "cd x && python station.py"


def test_a_failed_trial_does_not_stop_the_queue(phone):
    log = []

    def broken(spec):
        raise OSError

    phone.light(worker("p2_phone", log), limit_of=broken).submit("d", 0, 0)
    assert log == ["cd x && python station.py"]


def test_second_limit_then_none_and_the_choice_is_kept(phone):
    spec, calls = dict(id="a"), []

    def trial(spec, limit):
        calls.append(limit)
        return dict(fits=limit == 0.95)

    assert phone.choose_limit(spec, trial) == 0.95
    assert phone.choose_limit(spec, trial) == 0.95 and calls == [0.90, 0.95]
    assert phone.choose_limit(dict(id="b"), lambda s, m: dict(fits=False)) is None
