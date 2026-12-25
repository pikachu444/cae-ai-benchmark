"""The takeover of a running job, with the real monitor() and replies in place of the notebook."""

import importlib.util
import subprocess as sp
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as Box

import pytest
from steady38 import steady

ROOT = Path(__file__).resolve().parents[2]
WAVE = "508f"
CLAIM = dict(session="s", run_id="r", spec={}, digest="d")


@contextmanager
def nothing(*args):
    yield {}


def stub(monkeypatch, name, *names, **values):
    module = ModuleType(name)
    for n in names:
        setattr(module, n, lambda *a, **k: None)
    for n, v in values.items():
        setattr(module, n, v)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def load(monkeypatch, path):
    spec = importlib.util.spec_from_file_location("tested_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sequence(monkeypatch, tmp_path):
    folders = dict(ROOT=tmp_path, WAVES=tmp_path, CLAIMS=tmp_path, PAIR=tmp_path)
    stub(monkeypatch, "install26", ENTRY="station29.py", REMOTE="")
    paths = dict(LEDGER=tmp_path / "owners.json", OUT=tmp_path, SSH=[], O=tmp_path)
    stub(monkeypatch, "lane25", "fetch", "send", locked=nothing, **paths)
    names = "arm claim close_wave files initialize rescore safe wave_path".split()
    wave = dict(mode="main", claims={"E04": CLAIM})
    stub(
        monkeypatch,
        "ledger26",
        *names,
        CURRENT=tmp_path / "current.json",
        check_wave=lambda digest: wave,
        **folders,
    )
    monkeypatch.syspath_prepend(str(ROOT / "tools/review26"))
    module = load(monkeypatch, ROOT / "tools/review26/continuous26.py")
    module.dump(tmp_path / (WAVE + ".launch-0"), dict(boot=42))
    module.time = Box(sleep=lambda s: None)
    module.ensure_sent = lambda refs: None
    module.files = lambda wave: []
    module.starts = []
    module.submit = lambda *a: module.starts.append(a)
    module.finalize = lambda digest, terminal: dict(failure=dict(block=False), got=terminal)
    monkeypatch.setattr("steady38.time", Box(sleep=lambda s: None))
    return module


def reply(terminal=None):
    job = dict(session="s", run_id="r", spec={}, manifest="d", started=1)
    return dict(
        wave=WAVE,
        known=True,
        boot=42,
        active=not terminal,
        resumable=True,
        states={"E04": dict(job=job)},
        terminal=terminal,
    )


def denied():
    return sp.CalledProcessError(1, "status")


def answers(sequence, *items):
    todo = list(items)

    def inspect(digest):
        item = todo.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    sequence.inspect = inspect
    return todo


def test_the_plain_monitor_stops_on_a_locked_file(sequence):
    answers(sequence, reply(), denied(), reply({"results": {}}))
    with pytest.raises(sp.CalledProcessError):
        sequence.monitor(WAVE)


def test_a_locked_file_is_read_again_without_a_second_start(sequence):
    todo = answers(sequence, reply(), denied(), denied(), reply({"results": {}}))
    assert steady(sequence).monitor(WAVE) == {"results": {}}
    assert not todo and not sequence.starts


def test_a_lasting_error_still_stops(sequence):
    todo = answers(sequence, *[denied()] * 9)
    with pytest.raises(sp.CalledProcessError):
        steady(steady(sequence)).inspect(WAVE)
    assert len(todo) == 3


def test_a_lost_connection_is_left_to_the_monitor(sequence):
    todo = answers(sequence, sp.CalledProcessError(255, "ssh"), reply())
    with pytest.raises(sp.CalledProcessError):
        steady(sequence).inspect(WAVE)
    assert len(todo) == 1


@pytest.fixture
def cycles(monkeypatch, tmp_path, sequence):
    lane = dict(wave=WAVE, failure=dict(block=False))
    book = dict(continuous26=lane, output38={})
    waves = [WAVE, None]
    r = Box(sequence=sequence, ledger=Box(claim=lambda: waves.pop(0)))
    stub(monkeypatch, "laptop21", HOST="h", SSH=[])
    stub(monkeypatch, "compare37")
    stub(monkeypatch, "lane36")
    stub(monkeypatch, "guard34", D=tmp_path, mutex=nothing)
    stub(monkeypatch, "lane25", O=tmp_path, locked=nothing)
    settings = dict(BOOK=tmp_path, EXAMPLES=[], PLAN=0, ROOT=tmp_path, SUB=0)
    stub(monkeypatch, "revision36", "validate", configure=lambda: r, **settings)
    stub(monkeypatch, "rollout37", "fresh", "replacement")
    stub(monkeypatch, "rollout38", "application", D=tmp_path, Equal=object)
    module = load(monkeypatch, ROOT / "tools/review38/cycles38.py")
    module.rd = lambda path: book
    module.lane, module.waves = lane, waves
    (tmp_path / "closure.json").write_text("{}")
    return module


def test_parent_collects_the_job_left_by_a_dead_dispatcher(cycles, sequence):
    todo = answers(sequence, reply(), denied(), reply({"results": {}}))
    cycles.parent()
    assert not todo and not cycles.waves and not sequence.starts


def test_parent_still_refuses_a_blocked_book(cycles):
    cycles.lane["failure"]["block"] = True
    with pytest.raises(AssertionError):
        cycles.parent()


def test_check_only_inspects_the_book_of_a_switched_model(cycles, monkeypatch, capsys):
    """Its old jobs are closed, so planning the switch again would report false trouble."""
    seen = []
    book = dict(
        jobs={},
        model_hold={},
        held=[],
        continuous26=dict(wave=None, failure=dict(block=False)),
        output38={m: dict(revision="d") for m in cycles.RATES},
    )
    cycles.rd = lambda path: book
    cycles.compare = Box(guard=lambda: book)
    cycles.Equal = lambda model: Box(safe=lambda: seen.append(model))
    monkeypatch.setattr(cycles, "dynamic", lambda *a: pytest.fail("planned again"))
    cycles.check()
    assert seen == list(cycles.RATES)
    assert capsys.readouterr().out.count("already switched") == len(seen)
