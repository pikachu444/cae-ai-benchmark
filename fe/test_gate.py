import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate

GOOD = dict(
    termination="normal", negative_volume=False, energy_error_full=0.02,
    hg_ratio=0.0, part_he_ratio=0.001, dt_drop=2.0, passed=True, reason="",
)  # fmt: skip


def test_good_run_passes():
    assert gate.judge_crash(GOOD) == []


@pytest.mark.parametrize(
    "change",
    [
        dict(termination="abnormal"), dict(negative_volume=True), dict(negative_volume=None),
        dict(energy_error_full=0.05), dict(energy_error_full=None), dict(energy_error_full=float("nan")),
        dict(hg_ratio=0.1), dict(part_he_ratio=None), dict(dt_drop=10), dict(passed=False, reason="x"),
    ],
)  # fmt: skip
def test_each_failure_or_gap_is_refused(change):
    assert len(gate.judge_crash(dict(GOOD, **change))) == 1


def test_run_that_only_passes_up_to_the_stop_is_refused():
    late = dict(GOOD, energy_error=0.01, energy_error_window=0.01, energy_error_full=0.2)
    assert gate.judge_crash(late)


def test_empty_folder_is_refused(tmp_path):
    with pytest.raises(gate.QualityError):
        gate.crash(tmp_path)


REGULAR = np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.75**0.5, 0], [0.5, 12**-0.5, (2 / 3) ** 0.5]])


def test_sicn_is_one_for_regular_and_negative_for_inverted():
    assert gate.sicn(REGULAR) == pytest.approx(1)
    assert gate.sicn(REGULAR[[0, 2, 1, 3]]) < 0
    flat = REGULAR * [1, 1, 0]
    assert gate.sicn(flat) == 0
    assert 0 < gate.sicn(REGULAR * [1, 1, 0.01]) < 0.03


def deck(path, height=1.0, force=1.0, kind="C3D10"):
    corner = REGULAR * [1, 1, height]
    pairs = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    nodes = [*corner, *((corner[a] + corner[b]) / 2 for a, b in pairs)]
    text = "*NODE\n" + "".join(f"{i + 11}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(nodes))
    text += f"*ELEMENT,TYPE={kind},ELSET=PLATE\n1, " + ", ".join(str(i) for i in range(11, 19)) + ",\n19, 20\n"
    text += f"*STEP\n*STATIC\n*CLOAD\n11, 3, {-force}\n12, 3, {-force}\n*END STEP\n"
    path.write_text(text)
    log = path.with_suffix(".log")
    log.write_text("Job finished\n")
    return path, log


def test_static_deck(tmp_path):
    result = gate.static(*deck(tmp_path / "a.inp"), nominal=2)
    assert result["min_sicn"]["PLATE"] == pytest.approx(1) and result["load"] == -2
    with pytest.raises(gate.QualityError, match="force"):
        gate.static(*deck(tmp_path / "b.inp", force=0.9), nominal=2)
    with pytest.raises(gate.QualityError, match="not covered"):
        gate.static(*deck(tmp_path / "c.inp", kind="C3D4"))


def test_poor_element_needs_a_measured_small_effect(tmp_path):
    files = deck(tmp_path / "a.inp", height=0.01)
    for effect in (None, 0.2, float("nan")):
        with pytest.raises(gate.QualityError, match="SICN"):
            gate.static(*files, resolve_diff_pct=effect)
    gate.static(*files, resolve_diff_pct=0.01)
    with pytest.raises(gate.QualityError, match="inverted"):
        gate.static(*deck(tmp_path / "b.inp", height=-1), resolve_diff_pct=0.0)


@pytest.mark.parametrize("text", ["", "Job finished\n*ERROR in x\n"])
def test_solver_log_is_checked(tmp_path, text):
    path, log = deck(tmp_path / "a.inp")
    log.write_text(text)
    with pytest.raises(gate.QualityError):
        gate.static(path, log)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, gate.FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_ledger_blocks_missing_failed_and_changed(tmp_path):
    result = tmp_path / "result"
    result.write_text("a")
    book = write(
        tmp_path / "q.csv",
        [
            dict(run_id="A", purpose="data", passed=True, sha256=gate.digest(result)),
            dict(run_id="B", purpose="data", passed=False, note="energy"),
        ],
    )
    assert gate.require(["A"], files={"A": result}, path=book) == 1
    for ids, purpose in ((["A", "B"], "data"), (["C"], "data"), (["A"], "maximum")):
        with pytest.raises(gate.QualityError):
            gate.require(ids, purpose, path=book)
    result.write_text("b")
    with pytest.raises(gate.QualityError, match="differs"):
        gate.require(["A"], files={"A": result}, path=book)


def test_repeated_record_is_refused(tmp_path):
    row = dict(run_id="A", purpose="data", passed=True)
    with pytest.raises(gate.QualityError):
        gate.ledger(write(tmp_path / "q.csv", [row, row]))


def test_recorded_values_agree_with_the_rule():
    records = gate.ledger()
    assert len(records) > 2000
    for r in records.values():
        if r["kind"] == "crash" and r["passed"] == "True":
            assert float(r["energy_error"]) < gate.ENERGY and float(r["part_hourglass"]) < gate.HOURGLASS
            assert float(r["hourglass"]) < gate.HOURGLASS and float(r["dt_drop"]) < gate.STEP_DROP
        elif r["passed"] == "True":
            assert float(r["min_sicn"]) >= gate.SICN or float(r["resolve_diff_pct"]) <= gate.RESOLVE_PCT


def test_excluded_designs_are_recorded_as_failed():
    with (gate.LEDGER.parent / "excluded.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            with pytest.raises(gate.QualityError):
                gate.require([r["run_id"]])
