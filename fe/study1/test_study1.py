import json

import numpy as np
import pytest

import quantities
from extra_e02 import designs
from run_tmax import CARDS, generate, rest_mesh, rows

FIRST = {}
for row in rows("test"):
    FIRST.setdefault(row["run_id"][:3], row)


@pytest.mark.parametrize("ex", sorted(FIRST))
def test_recorded_design_is_rebuilt(ex, tmp_path):
    row = FIRST[ex]
    meta = generate(row, tmp_path)
    coords, shells, part = rest_mesh(tmp_path / (row["run_id"] + ".k"))
    assert len(coords) == int(row["nodes"]) and len(shells) == int(row["elements"])
    mask = quantities.node_set(ex, coords, shells, part, meta["parts"])
    rigid = [p["id"] for p in meta["parts"] if p["rigid"]]
    assert mask.any() and not mask[shells[np.isin(part, rigid)]].any()


def test_e09_clearance_matches_the_solved_batch(tmp_path):
    """The crashbench package has 8 mm and a rim at -55 mm. The solved designs have 12 and -60 mm."""
    row = FIRST["E09"]
    meta = generate(row, tmp_path)
    coords, shells, part = rest_mesh(tmp_path / (row["run_id"] + ".k"))
    ids = {p["name"]: p["id"] for p in meta["parts"]}
    z = lambda name: coords[shells[part == ids[name]].ravel(), 2]
    case = json.loads(row["params"])["case_thickness"]
    assert z("pack_case").min() == -60
    assert z("pack_case").max() - z("module_left").max() == pytest.approx(12 + (case + 2.5) / 2, abs=1e-3)


def test_changed_parameter_is_refused(tmp_path):
    row = dict(FIRST["E02"])
    row["params"] = json.dumps(dict(json.loads(row["params"]), velocity=9.0))
    with pytest.raises(ValueError):
        generate(row, tmp_path)


def test_early_e02_end_time_is_restored(tmp_path):
    row = next(r for r in rows("train") if r["run_id"] == "E02_0006")
    generate(row, tmp_path)
    assert "*CONTROL_TERMINATION\n     65.05\n" in (tmp_path / "E02_0006.k").read_text()


def test_maximum_uses_only_the_selected_nodes():
    u = np.zeros((2, 3, 3))
    u[1, 0] = 9
    u[0, 1] = [3, 4, 0]
    assert quantities.maximum(u, np.array([False, True, True])) == 5
    assert quantities.maximum(u[0], np.array([False, True, True])) == 5


def test_displacement_maximum_is_requested():
    assert "/H3D/NODA/DIS/TMAX" in CARDS


def test_extra_e02_designs_are_new_and_buildable(tmp_path):
    extra = list(designs())
    known = {row["run_id"] for row in rows()}
    assert not known & {row["run_id"] for row in extra}
    angles = [json.loads(row["params"])["angle"] for row in extra]
    assert angles == sorted(angles) and 0 < angles[0] and angles[-1] < 5
    meta = generate(extra[0], tmp_path)
    assert meta["params"]["angle"] == angles[0]
