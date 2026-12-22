from continue34 import lookup_pair, slots_for_pair
from test_freeze34 import source, options
from freeze34 import revise
from pair_policy25 import IDS
import pytest


def test_e02_comes_from_updated_book():
    q, app = source()
    q["prior29"] = {k[4:]: dict(successor=k) for k in q["jobs"] if k.startswith("z29-")}
    new, _, _ = revise(q, app, options(63))
    for k, j in new["jobs"].items():
        if j["spec"]["ex"] == "E08":
            j.update(stage="verified", score=dict(case_pct=17.3))
    pair = lookup_pair(new)
    assert tuple(s["id"] for s in pair) == IDS
    assert [s["rate"] for s in pair] == [0.0002, 0.0016]
    x = next(
        j
        for j in new["jobs"].values()
        if j["spec"]["ex"] == "E08" and j["spec"]["model"] == "transolver"
    )
    x["stage"] = "investigate"
    with pytest.raises(ValueError):
        lookup_pair(new)


def test_pair_only_blocked_by_its_models():
    assert not slots_for_pair({"model_hold": {"meshgraphnet_ar": {}}})
    assert slots_for_pair({"model_hold": {"meshgraphnet": {}, "lite-29M": {}}}) == {
        "meshgraphnet"
    }
