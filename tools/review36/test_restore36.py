import pytest
from restore36 import D, TASKS, key, rd, unit


@pytest.mark.parametrize("ex,seed,arm", TASKS)
def test_manifest_scale(ex,seed,arm):
    k=key(ex,seed,arm)
    path=D/"gpu"/k/"manifest.json"
    app=rd(path)
    expected=rd(D/"units/training.json")[ex]["scale"] if arm=="rms" else 1.0
    assert unit(app["jobs"][k],app,path)==expected
    app["experiment"]["scale"]*=2
    with pytest.raises(AssertionError):
        unit(app["jobs"][k],app,path)
