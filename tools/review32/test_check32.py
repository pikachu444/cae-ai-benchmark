from check32 import checked, ci, np
import json, hashlib, pytest


def test_fixed_constant_ci():
    np.testing.assert_array_equal(ci([100.0, 100.0]), [100.0, 100.0])


def test_stale_evidence(tmp_path):
    data = tmp_path / "run.csv"
    data.write_text("a\n7\n")
    (tmp_path / "finished.json").write_text(
        json.dumps(dict(sha=hashlib.sha256(data.read_bytes()).hexdigest()))
    )
    assert checked(tmp_path, "run.csv") == [dict(a="7")]
    data.write_text("a\n8\n")
    with pytest.raises(AssertionError):
        checked(tmp_path, "run.csv")
