import finish32


def test_no_progress_is_not_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(finish32, "D", tmp_path)
    assert not finish32.dynamic("01")
    assert not (tmp_path / "01.json").exists()
