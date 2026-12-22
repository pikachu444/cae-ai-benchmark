from report34 import render, parts, SOURCE, POWER, TD
import json


def test_json_only_html():
    head, old, tail = parts(SOURCE.read_bytes())
    before, data, after = parts(render())
    assert before == head and tail == after
    assert len(data["s2"]["rows"]) == 9
    assert "mgn" in data["s1"]["dyn"]["cols"]
    for spec in [data["s1"]["dyn"], data["s1"]["sta"], data["s2"]]:
        assert all(x is None for r in spec["rows"] for x in r["vals"].values())
    assert POWER in data["limits"] and TD in data["conclusions"]
    text = json.dumps(data, ensure_ascii=False)
    assert "OpenCourant" in text and "CalculiX" in text
    assert "철회" in text and "미수렴" in text and "51 W" in text


def test_after():
    d = parts(render({"dummy": {"rate": 0.00015}}))[1]
    assert "0.00015" in d["training"][1][1]
