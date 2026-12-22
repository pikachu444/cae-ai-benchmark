"""Generate a separate Windows entrypoint from the verified r22 launcher. Fail on source drift."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "review22/node22.py"
SUPPORTED = ("lite-5M", "geotransolver", "figconvunet", "lite-29M", "meshgraphnet_ar")


def source():
    assert (
        hashlib.sha256(BASE.read_bytes()).hexdigest()
        == "e8d932cc171839798a4943c5ee1542fb6eae64739da1058e806bb364c245cdd0"
    )
    text = BASE.read_text()

    def change(a, b):
        nonlocal text
        assert text.count(a) == 1, a
        text = text.replace(a, b)

    change('BASE = ROOT / "main22"', 'BASE = ROOT / "main24"')
    change('CONFIG = ROOT / "approved22.json"', 'CONFIG = ROOT / "approved24.json"')
    change('str(ROOT / "node22.py")', 'str(ROOT / "node24.py")')
    change('("transolver", "meshgraphnet", "lite-5M")', repr(SUPPORTED))
    change(
        'if spec["model"] != "lite-5M":', 'if not spec["model"].startswith("lite-"):'
    )
    change(
        "    import runner16",
        """    import runner16
    if spec["model"] == "meshgraphnet_ar":
        import adapt19
        runner16.materialize = adapt19.factory(runner16.materialize)""",
    )
    change(
        "    while len(trace) < 40:",
        """    probe = work.name.startswith("probe24-")
    while len(trace) < (1 if probe else 40):""",
    )
    change(
        "    assert step == trial.samples == 8000",
        """    if probe:
        assert step == trial.samples == 200 and len(trace) == 1
        # Keep the main 8000-step schedule; no probe weights count as a result.
        write(work / "result.json", dict(**info, updates=step, seconds=elapsed,
              validation_s=validation_s, trace=trace, **mem.report(torch)))
        record("measured", result_sha256=sha(work / "result.json"))
        return 0
    assert step == trial.samples == 8000""",
    )
    change(
        '    peak = package["peak"][spec["model"]]',
        """    probe = ident.startswith("probe24-")
    if probe:
        assert ident == "probe24-"+spec["id"]
        peak = 768*MIB - 500_000_000
    else:
        assert ident == spec["id"]
        peak = package["peak"][spec["model"]]
        assert peak > 0""",
    )
    change(
        "    package = manifest(expected)\n    BASE.mkdir",
        """    global CONFIG
    CONFIG = ROOT / ("approved24-" + str(uuid.UUID(expected[:32])) + ".json")
    package = manifest(expected)
    BASE.mkdir""",
    )
    change(
        "    write = tracked(work, attempt)",
        """    global CONFIG
    CONFIG = ROOT / ("approved24-" + str(uuid.UUID(expected[:32])) + ".json")
    write = tracked(work, attempt)""",
    )
    change(
        'assert job["manifest"] == expected and spec == package["jobs"][spec["id"]]',
        'assert job["manifest"] == expected and spec == package["jobs"][work.name]',
    )
    change(
        "            if code != 75:",
        """            if probe and code == 75:
                # Never thrash memory on a probe that crosses the pause limit.
                return 75
            if code != 75:""",
    )
    compile(text, "node24.py", "exec")
    return text
