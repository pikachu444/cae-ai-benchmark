"""Versioned Windows scripts. Keep all existing launcher files and pre-registered scoring unchanged."""

from context import sha, rd
from lane25 import OUT, HERE
from ownership26 import ROOT, HERE as STATION
from prep29 import HERE as CURRENT
from global29 import D


def source():
    files = rd(ROOT / "installed.json")["files"]
    assert sha(OUT / "node25.py") == rd(OUT / "setup.json")["worker"]
    assert sha(ROOT / "node26.py") == files["node26.py"]
    assert sha(STATION / "station26.py") == files["station26.py"]
    assert sha(D / "injection29.py") == sha(CURRENT / "injection29.py")

    def inject(text):
        line = '    assert all(trial.meta[k] == meta[k] for k in ("train", "val"))'
        assert text.count(line) == 1
        return text.replace(
            line,
            line + "\n    from method29 import bind\n    bind(trial,spec,package,meta)",
        )

    code = {
        "serial29.py": inject((OUT / "node25.py").read_text()).replace(
            '"node25.py"', '"serial29.py"'
        ),
        "batch29.py": inject((ROOT / "node26.py").read_text()),
        "station29.py": (STATION / "station26.py")
        .read_text()
        .replace("import node26 as worker", "import batch29 as worker"),
        "twin29.py": (HERE / "pairnode25.py")
        .read_text()
        .replace("import node25 as node", "import serial29 as node"),
        "method29.py": (CURRENT / "method29.py").read_text(),
    }
    code["serial29.py"] = code["serial29.py"].replace(
        'launcher=package["launcher"]', 'launcher=package["selection29"]["code"]'
    )
    code["station29.py"] = code["station29.py"].replace(
        'launcher=app["launcher"]', 'launcher=app["selection29"]["code"]'
    )
    for name, script in code.items():
        compile(script, name, "exec")
    return code
