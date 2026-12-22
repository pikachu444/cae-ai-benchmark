"""Add one separately hashed entry point after checking the immutable v16 application ZIP."""

import plan16
from schedule19 import HERE, OUT, code, evidence, schedule, B, R, PREVIOUS
from context import rd, sha


def source(app):
    # No edit to deployed code or signed v16 archive. Only the new worker bootstraps the overlay.
    old = legacy_source(app)
    extract = "            z.extractall(root)"
    entry = 'str(root / "src/worker16.py")'
    assert old.count(extract) == old.count(entry) == 1
    adapter = (HERE / "adapt19.py").read_bytes()
    extra = """
        assert hashlib.sha256(ADAPTER19).hexdigest()==PLAN["controller19"]["adapt19.py"]
        with (root/"src/adapt19.py").open("xb") as extra:
            extra.write(ADAPTER19)
"""
    new = old.replace(extract, extract + extra).replace(
        entry, 'str(root / "src/adapt19.py")'
    )
    return f"ADAPTER19={adapter!r}\n" + new


def check():
    tested = rd(OUT / "tested.json")
    assert tested["pass"] and tested["code"] == code() and tested["trace"] == evidence()
    assert tested["spec"] == sha(OUT / "manifest.json")
    assert rd(OUT / "manifest.json") == {k: [g, j] for k, (g, j) in schedule().items()}
    assert not (B / "STOP").exists() and not (OUT / "STOP").exists()
    assert rd(plan16.D / "tests.json")["code"] == plan16.current_code()


def install():
    assert plan16.tasks.__module__ == "plan16"
    base = plan16.layout

    def tasks(name):
        check()
        assert all(rd(R / n / "verified.json")["count"] == 4 for n in PREVIOUS)
        groups = rd(OUT / "manifest.json")
        # Eligibility never depends on a pilot score.
        next_name = next(n for n in groups if not (R / n / "verified.json").exists())
        assert name == next_name
        return groups[name]

    def layout(name):
        spec = base(name)
        return dict(
            spec,
            decision19=sha(HERE / "policy19.json"),
            controller19=code(),
            trace19=evidence(),
            tests19=sha(OUT / "tested.json"),
            manifest19=sha(OUT / "manifest.json"),
        )

    plan16.tasks = tasks
    plan16.layout = layout
    plan16.code_for = source


legacy_source = plan16.code_for
