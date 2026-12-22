"""Derive only the worker lifecycle from the tested launcher. Keep the update, validation and RNG unchanged."""

from worker25 import windows_source


def worker():
    text = windows_source()
    text = text[: text.index("def supervisor(")]
    text = text.replace("approved25-", "approved26-")

    def patch(before, after):
        nonlocal text
        assert text.count(before) == 1, before
        text = text.replace(before, after)

    patch(
        'if attempt:\n        saved = read(work / "state.json")',
        'if (work/"resume26.json").exists():\n        saved = read(work/"resume26.json")',
    )
    patch(
        'saved["stage"] == "pause"',
        'saved["stage"] in ("pause", "rolling","profile","initial")',
    )
    patch(
        'cp = work / f"resume-{attempt}.pt"',
        """journal = work / "resume26.json"
        previous = read(journal)["checkpoint"] if journal.exists() else ""
        cp = work / ("state-b.pt" if previous=="state-a.pt" else "state-a.pt")""",
    )
    patch(
        "record(stage, checkpoint=cp.name, digest=sha(cp))",
        """record(stage, checkpoint=cp.name, digest=sha(cp))
        atomic(journal,read(work/"state.json"))""",
    )
    patch(
        'record("ready")',
        """if not (work/"resume26.json").exists():
        assert step==0
        save("initial")
    record("ready")""",
    )
    patch('probe = work.name.startswith("probe25-")', "probe = False")
    patch(
        "if step < 8000 and step % 400 == 0:",
        """if step == 200:
            save("profile")
            return 78
        if step < 8000 and step % 400 == 0:""",
    )
    patch("while len(trace) < (1 if probe else 40):", "while len(trace) < 40:")
    text = (
        text[: text.index("    if probe:\n")]
        + text[text.index("    assert step == trial.samples == 8000") :]
    )
    patch("    probe = False\n", "")
    # An interrupted validation at a multiple of 200 is revalidated before the next update.
    assert "restore(torch, trial, cp, key)" in text and "return 78" in text
    assert 'f"resume-' not in text and "probe" not in text
    return text
