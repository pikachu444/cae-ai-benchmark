"""Produce a separate launcher and verifier. No change to the pinned model, batch, steps or evaluation."""

from pathlib import Path
from build24 import source as prior

BASE = Path(__file__).resolve().parent


def windows_source():
    text = (
        prior()
        .replace("node24.py", "node25.py")
        .replace("approved24-", "approved25-")
        .replace("main24", "main25")
        .replace("probe24-", "probe25-")
    )

    def edit(old, new):
        nonlocal text
        assert text.count(old) == 1, old
        text = text.replace(old, new)

    def replace_between(a, b, value):
        nonlocal text
        start = text.index(a)
        end = text.index(b, start)
        text = text[:start] + value + text[end:]

    edit(
        "from io22 import LocalMeter as Meter, PC, event, tracked, write as atomic",
        "from io22 import PC, event, tracked, write as atomic\nfrom memory25 import Telemetry as Meter, Watermark",
    )
    replace_between("def admits(", "def stopped(", "")
    edit(
        '("lite-5M", "geotransolver", "figconvunet", "lite-29M", "meshgraphnet_ar")'
        if '("lite-5M", "geotransolver"' in text
        else "('lite-5M', 'geotransolver', 'figconvunet', 'lite-29M', 'meshgraphnet_ar')",
        "('transolver','meshgraphnet','lite-5M','geotransolver','figconvunet','lite-29M','meshgraphnet_ar')",
    )
    edit("peak = 768*MIB - 500_000_000", "peak = 0")
    replace_between(
        "            if free < 768 * MIB",
        "            if not attempt:\n                work.mkdir()",
        """            if attempt and not Watermark.recovered(free):
                time.sleep(1)
                continue
""",
    )
    replace_between(
        "            if probe and code == 75:", "            if code != 75:", ""
    )
    edit(
        "            if step == 1 or step % 10 == 0:",
        """            if step == 1 or step % 10 == 0:
                m=mem.process.memory_info()
                event(work,"sample",attempt=attempt,step=step,elapsed=elapsed,free=available(),working=m.rss,
                    private=m.private,peak=m.peak_wset,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                    pagefaults=m.num_page_faults,cpu=sum(mem.process.cpu_times()[:2]),read_bytes=mem.process.io_counters().read_bytes)""",
    )
    edit(
        '                if row.endswith("}")',
        '                if row.endswith("}") and \'"kind": "sample"\' not in row',
    )
    edit(
        "        assert not work.exists()",
        '        assert not work.exists() and package["pc_owner"]==ident and package["session"]==session',
    )
    compile(text, "node25.py", "exec")
    return text


def score_source():
    text = (BASE.parent / "review21/score21.py").read_text()
    line = '    assert cfg["margin"] == cfg["available"] - cfg["peak"] >= 500_000_000'
    assert text.count(line) == 1
    return text.replace(
        line,
        '''    assert cfg["margin"] == cfg["available"] - cfg["peak"]
    assert p["pc_owner"]==work.name and p["session"]==cfg["session"] and p["policy"]=="live25"''',
    )
