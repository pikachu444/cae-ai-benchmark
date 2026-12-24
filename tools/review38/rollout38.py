"""Separate signed book for the replacement jobs of one model, built on the review 37 revision."""

from build36 import once
from compare37 import guard
from lane25 import locked
from policy38 import (
    DIRECT,
    HOLD,
    ORDER,
    RETIRED,
    attach,
    choose,
    dynamic,
    hold,
    replace,
    retire,
    unfinished,
)
from revision36 import (
    APP,
    PLAN,
    ROOT,
    SIGN,
    UNITS,
    active,
    metadata,
    stamp,
    sync,
    validate,
)
from rollout37 import Revision, fresh, replacement
from steady38 import steady

from context import V, commit, now, rd, sha

D = V / "out/review38"
TABLE = D / "statistics.json"  # statistics38.py needs torch, the queue has none
HERE = V / "tools/review38"
RULE = V / "docs/PROTOCOL38.md"


def assets():
    for n in ("batch29.py", "station29.py"):
        assert sha(ROOT / n) == rd(SIGN)["assets"][n]
    line = "    bind(trial,spec,package,meta)"
    batch = once(
        (ROOT / "batch29.py").read_text(),
        line,
        line + "\n    from unit38 import apply\n    apply(trial,spec,package,meta)",
    )
    station = once(
        (ROOT / "station29.py").read_text(), "import batch29 as worker", "import batch38 as worker"
    )
    station = once(
        station, 'launcher=app["selection29"]["code"]', 'launcher=app["revision38"]["code"]'
    )
    return {
        "batch38.py": batch,
        "station38.py": station,
        "unit38.py": (HERE / "unit38.py").read_text(),
        "unit37.py": (V / "tools/review37/unit37.py").read_text(),
    }


def application(model):
    units = rd(UNITS) if model in DIRECT else None
    statistics = None if model in DIRECT else rd(TABLE)
    app, links = replace(rd(APP), model)
    attach(app, model, units, statistics)
    given = app["output_units38" if model in DIRECT else "statistics38"]
    for k in links.values():
        spec = app["jobs"][k]
        meta = metadata(spec["ex"])
        assert given[spec["ex"]]["train_ids"] == meta["train"]
        assert given[spec["ex"]]["data"] == meta["files"][spec["ex"] + ".pt"]
        # MGN-AR keeps its raw design inputs, the direct models keep the standardised ones.
        assert (active(spec, app["selection29"], meta) is not None) == (model in DIRECT)
    return app, links


class Equal(Revision):
    def __init__(self, model):
        super().__init__(model)
        self.base = D / ("main-" + model)
        for name, file in (
            ("sign", "signed.json"),
            ("book", "owners.json"),
            ("map", "map.json"),
            ("app", "application.json"),
            ("plan", "roster.json"),
        ):
            setattr(self, name, self.base / file)

    def reserve(self):
        """Hold the model once none of its jobs is under way. Running jobs always finish."""
        with locked() as q:
            return hold(q, self.model, now())

    def enable(self, r):
        q = guard()
        mark = q["output38"][self.model]
        if not self.sign.exists():
            assert q["model_hold"][self.model]["reason"] == HOLD
            app, links = application(self.model)
            originals = {k: q["jobs"][k] for k in links}
            assert set(originals) == set(dynamic(q["jobs"], self.model))
            for k, j in originals.items():
                if j.get("score"):
                    assert sha(V / "out/review21" / k / "verified.json") == j["score"]["verified"]
            for n in ("claims", "waves", "runs"):
                (self.base / n).mkdir(parents=True, exist_ok=True)
            paths = []
            for n, text in assets().items():
                compile(text, n, "exec")
                path = self.base / n
                if not path.exists():
                    path.write_text(text)
                assert path.read_text() == text
                paths.append(path)
            refs = sync(paths)
            alias = self.base / "station26.py"
            if not alias.exists():
                alias.write_bytes((self.base / "station38.py").read_bytes())
            app["files"].update(refs)
            app["revision38"] = dict(code=commit(), rule=sha(RULE))
            stamp(
                self.base / "installed.json",
                dict(code=commit(), files={**rd(ROOT / "installed.json")["files"], **refs}),
            )
            stamp(self.map, links)
            stamp(self.plan, app["jobs"])
            stamp(self.app, app)
            stamp(self.base / "original.json", originals)
            stamp(self.book, fresh(app, links))
            validate(replacement(q, links, rd(self.book)), app["jobs"])
            names = ["map.json", "roster.json", "application.json", "original.json"]
            names += ["installed.json", "station26.py", *refs]
            stamp(self.sign, dict(code=commit(), files={n: sha(self.base / n) for n in names}))
        if "revision" not in mark:
            with locked() as q:
                retire(q, self.model, rd(self.base / "original.json"))
                q["output38"][self.model].update(revision=sha(self.sign), at_effective=now())
                validate(q, rd(PLAN))
        self.safe()
        self.connect(r)

    def safe(self):
        parent = guard()
        assert sha(self.sign) == parent["output38"][self.model]["revision"]
        assert all(sha(self.base / n) == h for n, h in rd(self.sign)["files"].items())
        assert not (self.base / "STOP").exists() and not (D / "STOP").exists()
        for k in rd(self.map):
            old = parent["jobs"][k]
            assert old.get("score") or old["reason"] == RETIRED
        sub = rd(self.book)
        assert not sub["continuous26"]["failure"]["block"]
        validate(replacement(parent, rd(self.map), sub), rd(self.plan))

    def connect(self, r):
        super().connect(r)
        self.ledger.next_work = choose(ORDER)
        self.worker.ENTRY = r.sequence.ENTRY.replace("station29.py", "station38.py")
        assert "station38.py" in self.worker.ENTRY
        steady(self.worker)

    def ready(self):
        self.safe()
        return unfinished(rd(self.book))
