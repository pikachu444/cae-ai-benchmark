"""Conditional overlay of the signed roster. Publication requires the four-pair decision."""

from copy import deepcopy
import math
from context import rd, dump, V, sha, now, commit
from policy36 import ROOT as D, GEO
from build36 import once, PIN, HERE
from continue34 import PLAN, SIGN, ROOT, PC, APP, signed, configure
from resolve36 import outcome
from lane25 import locked
from resume29 import sync
from routing26 import validate
from install26 import cases
from method29 import active

MAIN = D / "main"
UNITS = D / "units/training.json"
CONTRACT = MAIN / "signed.json"
MAP = MAIN / "map.json"
SUB = MAIN / "owners.json"
BOOK = PC / "owners.json"
CURRENT = MAIN / "roster.json"
APPLICATION = MAIN / "application.json"
EXAMPLES = (
    "E08",
    "E09",
    "E07",
    "E10",
    "E03",
    "E01",
    "E02",
    "E04",
    "E05",
    "E06",
    "E8",
    "E9",
    "01",
    "02",
    "09",
)
OLD08 = "z29-r16-p1_dynamic-geotransolver-E08-s41"
OLD09 = "r16-p1_dynamic-geotransolver-E09-s41"


def metadata(ex):
    if ex != "E08":
        return cases(ex)
    p = PC / OLD08 / "manifest.json"
    assert sha(p) == rd(V / "out/review21" / OLD08 / "run.json")["manifest"]
    return rd(p)["examples"][ex]


def preview(app, units):
    original = app["jobs"]
    assert len(original) == 102 and app["selection29"]["jobs"] == original
    assert set(units) == set(EXAMPLES)
    new = deepcopy(app)
    plan = {}
    changes = {}
    for k, s in original.items():
        if s["model"] != GEO:
            plan[k] = s
            continue
        assert (s["rate"], s["updates"], s["seed"], s["batch"]) == (
            0.00005,
            8000,
            41,
            1,
        )
        n = "rms36-" + k
        info = units[s["ex"]]
        assert (
            info["ex"] == s["ex"] and math.isfinite(info["scale"]) and info["scale"] > 0
        )
        assert info["solid"] == (s["track"] in ("p1_static", "p2_phone"))
        plan[n] = dict(s, id=n)
        changes[k] = n
    assert len(plan) == 102 and len(changes) == len(set(changes.values())) == 15
    new["jobs"] = plan
    selection = new["selection29"]
    selection["jobs"] = plan
    selection["scaled"] = [changes.get(k, k) for k in selection["scaled"]]
    assert len(set(selection["scaled"])) == 72
    new["target36"] = units
    return new, changes


def materialize():
    configure()
    assert signed()["operator_stop"]
    app, links = preview(rd(APP), rd(UNITS))
    for n in links.values():
        spec = app["jobs"][n]
        ex = spec["ex"]
        meta = metadata(ex)
        profile = app["target36"][ex]
        assert profile["train_ids"] == meta["train"]
        assert not (set(meta["train"]) & set(meta["val"]))
        assert meta["files"][ex + ".pt"] == profile["data"]
        p = active(spec, app["selection29"], meta)
        assert (p is None) == profile["solid"]
    return app, links


def project(book, links, ledger):
    result = deepcopy(book)
    assert set(links.values()) == set(ledger["jobs"])
    result["jobs"] = {
        links.get(k, k): ledger["jobs"][links[k]] if k in links else v
        for k, v in result["jobs"].items()
    }
    result["model_hold"].pop(GEO, None)
    result["model_hold"].update(ledger["model_hold"])
    result["held"] = sorted(result["model_hold"])
    return result


def sources():
    for name in ("batch29.py", "station29.py"):
        assert sha(ROOT / name) == rd(SIGN)["assets"][name]
    worker = (ROOT / "batch29.py").read_text()
    line = "    bind(trial,spec,package,meta)"
    worker = once(
        worker,
        line,
        line
        + """
    from unit36 import set_unit
    profile=package["target36"][spec["ex"]]
    assert spec["model"]=="geotransolver" and spec["id"].startswith("rms36-")
    assert meta["files"][spec["ex"]+".pt"]==profile["data"]
    assert profile["train_ids"]==meta["train"]
    set_unit(trial.model.net,profile["scale"])""",
    )
    station = once(
        (ROOT / "station29.py").read_text(),
        "import batch29 as worker",
        "import batch36 as worker",
    )
    station = once(
        station,
        'launcher=app["selection29"]["code"]',
        'launcher=app["target36_revision"]["commit"]',
    )
    assert sha(HERE / "unit36.py") == rd(D / "prepared.json")["files"]["unit36.py"]
    return {
        "batch36.py": worker,
        "station36.py": station,
        "unit36.py": (HERE / "unit36.py").read_text(),
    }


def stamp(path, data):
    if not path.exists():
        dump(path, data)
    assert rd(path) == data


def enable():
    # No installation, ownership or plan change before this gate.
    verdict = outcome()
    assert (
        verdict["decision"] == "adopt"
        and verdict["rule"] == PIN
        and not (D / "issue.json").exists()
    )
    if not CONTRACT.exists():
        app, links = materialize()
        MAIN.mkdir(exist_ok=True)
        for sub in ("claims", "waves", "runs"):
            (MAIN / sub).mkdir(exist_ok=True)
        paths = []
        for name, code in sources().items():
            compile(code, name, "exec")
            path = MAIN / name
            if not path.exists():
                path.write_text(code)
            assert path.read_text() == code
            paths.append(path)
        assets = sync(paths)
        stamp(
            MAIN / "installed.json",
            dict(
                code=commit(), files={**rd(ROOT / "installed.json")["files"], **assets}
            ),
        )
        # wave26 hashes the local template named station26.py. The remote binary is versioned.
        alias = MAIN / "station26.py"
        if not alias.exists():
            alias.write_bytes((MAIN / "station36.py").read_bytes())
        assert sha(alias) == assets["station36.py"]
        old = rd(BOOK)
        validate(old, rd(PLAN))
        oldjobs = {k: old["jobs"][k] for k in links}
        done = {j["spec"]["ex"] for j in oldjobs.values() if j.get("score")}
        assert done == set(EXAMPLES[:4]) and old["model_hold"][GEO]["id"] == OLD09
        for k, j in oldjobs.items():
            assert j["owner"] == "pc"
            if j.get("score"):
                assert (
                    sha(V / "out/review21" / k / "verified.json")
                    == j["score"]["verified"]
                )
            else:
                assert j["stage"] == "reserved" and "run_id" not in j
        app["files"].update(assets)
        rev = dict(
            commit=commit(),
            decision=sha(D / "decision.json"),
            rule=PIN,
            units=sha(UNITS),
        )
        app["target36_revision"] = rev
        stamp(MAP, links)
        stamp(CURRENT, app["jobs"])
        stamp(APPLICATION, app)
        stamp(MAIN / "original.json", oldjobs)
        stamp(
            SUB,
            dict(
                jobs={
                    n: dict(
                        owner="pc", stage="reserved", spec=app["jobs"][n], previous=k
                    )
                    for k, n in links.items()
                },
                continuous26=dict(
                    slots=1,
                    wave=None,
                    completed=[],
                    failure=dict(count=0, cause=None, block=False),
                ),
                held=[],
                model_hold={},
            ),
        )
        validate(project(old, links, rd(SUB)), app["jobs"])
        stamp(
            CONTRACT,
            dict(
                **rev,
                assets=assets,
                source=sha(SIGN),
                original=sha(MAIN / "original.json"),
                roster=sha(CURRENT),
                application=sha(APPLICATION),
                links=sha(MAP),
                driver=sha(HERE / "lane36.py"),
            ),
        )
    with locked() as q:
        if "revision36" not in q:
            assert q["model_hold"][GEO]["id"] == OLD09
            q["revision36"] = dict(
                at=now(),
                contract=sha(CONTRACT),
                map=sha(MAP),
                owners=str(SUB.relative_to(V)),
                prior_hold=q["model_hold"][GEO],
            )
            q["model_hold"][GEO] = dict(
                id=OLD09, reason="superseded_by_rms36", at=now()
            )
        assert q["revision36"]["contract"] == sha(CONTRACT)
        assert {k: q["jobs"][k] for k in rd(MAP)} == rd(MAIN / "original.json")
        validate(project(q, rd(MAP), rd(SUB)), rd(CURRENT))
