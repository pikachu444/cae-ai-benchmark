"""Build only the authorized validation wave. Clone each reference, keeping seed, data, profile and optimizer."""

from context import sha, rd, now, rows, dump, commit, record, table
from guard34 import D, RULE, PIN, C, P, V, PC
from policy34 import INITIAL, MODELS, EXAMPLES, RATES, LABEL, key
import sys
import uuid

G = V / "out/review27"
GPU = D / "gpu"
GEO = "geotransolver"
PREP = D / "prepared.json"


def original(m, ex, seed):
    assert m in MODELS and ex in EXAMPLES and seed in (41, 42)
    root = G if m == GEO else P
    (r,) = [
        a
        for a in rows(root / "validation.csv")
        if a["model"] == m
        and a["ex"] == ex
        and int(a["seed"]) == seed
        and a["arm"] == "global_z"
    ]
    k = r["id"]
    work = root / "gpu" / k
    rec = rd(work / "receipt.json")
    assert all(str(rec[n]) == v for n, v in r.items())
    run = rd(work / "run.json")
    proof = rd(work / "verified.json")
    assert (
        sha(work / "verified.json") == rec["proof"]
        and sha(work / "run.json") == proof["config"] == rec["config"]
    )
    assert (
        sha(work / "result.json") == proof["result"]
        and proof["scored"]["case_pct"] == rec["case_pct"]
    )
    path = work / "manifest.json"
    cfg = rd(path)
    spec = cfg["jobs"][k]
    assert sha(path) == run["manifest"] and spec == run["spec"] and spec["seed"] == seed
    assert (
        spec["rate"] == RATES[m]
        and spec["updates"] == 800
        and spec["batch"] == 1
        and spec["role"] == "pilot"
    )
    assert cfg["experiment"]["arm"] == "global_z"
    scales = cfg["experiment"]["scales"]
    baseline = rd(P / "calibration" / (ex + ".json"))
    assert all(
        scales[v] == baseline[v] for v in ("center", "scale", "mask", "train_digest")
    )
    meta = cfg["examples"][ex]
    assert list(cfg["examples"]) == [ex]
    assert baseline["train_ids"] == meta["train"] and not set(
        meta["train"]
    ).intersection(meta["val"])
    assert set(meta["files"]) == {v + ".pt" for v in [ex, *meta["train"], *meta["val"]]}
    assert rec["initial"] == rd(work / "initial.json")["initial"]
    assert (
        rd(work / "initial.json")["precision"] == "fp32" and rec["machine"] == "RTX3060"
    )
    return cfg, rec, work


def assets():
    # The original Geo launcher checked for a singleton LR. Keep its exact
    # initial weight files, Geo module, physical radii and evaluation path.
    fixed = (G / "geo_fixed27.py").read_text()
    assert fixed.count('spec["rate"]==5e-5') == 1
    fixed = fixed.replace(
        'spec["rate"]==5e-5', 'spec["rate"] in (1.25e-5,2.5e-5,1e-4,2e-4)'
    )
    code = (
        (G / "gpu27.py")
        .read_text()
        .replace("approved27-", "approved34-")
        .replace("gpu27.py", "gpu34.py")
        .replace("geo_fixed27", "geo_fixed34")
    )
    assert sha(G / "verify27.py") == sha(P / "verify29.py")
    for name, source in {"gpu34.py": code, "geo_fixed34.py": fixed}.items():
        compile(source, name, "exec")
        path = D / name
        if not path.exists():
            with path.open("x") as f:
                f.write(source)
        assert path.read_text() == source
    return {n: sha(D / n) for n in ["gpu34.py", "geo_fixed34.py"]}


def stage(task):
    m, e, s, x = task
    k = key(*task)
    folder = GPU / k
    p = folder / "manifest.json"
    cfg, ref, src = original(m, e, s)
    ident = ref["id"]
    spec = cfg["jobs"][ident]
    before = sha(src / "manifest.json")
    if m == GEO:
        assert cfg["files"]["gpu27.py"] == sha(G / "gpu27.py") and cfg["files"][
            "geo_fixed27.py"
        ] == sha(G / "geo_fixed27.py")
        cfg["files"].update(assets())
    else:
        assert cfg["files"]["gpu29.py"] == sha(P / "gpu29.py")
    assert sha(RULE) == PIN and x in LABEL and x != 1
    cfg.update(jobs={k: dict(spec, id=k, rate=spec["rate"] * x)}, pc_owner=k)
    cfg["experiment"].update(
        protocol=PIN, reference=before, multiplier=x, initial=ref["initial"]
    )
    if not p.exists():
        folder.mkdir(parents=True)
        cfg.update(session=str(uuid.uuid4()), launcher=commit())
        dump(p, cfg)
    else:
        stored = rd(p)
        cfg.update(session=stored["session"], launcher=stored["launcher"])
        assert cfg == stored
    prefix = "approved34-" if m == GEO else "approved29-"
    target = D / (prefix + str(uuid.UUID(sha(p)[:32])) + ".json")
    if not target.exists():
        with target.open("xb") as f:
            f.write(p.read_bytes())
    assert sha(target) == sha(p) and cfg["session"] != ref["session"]
    return target


def prepare():
    from selection29 import final_decisions

    choices = final_decisions()
    assert set(MODELS) == {m for m, x in choices.items() if x == "adopt"}
    assert sha(RULE) == PIN and not PREP.exists()
    fixed = assets()
    deck = rd(C / "roster.json")
    refs = []
    for m in MODELS:
        assert all(s["rate"] == RATES[m] for s in deck.values() if s["model"] == m)
        for e in EXAMPLES:
            for seed in [41, 42]:
                cfg, r, w = original(m, e, seed)
                refs.append(dict(**r, digest=sha(w / "manifest.json")))
    table(D / "reference.csv", refs)
    items = {key(*t): sha(stage(t)) for t in INITIAL}
    assert len(set(items.values())) == len(items) == 24
    assert len({rd(GPU / k / "manifest.json")["session"] for k in items}) == len(items)
    dump(
        PREP,
        dict(
            at=now(),
            code=commit(),
            rule=PIN,
            source=sha(__file__),
            geo=fixed,
            reference=sha(D / "reference.csv"),
            verifier=sha(P / "verify29.py"),
            items=items,
        ),
    )
    print("sealed", len(refs), len(items), sha(PREP))


def sync_wave(tasks):
    from resume29 import sync

    assert rd(PREP)["source"] == sha(__file__) and rd(PREP)["geo"] == assets()
    batch = [D / k for k in assets()] + [stage(t) for t in tasks]
    for i in range(0, len(batch), 10):
        sync(batch[i : i + 10])
    for t in tasks:
        path = GPU / key(*t)
        digest = sha(path / "manifest.json")
        if t in INITIAL:
            assert rd(PREP)["items"][key(*t)] == digest
        mark = path / "installed.json"
        if not mark.exists():
            dump(mark, dict(at=now(), digest=digest, plan=sha(PREP)))
        assert rd(mark)["digest"] == digest


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    elif sys.argv[1:] == ["--install"]:
        sync_wave(INITIAL)
    else:
        raise ValueError("mode")
