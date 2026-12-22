"""Prepare only. No training and no GPU claim."""

import hashlib, json, random, uuid
from pathlib import Path
from context import V, rd, sha, dump, now, commit
from install26 import cases
from lane25 import OUT, NEW, Q, send
from global29 import D, PAIRS, ARMS, RULE
from build27 import worker, shell, verify
from setup27 import NODE
from local16 import data
from assign28 import ROSTER

HERE = Path(__file__).resolve().parent
MODELS = (
    "meshgraphnet_ar",
    "transolver",
    "meshgraphnet",
    "lite-5M",
    "lite-29M",
    "figconvunet",
)
GPU = D / "gpu"
WORKER = NODE.replace("gpu27.py", "gpu29.py")


def generated():
    source = shell()
    assert source.count(" and not self.lite") == 1
    source = source.replace(" and not self.lite", "")
    timed = (V / "tools/review19/adapt19.py").read_text()
    timed = timed.replace(
        "from shell16 import Shell16", "from shell29 import Shell16"
    ).replace("torch.manual_seed(41)", 'torch.manual_seed(spec["seed"])')
    pilot = (
        worker()
        .replace("approved27-", "approved29-")
        .replace("gpu27.py", "gpu29.py")
        .replace("geo_fixed27", "injection29")
    )
    return {
        "injection29.py": (HERE / "injection29.py").read_text(),
        "shell29.py": source,
        "timed29.py": timed,
        "gpu29.py": pilot,
    }


def key(m, e, s, a):
    return f"z29-{m}-{e}-{a}-s{s}"


def spec(m, e, s, a):
    assert m in MODELS and (e, s) in PAIRS and a in ARMS
    orig = next(x for x in rd(ROSTER).values() if x["model"] == m and x["ex"] == e)
    return dict(orig, id=key(m, e, s, a), role="pilot", updates=800, seed=s)


def expected(m, ex, seed):
    meta = rd(data(ex) / (ex + ".json"))
    order = []
    for r in meta["train"]:
        stop = meta.get("lengths", {}).get(r, meta["horizon"])
        if m.startswith("lite-"):
            ticks = range(1, stop + 1)
        elif m == "meshgraphnet_ar":
            ticks = range(stop // 4)
        else:
            ticks = [None]
        order.extend((r, j) for j in ticks)
    seq = []
    rng = random.Random(seed)
    while len(seq) < 800:
        rng.shuffle(order)
        seq.extend(order)
    return hashlib.sha256(json.dumps(seq[:800]).encode()).hexdigest()


def build():
    assert rd(D / "registered.json")["rule"] == sha(RULE)
    assert not GPU.exists()
    app = rd(NEW)
    source = generated()
    for name, text in {**source, "verify29.py": verify()}.items():
        compile(text, name, "exec")
        (D / name).write_text(text)
    app["files"].update({n: sha(D / n) for n in source})
    app["files"]["memory25.py"] = rd(OUT / "setup.json")["meter"]
    examples = {e: cases(e) for e in ["E03", "E10"]}
    summary = rd(OUT / "summary.json")
    entries = {}
    for m in MODELS:
        for e, seed in PAIRS:
            meta = examples[e]
            profile = rd(Q / "scales" / (e + ".json"))
            assert meta["files"][e + ".pt"] == profile["train_digest"]
            peak = summary["probes"].get(m, {}).get("peak") or app["peak"][m]
            for arm in ARMS:
                k = key(m, e, seed, arm)
                work = GPU / k
                work.mkdir(parents=True)
                cfg = dict(
                    app,
                    jobs={k: spec(m, e, seed, arm)},
                    examples={e: meta},
                    session=str(uuid.uuid4()),
                    pc_owner=k,
                    launcher=commit(),
                    policy="live25",
                    peak={m: peak},
                    experiment=dict(
                        arm=arm,
                        scales=profile,
                        order=expected(m, e, seed),
                        protocol=sha(RULE),
                    ),
                )
                p = work / "manifest.json"
                dump(p, cfg)
                target = D / ("approved29-" + str(uuid.UUID(sha(p)[:32])) + ".json")
                target.write_bytes(p.read_bytes())
                entries[k] = sha(p)
    assert len(entries) == 48
    dump(
        D / "prepared.json",
        dict(
            at=now(),
            code=commit(),
            files=app["files"],
            entries=entries,
            rule=sha(RULE),
            verifier=sha(D / "verify29.py"),
        ),
    )


def validate():
    book = rd(D / "prepared.json")
    assert sha(RULE) == book["rule"] and sha(D / "verify29.py") == book["verifier"]
    assert len(book["entries"]) == 48
    for file, src in generated().items():
        assert (D / file).read_text() == src and sha(D / file) == book["files"][file]
    for k, digest in book["entries"].items():
        assert sha(GPU / k / "manifest.json") == digest
        app = rd(GPU / k / "manifest.json")
        s = app["jobs"][k]
        assert s == spec(s["model"], s["ex"], s["seed"], app["experiment"]["arm"])
    return book
