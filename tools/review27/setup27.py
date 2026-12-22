"""Preflight both examples and all six primary conditions, no GPU or training."""

import hashlib
import json
import random
import subprocess as sp
import uuid
from pathlib import Path

from build27 import adapter, shell, verify, worker
from decision27 import names
from install26 import cases
from lane25 import CMD, NEW, OUT, SSH, Q, check_gate, send

from context import V, commit, dump, now, rd, sha

D = V / "out/review27"
B = Path(__file__).resolve().parent
GPU = D / "laptop"
CPU = D / "cpu"
NODE = CMD.replace(" -Bu node25.py", " -X utf8 -Bu node27.py")
RULE = V / "docs/PROTOCOL27.md"


def sequence(seed, meta, ex):
    from local16 import data

    d = rd(data(ex) / (ex + ".json"))
    order = [
        (r, j)
        for r in meta["train"]
        for j in range(1, d.get("lengths", {}).get(r, d["horizon"]) + 1)
    ]
    gen = random.Random(seed)
    seq = []
    while len(seq) < 800:
        gen.shuffle(order)
        seq.extend(order)
    return hashlib.sha256(json.dumps(seq[:800]).encode()).hexdigest()


def remote(action, k, *args):
    app = GPU / k / "manifest.json"
    return SSH + [" ".join([NODE, action, sha(app), k, *args])]


def prepare(seed):
    assets = [D / x for x in ["shell27.py", "geo_adapter27.py", "node27.py"]]
    initial = rd(D / "initial.json")
    out = []
    for k, ex, arm in names(seed):
        root = GPU / k
        root.mkdir(parents=True)
        profile = rd(Q / "scales" / (ex + ".json"))
        e = cases(ex)
        assert e["files"][ex + ".pt"] == profile["train_digest"]
        spec = dict(
            id=k,
            track="p1_dynamic",
            ex=ex,
            model="geotransolver",
            role="pilot",
            batch=1,
            seed=seed,
            updates=800,
            rate=5e-5,
        )
        app = rd(NEW)
        exp = dict(
            arm=arm,
            scales=profile,
            order=sequence(seed, e, ex),
            initial=initial[ex] if seed == 41 else None,
            protocol=sha(RULE),
        )
        app["files"].update({p.name: sha(p) for p in assets})
        app["files"]["memory25.py"] = rd(OUT / "setup.json")["meter"]
        app.update(
            jobs={k: spec},
            pc_owner=k,
            examples={ex: e},
            experiment=exp,
            launcher=commit(),
            session=str(uuid.uuid4()),
            policy="live25",
            peak={"geotransolver": 1410424832},
        )
        path = root / "manifest.json"
        dump(path, app)
        target = D / ("approved27-" + str(uuid.UUID(sha(path)[:32])) + ".json")
        target.write_bytes(path.read_bytes())
        out.append(target)
    send(out)


def validate(seed):
    for k, ex, arm in names(seed):
        status = json.loads(sp.check_output(remote("status", k), timeout=45))
        assert not status["exists"] and not status["stop"]
        print(now(), k, "checked")
    result = {}
    for k, ex, arm in names(seed):
        if (
            arm not in ("control", "radii")
            or (ex == "E03" and arm == "radii")
            or (ex == "E10" and arm == "control")
        ):
            continue
        text = sp.check_output(remote("dry", k), timeout=100)
        proof = json.loads(text.splitlines()[-1])
        assert proof["order"] == rd(GPU / k / "manifest.json")["experiment"]["order"]
        result[ex] = proof
    assert (
        set(result) == {"E03", "E10"}
        and len({r["initial"] for r in result.values()}) == 1
    )
    dump(
        D / f"ready-{seed}.json",
        dict(
            at=now(),
            checks=result,
            commit=commit(),
            rule=sha(RULE),
            approval={k: sha(GPU / k / "manifest.json") for k, _, _ in names(seed)},
        ),
    )


def install():
    check_gate()
    assert not (D / "initial.json").exists()
    dump(
        D / "initial.json",
        {
            ex: rd(Q / "geo" / ex / "control/initial.json")["initial"]
            for ex in ("E03", "E10")
        },
    )
    assets = []
    for file, fn in [
        ("node27.py", worker),
        ("geo_adapter27.py", adapter),
        ("shell27.py", shell),
        ("verify27.py", verify),
    ]:
        p = D / file
        source = fn()
        compile(source, file, "exec")
        p.write_text(source)
        if file != "verify27.py":
            assets.append(p)
    send(assets)
    prepare(41)
    validate(41)


if __name__ == "__main__":
    assert __debug__
    install()
