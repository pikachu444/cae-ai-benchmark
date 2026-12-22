"""Audit blind CalculiX file integrity by hashes only. No field import or result extraction."""

import hashlib
import json
import sys
from context import sha, rd, now, commit, dump, V
from phone28 import inputs, policy, ROOT, TYPES


def signature(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, default=str).encode()
    ).hexdigest()


def verify(root=ROOT):
    config = policy()
    assert rd(root / "run.json")["config"] == config
    assert config["score"] is False and not list(root.glob("issue-*.json"))
    complete = rd(root / "complete.json")
    selected = inputs()
    assert complete["scored"] == 0 and {r["key"] for r in selected} == set(
        complete["sealed"]
    )
    alternate = 0
    totals = dict.fromkeys(TYPES, 0)
    cpu = 0.0
    for case in selected:
        key = case["key"]
        marker = root / (key + ".sealed.json")
        assert sha(marker) == complete["sealed"][key]
        r = rd(marker)
        assert (
            r["scored"] is False and r["solver"] == config["solver"] and r["key"] == key
        )
        assert r["path"] in (key + "_L4_H30", key + "_L4_H30_Q1")
        dest = root / r["path"]
        alternate += int(dest.name.endswith("_Q1"))
        run = dest / "sealed/run.json"
        assert sha(run) == r["run"]
        recorded = rd(run)
        assert recorded["config_sha256"] == signature(recorded["config"])
        expected = dict(
            **config,
            group=case["group"],
            mesh=sha(dest / "mesh.npz"),
            deck=sha(dest / "fe.inp"),
        )
        assert expected == recorded["config"] and r["deck"] == expected["deck"]
        assert set(r["hashes"]) == {"fe.frd", "fe.dat", "fe.sta"}
        for name, h in r["hashes"].items():
            assert (dest / name).stat().st_size > 0 and sha(dest / name) == h
        cpu += float((dest / "cost.txt").read_text().split()[0])
        totals[case["split"]] += 1
    assert totals == TYPES
    return dict(
        n=len(selected),
        groups=totals,
        solver_elapsed_s=round(cpu, 2),
        repositioned=alternate,
        scored=0,
        verified_files=3 * len(selected),
        proof=sha(root / "complete.json"),
        policy=signature(config),
    )


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in (["--check"], ["--record"])
    result = verify()
    dest = V / "out/review28/sealed09.json"
    if sys.argv[1:] == ["--record"]:
        assert not dest.exists()
        dump(dest, dict(at=now(), code=commit(), source=sha(__file__), result=result))
    else:
        assert result == rd(dest)["result"]
    print(result)
