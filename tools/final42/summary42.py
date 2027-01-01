"""Tables of RULES.md section 5 from the files written by evaluate42.py.   python summary42.py SCORES_FOLDER OUT.json [GROUPS.json]"""

import json
import sys
from pathlib import Path

import numpy as np

DROP = {"E10": "E10_0069"}
DRAWS, SEED = 10000, 41


def average(run, ids):
    rows = {d["id"]: d for d in run["designs"]}
    return dict(designs=len(ids), pct=float(np.mean([rows[i]["rel_pct"] for i in ids])), mm=float(np.mean([rows[i]["rmse_mm"] for i in ids])))


def clear(best, other, ids):
    """95 % range of the mean per-design difference (other - best), in percentage points."""
    a, b = ({d["id"]: d["rel_pct"] for d in r["designs"]} for r in (best, other))
    d = np.array([b[i] - a[i] for i in ids])
    draw = np.random.default_rng(SEED).integers(0, len(d), (DRAWS, len(d)))
    lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5])
    return dict(low_pp=float(lo), high_pp=float(hi), clear=bool(lo > 0 or hi < 0))


def table(runs, kinds=None):
    out = {}
    for ex in sorted({r["spec"]["ex"] for r in runs}):
        mine = {r["spec"]["model"]: r for r in runs if r["spec"]["ex"] == ex}
        if len(mine) != sum(r["spec"]["ex"] == ex for r in runs):
            raise ValueError("two runs of one model in " + ex)
        lists = {tuple(sorted(d["id"] for d in r["designs"])) for r in mine.values()}
        if len(lists) != 1:
            raise ValueError("models were scored on different designs in " + ex)
        ids = list(lists.pop())
        views = {"all": ids}
        if DROP.get(ex) in ids:
            views["without " + DROP[ex]] = [i for i in ids if i != DROP[ex]]
        for k in sorted({(kinds or {}).get(i) for i in ids} - {None}):
            views[k] = [i for i in ids if kinds[i] == k]
        out[ex] = {}
        for name, use in views.items():
            score = {m: average(r, use) for m, r in mine.items()}
            best = min(score, key=lambda m: score[m]["pct"])
            out[ex][name] = dict(lowest=best, models={m: s | ({} if m == best else {"against_lowest": clear(mine[best], mine[m], use)}) for m, s in score.items()})
    return out


if __name__ == "__main__":
    folder, dst, *more = map(Path, sys.argv[1:])
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json")) if not p.name.startswith("pack-")]
    result = table(runs, json.loads(more[0].read_text()) if more else None)
    with dst.open("x") as f:
        json.dump(result, f, indent=1)
    for ex, views in result.items():
        for name, v in views.items():
            print(ex, name, "|", ", ".join(f"{m} {s['pct']:.2f}% {s['mm']:.3f}mm" + ("" if m == v["lowest"] or s["against_lowest"]["clear"] else " (차이 불분명)") for m, s in sorted(v["models"].items(), key=lambda x: x[1]["pct"])))
