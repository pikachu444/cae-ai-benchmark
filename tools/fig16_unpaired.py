"""Report the selected FIG score at the historical cadence, without inventing a control."""

from statistics import mean
import sys

import torch
from context import V, commit, now, sha, table, dump, rd

sys.path[:0] = [str(V / "tools/decision16"), str(V / "tools/review16")]
from compare import B, POLICY, historical
from decide import candidates, EDGE
from gate16 import R, EX
from native import replay


def calculate():
    rates, _, index = candidates(True)
    model = "figconvunet"
    lr = rates[model]
    old = historical()
    assert all((model, lr, e) not in old for e in EX)
    source = rd(B / "released.json")["selection"][model]
    assert source["rate"] == lr and not source["passed"] and source["a"] is None
    folder = B / "unpaired_fig"
    folder.mkdir()
    scores = {}
    for ex in EX:
        row = index[model, lr, ex]
        values = replay(R / EDGE, row)
        path = folder / (ex + ".csv")
        table(path, values)
        scores[ex] = dict(
            score=mean(r["relative_pct"] for r in values),
            details=sha(path),
            max_device_pct=max(r["device_pct"] for r in values),
            fields=row["fields"],
            config=row["config"],
        )
        print(now(), ex, scores[ex]["score"], flush=True)
    dump(
        folder / "verified.json",
        dict(
            at=now(),
            code=sha(__file__),
            commit=commit(),
            policy=sha(POLICY),
            model=model,
            rate=lr,
            updates=800,
            native_ms=0.5,
            values=scores,
            average=mean(s["score"] for s in scores.values()),
            before=None,
            paired=False,
            admission=False,
        ),
    )


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    calculate()
