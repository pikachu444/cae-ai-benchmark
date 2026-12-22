"""Only the FIG missing-input control needs a 0.5 ms replay. No effect on allocation."""

from statistics import mean
import torch
import native
from adapt19 import FigControl
from schedule19 import CHECK, B, R, OUT
from context import rd, rows, sha, table, record, dump, now
from gate16 import read_scores


def main():
    torch.set_num_threads(1)
    path = OUT / "paired"
    reference = B / "unpaired_fig"
    ref = rd(reference / "verified.json")
    assert ref["rate"] == 0.0064 and ref["updates"] == 800
    record(
        path,
        dict(
            input=sha(R / CHECK / "verified.json"),
            reference=sha(reference / "verified.json"),
        ),
    )
    # Restrict the v16 replay helper to the exact v9 input path in this CPU process only.
    native.Shell16 = FigControl
    result = []
    for r in read_scores(CHECK):
        if r["model"] != "figconvunet":
            continue
        assert float(r["rate"]) == 0.0064 and int(r["updates"]) == 800
        ex = r["ex"]
        control = native.replay(R / CHECK, r)
        prev = reference / (ex + ".csv")
        assert sha(prev) == ref["values"][ex]["details"]
        expected = rows(prev)
        for x, y in zip(control, expected, strict=True):
            assert x["id"] == y["id"] and x["frames"] == int(y["frames"])
        table(path / (ex + ".csv"), control)
        result.append(
            dict(
                ex=ex,
                control=mean(x["relative_pct"] for x in control),
                corrected=ref["values"][ex]["score"],
                details=sha(path / (ex + ".csv")),
            )
        )
    assert len(result) == 3
    table(path / "comparison.csv", result)
    dump(
        path / "verified.json",
        dict(
            at=now(),
            sha=sha(path / "comparison.csv"),
            control=mean(x["control"] for x in result),
            corrected=mean(x["corrected"] for x in result),
        ),
    )


if __name__ == "__main__":
    main()
