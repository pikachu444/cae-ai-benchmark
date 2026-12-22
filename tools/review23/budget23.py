"""Cost-only proposal. No runner imports, job specifications or queue writes."""

from statistics import mean
from curves23 import R, MODELS, read, rows, sha, require, close


def extrapolate(row, job):
    require(
        "T4" in job["device"] and job["updates"] == int(row["updates"]),
        "T4 measurements only",
    )
    require(
        job["spec"]["id"] == row["id"] and job["spec"]["batch"] == 1, "timing identity"
    )
    require(len(job["trace"]) in (1, 40), "unknown timing cadence")
    close(job["seconds"], row["seconds"])
    close(job["validation_s"], row["validation_s"])
    return (
        16000 * job["seconds"] / job["updates"]
        + 80 * job["validation_s"] / len(job["trace"])
    ) / 3600


def proposal():
    costs = {m: {} for m in MODELS}
    for w in (
        "cae-v16-nemo-impact",
        "cae-v16-pilot",
        "cae-v16-edge",
        "cae-v16-lr",
        "cae-v16-rest",
        "cae-main-bend-v10",
    ):
        folder = R / w
        proof = read(folder / "verified.json")
        require(
            sha(folder / "validation.csv") == proof.get("original", proof.get("sha")),
            "timing receipt",
        )
        for row in rows(folder / "validation.csv"):
            m, e = row["model"], row["ex"]
            if w == "cae-v16-nemo-impact":
                if e != "E09":
                    continue
            elif w.endswith("v10"):
                if not m.startswith("lite-"):
                    continue
            else:
                rates = {
                    "meshgraphnet_ar": 2.5e-5,
                    "geotransolver": 5e-5,
                    "figconvunet": 0.0064,
                }
                if e not in ("E03", "E07") or float(row["rate"]) != rates.get(m):
                    continue
            result = read(folder / "received" / (row["id"] + ".json"))
            require(e not in costs[m], "ambiguous estimate")
            costs[m][e] = extrapolate(row, result)
    for m, t in costs.items():
        require(
            set(t)
            == ({"E09"} if m in ("meshgraphnet", "transolver") else {"E03", "E07"}),
            "missing reference",
        )
    hours = {m: mean(x.values()) for m, x in costs.items()}
    slots = [0.0, 0.0]
    for h in sorted(hours.values(), reverse=True):
        slots[slots.index(min(slots))] += h
    return dict(
        hours=hours,
        raw=costs,
        total=sum(hours.values()),
        slots=slots,
        lower=sum(min(x.values()) for x in costs.values()),
        upper=sum(max(x.values()) for x in costs.values()),
    )
