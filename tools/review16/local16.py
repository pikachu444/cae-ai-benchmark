"""Read only the original train/validation manifests. No held-out metadata in an archive."""

from context import V, rd
from roster10 import WAVES, R

D = V / "out/review16"
B = V.parents[1] / "Phase02/geometry_v2"
GROUP = {ex: g for _, exs, g in WAVES.values() for ex in exs}


def data(ex):
    g = GROUP[ex]
    if g == "pilots":
        return V / "out/review9/prepared"
    if g in ("side", "beam", "phone"):
        return B / "out/neural10" / g
    return R / g


def design(ex):
    result = {}
    if ex in ("01", "02"):
        meta = rd(data(ex) / (ex + ".json"))
        from context import sha

        for rid in meta["train"] + meta["val"]:
            p = B / "out/decks" / rid / (rid + ".json")
            spec = rd(p)["params"]
            result[rid] = dict(
                source=sha(p.with_suffix(".k")),
                **{k: spec[k] for k in ("layout", "design", "gauge")},
            )
    return result
