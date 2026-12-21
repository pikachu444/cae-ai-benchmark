"""Appendix H.1 style matched updates. Accounting only. Cannot submit or run an optimizer."""

from context import V, C, REP, sha, record, rd, rows, table, dump


def main():
    """Appendix H.1. Rescale archived timings for a fixed update count."""
    path = V / "out/review6/budget"
    ledger = V / "conf/primary.csv"
    raw = rows(ledger)
    pilots = ["E04", "E08"]
    choices = [3200, 4800, 6400, 9600]
    static = C / "comparison/kaggle_static01/received/runs"
    verified = rd(REP / "static_evidence.json")["examples"]
    record(
        path,
        dict(
            ledger=sha(ledger),
            static=sha(REP / "static_evidence.json"),
            rates=3,
            pilot_updates=1600,
            pilots=pilots,
            main=choices,
            batch=4,
            estimate_only=True,
        ),
    )
    inputs = []
    for row in raw:
        if row["seed"] != "41":
            continue
        inputs.append(
            dict(
                track="dynamic",
                model=row["model"],
                example=row["ex"],
                s=float(row["seconds_step"]),
                proxy="v1_ledger",
                search=row["ex"] in pilots,
                extra=2 if row["ex"] in ("E02", "E06", "E10") else 0,
            )
        )
    assert len(inputs) == 60
    for example in ["E8", "E9"]:
        for name, proof in verified[example]["models"].items():
            source = static / (name + "_specialist_" + example) / "run.json"
            assert sha(source) == proof["run.json"]
            item = rd(source)
            per_step = item["seconds"] / item["steps"] * 4 / item["batch_size"]
            inputs.append(
                dict(
                    track="static",
                    model=name,
                    example=example,
                    s=per_step,
                    proxy=sha(source),
                    search=True,
                    extra=0,
                )
            )
    assert len(inputs) == 72
    table(path / "inputs.csv", inputs)
    per_model = []
    for track in ("dynamic", "static"):
        for model in sorted(set(row["model"] for row in inputs if row["track"] == track)):
            subset = [row for row in inputs if row["track"] == track and row["model"] == model]
            search = sum(row["s"] * 1600 * 3 / 3600 for row in subset if row["search"])
            per_model.append(
                dict(
                    track=track,
                    model=model,
                    search_h=search,
                    **{
                        f"u{steps}_h": sum(row["s"] * steps / 3600 for row in subset)
                        for steps in choices
                    },
                    extra6400_h=sum(row["s"] * 6400 * row["extra"] / 3600 for row in subset),
                )
            )
    table(path / "by_model.csv", per_model)
    summaries = []
    for track in ("dynamic", "static"):
        for steps in choices:
            for slowdown in (1, 2, 3):
                group = [row for row in per_model if row["track"] == track]
                result = dict(track=track, updates=steps, crashtral_factor=slowdown)
                for label in ("search_h", f"u{steps}_h", "extra6400_h"):
                    result[label if label != f"u{steps}_h" else "main_h"] = sum(
                        row[label] * (slowdown if row["model"].startswith("crashtral") else 1.0)
                        for row in group
                    )
                result["one_seed_with_search_h"] = result["main_h"] + result["search_h"]
                result["with_extra_h"] = (
                    result["one_seed_with_search_h"] + result.pop("extra6400_h") * steps / 6400
                )
                summaries.append(result)
                if slowdown == 1 or steps == 6400:
                    print(
                        track, steps, slowdown, *[round(value, 2) for value in list(result.values())[3:]]
                    )
    table(path / "summary.csv", summaries)
    physics = sum(
        row["s"]
        for row in inputs
        if row["track"] == "dynamic" and not row["model"].startswith("crashtral")
    )
    dump(path / "check.json", dict(physics_40000_estimate_h=physics * 40000 / 3600))
    print("40k NOT launched", physics * 40000 / 3600)


if __name__ == "__main__":
    main()
