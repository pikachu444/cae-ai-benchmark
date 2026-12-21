"""Record a manufactured comparison using the installed HiDeNN-TD solver."""

from hidennbench.tdgen.axis import check


if __name__ == "__main__":
    from context import V, record, commit, dump

    root = V / "out/review8/td" / commit()[:12]
    record(
        root,
        dict(
            geometry="unit square",
            test="manufactured",
            elements=[8, 8],
            modes=2,
            seed=41,
            iterations=300,
            quadrature=5,
            evaluation_grid=101,
            commercial=False,
        ),
    )
    result = {"physical": check(False), "scaled": check(True)}
    dump(root / "results.json", result)
    print([(k, v["relative_pct"], v["max_move"]) for k, v in result["scaled"].items()])
