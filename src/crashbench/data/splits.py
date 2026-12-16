"""Deterministic training and evaluation partitions of a complete simulation plan."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
import hashlib


def assign_splits(
    rows: Iterable[Mapping[str, str]],
    seed: int = 20261215,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> dict[str, str]:
    """Rank each example's non-study runs once, independent of completion order.

    Fractions are ordered train, validation, test. Training takes the remainder
    after rounding the test and validation counts separately.
    """
    assigned = {}
    groups = defaultdict(list)
    for row in rows:
        if row["split"] in ("ood", "contact_study"):
            assigned[row["run_id"]] = row["split"]
        else:
            groups[row["example"]].append(row["run_id"])
    for ids in groups.values():
        ids.sort(key=lambda run_id: hashlib.sha256(f"{seed}:{run_id}".encode()).hexdigest())
        n_test, n_val = round(len(ids) * fractions[2]), round(len(ids) * fractions[1])
        for i, run_id in enumerate(ids):
            assigned[run_id] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return assigned
