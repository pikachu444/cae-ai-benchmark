"""Same 8000-step schedule, first 200-step window on Oracle for missing Crashtral reference."""

import math, statistics, sys, time, zipfile
from pathlib import Path
from context import V, rd, dump, record, sha, now
import torch

D = V / "out/review20"
R = V / "out/review10"
POLICY = Path(__file__).with_name("policy.json")


def main():
    policy = rd(POLICY)
    torch.set_num_threads(1)
    assert sha(D / "kaggle.zip") == policy["application_sha256"]
    assert sha(R / "dynamic/ready.json") == policy["manifest_sha256"]
    compare = []
    for m, lr in zip(policy["ordered_models"], policy["rates"], strict=True):
        f = R / ("cae-v16-crash-impact" if m == "lite-5M" else "cae-v16-nemo-impact")
        plan = rd(f / "run.json")["config"]["plan"]
        assert (
            plan["zip_sha256"] == policy["application_sha256"]
            and plan["data"]["sha256"] == policy["data_sha256"]
        )
        (s,) = [
            s for s in sum(plan["slots"], []) if s["model"] == m and s["ex"] == "E08"
        ]
        assert (
            s["rate"] == lr
            and s["seed"] == 41
            and s["batch"] == 1
            and s["updates"] == 8000
        )
        if m != "lite-5M":
            source = f / "received" / (s["id"] + ".json")
            rec = rd(source)
            assert (
                rec["trace"][0]["step"] == 200
                and rec["spec"] == s
                and (f / "verified.json").exists()
            )
            compare.append(dict(model=m, source=sha(source), **rec["trace"][0]))
    out = D / "oracle"
    record(
        out,
        dict(spec=s, policy=policy, source=sha(POLICY), torch=str(torch.__version__)),
    )
    dump(out / "kaggle.json", compare)
    root = out / "package"
    with zipfile.ZipFile(D / "kaggle.zip") as data:
        data.extractall(root)
    sys.path.insert(0, str(root / "src"))
    import shell16, runner16

    assert Path(shell16.__file__).is_relative_to(root)
    trial = shell16.Shell16(R / "dynamic", s, "cpu", {})
    values = []
    start = time.perf_counter()
    for step in range(1, 201):
        v = trial.update(step)
        assert math.isfinite(v)
        values.append(v)
        if step % 10 == 0:
            dump(
                out / "progress.json",
                dict(
                    step=step,
                    at=now(),
                    mean=statistics.mean(values),
                    elapsed=time.perf_counter() - start,
                ),
            )
    elapsed = time.perf_counter() - start
    val = runner16.evaluate(trial, lambda: None, sha(out / "run.json"))
    dump(
        out / "reference.json",
        dict(
            at=now(),
            model=m,
            step=200,
            samples=trial.samples,
            supervised_times=trial.supervised,
            objective=statistics.mean(values),
            relative_pct=statistics.mean(x["rel_pct"] for x in val),
            values=values,
            seconds=elapsed,
        ),
    )
    print(now(), statistics.mean(values), elapsed)


if __name__ == "__main__":
    main()
