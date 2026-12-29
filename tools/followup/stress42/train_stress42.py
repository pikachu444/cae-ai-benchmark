"""Train displacement, von Mises stress and plastic strain together on study 1 shell designs.

    python train_stress42.py --application application.json --id SPEC --mode continue \\
        --checkpoint checkpoint.pt --updates 8000 --rate 2e-5 --device cuda --out DIR

It resumes by itself when DIR holds an unfinished run. Validation designs only, never test designs.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

import stress42 as s


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=1, allow_nan=False))
    temp.replace(path)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--application", type=Path, required=True)
    p.add_argument("--id", required=True, help="spec id in application.json")
    p.add_argument("--mode", choices=("joint", "continue"), required=True)
    p.add_argument("--checkpoint", type=Path, help="finished 24,000-update displacement model, for continue")
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--rate", type=float, help="learning rate, default the one of the displacement run")
    p.add_argument("--vm-weight", type=float, default=s.DEFAULTS[0])
    p.add_argument("--plastic-weight", type=float, default=s.DEFAULTS[1])
    p.add_argument("--eps-scale", type=float, help="asinh scale of plastic strain, default 0.001 as in Crashtral")
    p.add_argument("--head", help="name of the last layer when it is not unique")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-every", type=int, default=400)
    p.add_argument("--cases", type=Path, default=s.CASES)
    a = p.parse_args(argv)
    if (a.mode == "continue") != (a.checkpoint is not None):
        p.error("--checkpoint belongs to --mode continue")
    if a.updates < 1 or a.check_every < 1 or min(a.vm_weight, a.plastic_weight) < 0:
        p.error("positive updates and nonnegative weights required")
    return a


def main(argv=None, stop_after=None):
    """`stop_after` ends the process after that many updates, for the resume test."""
    a = options(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "result.json").exists():
        raise SystemExit("this folder holds a finished run")
    app, app_sha = s.application(a.application)
    spec = app["jobs"][a.id]
    start = s.read_checkpoint(a.checkpoint) if a.checkpoint else None
    run = dict(spec=spec, mode=a.mode, updates=a.updates, rate=a.rate, weights=[a.vm_weight, a.plastic_weight],
               application=app_sha, start=digest(a.checkpoint) if a.checkpoint else None,
               check_every=a.check_every, head=a.head, eps_scale=a.eps_scale)
    t = s.build(app, spec, a.cases, a.device)
    fields = s.fit_fields(t, a.eps_scale)
    print("fields", json.dumps(fields), flush=True)
    before = {}
    if start is not None:
        s.compatible(start, spec)
        t.model.load_state_dict(start["state"], strict=True)
    del start
    journal = a.out / "resume.json"
    if start_fresh := not journal.exists():
        if a.checkpoint:
            before = s.baseline(t)
            print("displacement before", json.dumps(s_mean(before)), flush=True)
    s.setup_run(t, a.mode, a.updates, a.rate, a.head)
    step, trace, spent = 0, [], dict(train=0.0, validation=0.0)
    if not start_fresh:
        info = json.loads(journal.read_text())
        file = a.out / info["file"]
        if digest(file) != info["sha256"]:
            raise SystemExit("resume file is damaged")
        step, before = s.restore(t, torch.load(file, map_location="cpu", weights_only=False), run)
        trace, spent = info["trace"], info["spent"]
        print("resumed at", step, flush=True)
    weights = (a.vm_weight, a.plastic_weight)
    cuda = a.device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    def save():
        last = json.loads(journal.read_text())["file"] if journal.exists() else ""
        file = a.out / ("state-b.pt" if last == "state-a.pt" else "state-a.pt")
        s.save_run(file, t, run, step, before)
        write(journal, dict(file=file.name, sha256=digest(file), step=step, trace=trace, spent=spent))

    values, clock = [], time.perf_counter()
    while step < a.updates:
        step += 1
        values.append(s.update(t, step, weights))
        if step % a.check_every and step != a.updates:
            continue
        if cuda:
            torch.cuda.synchronize()
        spent["train"] += time.perf_counter() - clock
        clock = time.perf_counter()
        cases = s.evaluate(t)
        spent["validation"] += time.perf_counter() - clock
        trace.append(dict(step=step, objective=sum(values) / len(values), **s.summary(cases)))
        print(json.dumps(trace[-1]), flush=True)
        values = []
        if step < a.updates:
            save()
        if stop_after and step >= stop_after:
            return None
        clock = time.perf_counter()
    temp = a.out / "checkpoint.tmp"
    torch.save(dict(spec=spec, run=run, updates=step, state=t.model.state_dict()), temp)
    temp.replace(a.out / "checkpoint.pt")
    result = dict(run=run, fields=fields, updates=step, before=before, before_mean=s_mean(before), after=s.summary(cases),
                  validation=cases, trace=trace, seconds=spent,
                  peak_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None,
                  checkpoint=digest(a.out / "checkpoint.pt"))
    write(a.out / "result.json", result)
    return result


def s_mean(before):
    return s.summary([dict(r, von_mises_MPa=None, plastic_strain_pct=None) for r in before.values()]) if before else None


if __name__ == "__main__":
    main()
