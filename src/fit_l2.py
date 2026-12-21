"""Private v2, direct trajectory queries, no test access during selection."""

import json, hashlib, math, os, time, sys, random, types, platform, datetime, gc
from pathlib import Path as P
import torch, zarr, numpy as np
from crashbench.data import CrashDataset, FieldStats
from crashbench.models.registry import build_model as registry_build
from l2_core import fix_fig_axes


def build_model(config, stats):
    model = registry_build(config, stats)
    return fix_fig_axes(model) if config["model"] == "figconvunet" else model


from crashbench.train.batching import _predict

mod = types.ModuleType("crashbench.data.zarr_io")
mod.open_run = lambda p: zarr.open_group(str(p), mode="r")
sys.modules[mod.__name__] = mod


def sha(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()


def blob(v):
    return json.dumps(v, sort_keys=True, allow_nan=False, default=str)


def save(p, v):
    t = p.with_suffix(".tmp")
    t.write_text(blob(v))
    os.replace(t, p)


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def predict(m, s, stats):
    return _predict(m, s, [q.time for q in s], stats)


def prepare(name, st, c):
    if name.startswith("crashtral"):
        raise RuntimeError("legacy Crashtral path retired. Use armadillo after review.")
    m = build_model(dict(model=name, model_args={}, checkpointing=True), st)
    return m.cuda()


def ratelr(i, n, w, base, c):
    return base * (
        i / w
        if i <= w
        else c["cosine_floor"]
        + (1 - c["cosine_floor"]) * 0.5 * (1 + math.cos(math.pi * (i - w) / (n - w)))
    )


def feats(ds, i, j):
    return ds.sample(i, int(j)).to("cuda")


from l2_core import ar_step, assess_l2, indices


def assess(m, ds, st, c, d=None):
    return assess_l2(m, ds, st, c, predict, d)


def fit(c, train, val, stats, e, name, seed, lr, pilot, parent):
    d = parent / (("lr%.7f" % lr) if pilot else "seed%d" % seed)
    cap = c["pilot_steps"] if pilot else c["cap"]
    w = c["pilot_warmup"] if pilot else c["warmup"]
    cfg = dict(
        plan=c,
        name=name,
        example=e,
        seed=seed,
        lr=lr,
        steps=cap,
        warmup=w,
        pilot=pilot,
        code_sha=sha(__file__),
    )
    meta = dict(
        config=cfg,
        config_sha256=hashlib.sha256(blob(cfg).encode()).hexdigest(),
        commit=c["commit"],
        start=stamp(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        python=platform.python_version(),
        zarr=zarr.__version__,
        numpy=np.__version__,
    )
    d.mkdir(exist_ok=False)
    save(d / "run.json", meta)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    random.seed(seed)
    rng = random.Random(seed)
    np.random.seed(seed)
    m = prepare(name, stats, c)
    st = stats.to("cuda")
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=c["weight_decay"])
    best = anchor = 1.0e99
    stale = 0
    beststep = 0
    reason = "pilot" if pilot else "step_cap"
    start = time.monotonic()
    for step in range(1, cap + 1):
        m.train()
        opt.zero_grad(set_to_none=True)
        rate = ratelr(step, cap, w, lr, c)
        for g in opt.param_groups:
            g["lr"] = rate
        ids = [rng.randrange(len(train)) for _ in range(c["batch"])]
        if name == "meshgraphnet_ar":
            cost = ar_step(m, train, st, c, e, ids, rng, "cuda")
        else:
            samples = [feats(train, i, rng.choice(indices(train.times(i)))) for i in ids]
            ps = predict(m, samples, st)
            loss = []
            for x, p in zip(samples, ps, strict=True):
                y = st.normalize(x.targets)
                loss.append(
                    sum(
                        wt * (p[k] - y[k]).square().mean()
                        for wt, k in zip(c["weights"], ["displacement", "von_mises", "plastic_strain"])
                    )
                )
            cost = torch.stack(loss).mean()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), c["clip"], error_if_nonfinite=True)
        opt.step()
        check = step % c["every"] == 0 or step == cap
        if not (check or step == 1 or step % 50 == 0):
            continue
        log = dict(
            at=stamp(),
            step=step,
            loss=float(cost.detach()),
            lr=rate,
            gpu_MiB=torch.cuda.max_memory_allocated() / 2**20,
        )
        if check:
            score = assess(m, val, st, c)["mean_rel_pct"]
            log["val_rel_pct"] = score
            if score < best:
                best = score
                beststep = step
                if not pilot:
                    torch.save(
                        dict(model=m.state_dict(), stats=vars(stats), config=cfg, step=step),
                        d / "candidate.tmp",
                    )
                    os.replace(d / "candidate.tmp", d / "best.pt")
            if step > w and not pilot:
                if score < anchor * (1.0 - c["improve"]):
                    stale = 0
                    anchor = score
                else:
                    stale += 1
                log.update(stale=stale, best_rel_pct=best)
                if step >= c["min_steps"] and stale >= c["patience"]:
                    reason = "early_stopping"
        log["seconds"] = time.monotonic() - start
        with (d / "train.jsonl").open("a") as f:
            print(blob(log), file=f)
        print(e, name, seed, lr, blob(log), flush=True)
        if reason == "early_stopping":
            break
    result = dict(
        **meta,
        best_rel_pct=best,
        best_step=beststep,
        steps=step,
        stop=reason,
        seconds=time.monotonic() - start,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        params=sum(p.numel() for p in m.parameters()),
        end=stamp(),
    )
    if not pilot:
        result["model_sha"] = sha(d / "best.pt")
    save(d / "fit.json", result)
    return best


def run(code, data, out, task):
    torch.set_num_threads(1)
    c = json.loads((code / "plan.json").read_text())
    idx = code / "index.csv"
    assert sha(idx) == c["split_sha"] and c["fit_sha"] == sha(__file__)
    assert torch.cuda.is_available() and sha(code / "l2_core.py") == c["core_sha"]
    for pair in c["devices"][task]:
        e, name = pair.split(":")
        d = out / (e + "_" + name)
        d.mkdir(parents=True, exist_ok=False)
        a, b = [CrashDataset(idx, t, [e], data_root=data) for t in ("train", "val")]
        a.cache_ram = b.cache_ram = c.get("cache_ram", True)
        assert len(a) and len(b) and not set(r.name for r in a.runs) & set(r.name for r in b.runs)
        t = time.perf_counter()
        st = FieldStats.fit(a)
        save(
            d / "stats.json",
            dict(
                seconds=time.perf_counter() - t,
                train=[r.name for r in a.runs],
                val=[r.name for r in b.runs],
                std={k: x.tolist() for k, x in st.std.items()},
            ),
        )
        assert (
            e == c["example"]
            and name == c["model"]
            and c["selection"] == "case_mean_deformable_relative_l2_pct"
        )
        assert c["seeds"] == ([41, 73, 103] if e in ("E02", "E06", "E10") else [41])
        best = c["locked_lr"]
        assert best in c["pilot_lr"]
        save(d / "selection.json", dict(lr=best, selection="locked", hash=c["lr_proof"]))
        for seed in c["seeds"]:
            fit(c, a, b, st, e, name, seed, best, False, d)
        test = CrashDataset(idx, "test", [e], data_root=data)
        test.cache_ram = c.get("cache_ram", True)
        assert not set(r.name for r in a.runs + b.runs) & set(r.name for r in test.runs)
        for seed in c["seeds"]:
            path = d / ("seed%d" % seed)
            assert sha(path / "best.pt") == json.loads((path / "fit.json").read_text())["model_sha"]
            m = prepare(name, st, c)
            m.load_state_dict(
                torch.load(path / "best.pt", weights_only=True, map_location="cpu")["model"]
            )
            result = assess(m, test, st.to("cuda"), c, path)
            save(path / "test.json", result)
            del m
        save(
            d / "done.json",
            dict(
                at=stamp(),
                commit=c["commit"],
                files={p.relative_to(d).as_posix(): sha(p) for p in d.rglob("*") if p.is_file()},
            ),
        )


if __name__ == "__main__":
    run(P(__file__).resolve().parent, P(sys.argv[1]), P(sys.argv[2]), sys.argv[3])
