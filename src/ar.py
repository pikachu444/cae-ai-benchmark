from context import *
import torch, numpy as np, traceback
from crashbench.data import CrashDataset, FieldStats
from crashbench.train.common import advance, build_model, initial_state
from crashbench.models.lora import configure_finetune
from l2_core import indices, deformable_nodes

torch.set_num_threads(1)
idx = C / "data_v1/raw/index.csv"
order = "E02 E04 E08 E03 E09 E01 E05 E06 E07 E10".split()


def stats(t, y, p, scope):
    e = p[1:].astype(float) - y[1:]
    assert np.isfinite(e).all()
    a, b = [np.linalg.norm(x, axis=2).max(1) for x in (y, p)]
    j, k = a.argmax(), b.argmax()
    # Positive shortening in the negative Z direction relative to the initial structure.
    return dict(
        scope=scope,
        n=e.size,
        sse=float((e * e).sum()),
        rmse_mm=float(np.sqrt((e * e).mean())),
        max_u_mm=float(a[j]),
        pred_max_u_mm=float(b[k]),
        peak_dmm=float(b[k] - a[j]),
        peak_dt_ms=float(t[k] - t[j]),
        max_negative_z_mm=float(-y[:, :, 2].min()),
        pred_max_negative_z_mm=float(-p[:, :, 2].min()),
    )


@torch.inference_mode()
def run(a, d):
    src = source(a)
    r = rd(src / "run.json")
    e = a["example"]
    assert (
        sha(src / "model.pt") == a["model_sha256"]
        and sha(src / "run.json") == a["run_sha256"]
        and sha(idx) == a["index_sha256"]
    )
    z = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    cfg = z["config"]
    assert cfg["ar_frame_stride"] == 4 and cfg["rollout_steps"] == 2
    ds = CrashDataset(idx, "test", [e], data_root=COMP / "work/dynamic")
    assert sorted(u.name for u in ds.runs) == sorted(r["test_runs"])
    st = FieldStats(**z["stats"])
    m = build_model(cfg, st)
    configure_finetune(m, cfg)
    m.load_state_dict(z["model"])
    m.eval()
    for i, run in sorted(enumerate(ds.runs), key=lambda u: len(ds.times(u[0]))):
        dest = d / (run.run_id + ".json")
        if dest.exists():
            continue
        print(now(), "start", run.run_id, flush=True)
        frames = [0] + indices(ds.times(i), True)
        q = ds.sample(i, 0)
        mask = deformable_nodes(q.mesh).numpy()
        assert mask.any() and not mask.all()
        t = ds.times(i)[frames].numpy().astype(float)
        assert np.max(abs(np.diff(t) - 2), initial=0) < 0.01 and (np.diff(t) > 0).all()
        strict = len(t)
        assert strict >= 2
        s = obs = initial_state(q, st)
        prev = q.time
        y = [q.targets["displacement"].numpy()]
        p = y.copy()
        one = y.copy()
        duration = 0
        for n, j in enumerate(frames[1:], 1):
            sample = ds.sample(i, j)
            delta = sample.time - prev
            start = time.perf_counter()
            s = advance(m, q.mesh, q.params, sample.time, s, delta)
            duration += time.perf_counter() - start
            pred = s if n == 1 else advance(m, q.mesh, q.params, sample.time, obs, delta)
            y.append(sample.targets["displacement"].numpy())
            p.append(st.physical(s)["displacement"].numpy())
            one.append(st.physical(pred)["displacement"].numpy())
            tar = st.normalize(sample.targets)
            obs = dict(tar, velocity=(tar["displacement"] - obs["displacement"]) / delta)
            prev = sample.time
        y, p, one = map(np.stack, (y, p, one))
        rr = []
        for key, val in [("rollout", p), ("one_step", one)]:
            for grid, nt in [
                ("strict_2ms", strict),
            ]:
                for group, take in [("body", mask), ("all", slice(None))]:
                    rr.append(
                        dict(
                            example=e,
                            case=run.run_id,
                            mode=key,
                            grid=grid,
                            end_ms=t[nt - 1],
                            frames=nt - 1,
                            **stats(t[:nt], y[:nt, take], val[:nt, take], group),
                        )
                    )
        np.savez_compressed(
            dest.with_suffix(".npz"), times=t, frames=frames, body=mask, truth=y, rollout=p, one_step=one
        )
        dump(
            dest,
            dict(
                model_sha=a["model_sha256"],
                run_sha=a["run_sha256"],
                rows=rr,
                times=t.tolist(),
                rollout_s=duration,
            ),
        )
        print(now(), "done", run.run_id, round(rr[0]["rmse_mm"], 6), flush=True)
        summarize(d)


def summarize(d):
    data = [v for f in sorted(d.glob("E??_*.json")) for v in rd(f)["rows"]]
    if not data:
        return
    table(d / "cases.csv", data)
    r = []
    for keys in sorted(set((a["example"], a["mode"], a["grid"], a["scope"]) for a in data)):
        g = [a for a in data if (a["example"], a["mode"], a["grid"], a["scope"]) == keys]
        r.append(
            dict(
                zip(("example", "mode", "grid", "scope"), keys),
                count=len(g),
                case_mean_mm=np.mean([a["rmse_mm"] for a in g]),
                pooled_rmse_mm=np.sqrt(sum(a["sse"] for a in g) / sum(a["n"] for a in g)),
            )
        )
    table(d / "summary.csv", r)


if __name__ == "__main__":
    if rd(V / "conf/protocol_v3.json").get("hold", True):
        raise RuntimeError("evaluation on hold")
    d = V / "out/review6/ar2ms"
    aa = {a["example"]: a for a in rows(REP / "dynamic_verified.csv") if a["model"] == "meshgraphnet_ar"}
    record(
        d,
        dict(
            order=order,
            stride=4,
            nominal_dt_ms=2,
            tail="strict_2ms",
            mask="nonrigid_shell_incidence",
            core=sha(V / "src/l2_core.py"),
            seed_state="FE t0",
            dataset=sha(idx),
            models={e: a["model_sha256"] for e, a in aa.items()},
            torch=torch.__version__,
            src632=sha(COMP / "work/src632/src/crashbench/models/baselines/surrogates.py"),
        ),
    )
    for ex in order:
        try:
            run(aa[ex], d)
        except Exception:
            traceback.print_exc()
    assert len(list(d.glob("E??_*.json"))) == 118
    print("COMPLETE", now(), flush=True)
