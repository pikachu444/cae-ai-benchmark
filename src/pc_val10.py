"""Consume the signed-off Drive manifest on the laptop. No second dispatch."""

from pathlib import Path as P
import sys, csv, json, hashlib, os, time, subprocess, traceback, shutil, re, psutil
import numpy as np

source = P(__file__).resolve().parent
base = source.parent
study = P("C:/SourceCodes/crashtral-study")
sys.path.insert(0, str(study))
from sims import qc

oc = P("C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant")
ex = oc / "exec"
h3 = oc / "extlib/h3d/lib/win64"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rd(p):
    return json.loads(p.read_bytes())


def save(p, q):
    t = p.with_suffix(".part")
    t.write_text(json.dumps(q, allow_nan=False, indent=1), encoding="utf8")
    os.replace(t, p)


def tool(d, t, args):
    env = {
        **os.environ,
        "RAD_CFG_PATH": str(oc / "hm_cfg_files"),
        "RAD_H3D_PATH": str(h3),
        "OMP_NUM_THREADS": "2",
        "KMP_STACKSIZE": "400m",
        "TEMP": str(d),
        "TMP": str(d),
        "PATH": os.pathsep.join(
            [
                str(oc / "extlib/hm_reader/win64"),
                str(h3),
                str(oc / "extlib/intelOneAPI_runtime/win64"),
                os.environ["PATH"],
            ]
        ),
    }
    with (d / (t + ".log")).open("xb") as f:
        subprocess.run(
            [str(ex / (t + "_win64.exe"))] + args,
            env=env,
            cwd=d,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )


def status(k, stage, **q):
    save(base / "live.json", dict(k=k, stage=stage, at=time.time(), **q))


def review(d, k, m):
    log = (d / (k + "_0001.out")).read_text("latin1")
    assert "NORMAL TERMINATION" in log and "ERROR TERMINATION" not in log
    raw = (d / (k + ".h3d")).read_bytes()
    assert b"Max_Displacement" in raw and b"Maximum Contact Forces Over time" in raw
    del raw
    hist = d / (k + "T01")
    if not (d / (hist.name + ".csv")).exists():
        tool(d, "th_to_csv", [hist.name])
    fp = d / (hist.name + ".csv")
    hd, t = fp.read_bytes().split(b"\n", 1)
    if hd.count(b"two_stage_single_cell") == 18:
        hd = hd.replace(b"two_stage_single_cell", b"box_group_1", 9).replace(
            b"two_stage_single_cell", b"box_group_2"
        )
        fp = d / "unique.csv"
        fp.write_bytes(hd + b"\n" + t)
    del t
    rows = qc.read_history(fp)
    node = m["impactor_node"]
    mass = m["params"]["mass"]
    keys = (
        ["time"]
        + ["DATABASE_HISTORY_NODE " + str(node) + " " + x for x in ["DZ", "VZ", "AZ"]]
        + [
            next(k for k in rows[0] if k.startswith("TH-INTER 2 ") and k.endswith(s))
            for s in (" FNZ", " FTZ")
        ]
        + [
            "ADDED MASS",
            "INTERNAL ENERGY",
            "KINETIC ENERGY",
            "CONTACT ENERGY",
            "HOURGLASS ENERGY",
            "TIME STEP",
            "ROTATION ENERGY",
            "EXTERNAL WORK",
        ]
    )
    he = [s for s in rows[0] if s.endswith(" HE")]
    a = np.array([[r[x] for x in keys + he] for r in rows])
    del rows
    assert np.isfinite(a).all() and len(a) > 1
    np.savez_compressed(d / "history.npz", a=a, keys=keys + he)
    t, u, v, az, fn, ft = a.T[:6]
    dt = a[:, 11]
    f = az * mass
    peak = int(f.argmax())
    inc = (dt[:-1] + dt[1:]) * 0.5
    contact = -np.diff(fn + ft)[1:] / inc[:-1]
    mom = mass * np.diff(v)[1:] / inc[:-1]
    touched = t[np.abs(f) > 1e-6]
    quiet = t[-1] - touched[-1] if len(touched) else 0
    end = bool(quiet >= 1 and v[-1] > 0 and peak < len(t) - 1)
    denom = a[-1, 7]
    en = a[:, 7] + a[:, 8] + a[:, 12]
    en0 = en[0] + a[:, 13] - a[0, 13]
    drift = float(np.max(abs(en / en0 - 1)))
    mask = a[:, 7] > 1e-6 * en[0]
    hg = float(np.max(abs(a[mask, 10] / a[mask, 7])))
    phe = float(sum(abs(a[-1, len(keys) :])) / denom) if he and denom > 0 else None
    step, err = qc._engine_metrics(log)
    drop = max(step, float(dt[0] / dt.min()))
    drift = max(drift, max(b for _, b in err))
    added = float(abs(a[:, 6]).max())
    cycles = int(re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", log)[1])
    accepted = bool(
        he
        and phe is not None
        and 0 <= phe < 0.1
        and hg < 0.1
        and drift < 0.05
        and drop < 10
        and end
        and added < 1.0e-6
        and not re.search("NEGATIVE VOLUME", log, re.I)
        and len(t) == cycles
        and t[-1] >= 60.04
        and np.all(np.diff(t) > 0)
        and abs(contact.max() / f[peak] - 1) < 0.05
        and abs(mom.max() / f[peak] - 1) < 0.05
    )
    return dict(
        case=k,
        accepted=accepted,
        completed=True,
        needs_extension=not end,
        cycles=cycles,
        samples=len(t),
        t_ms=t[-1],
        last_v=v[-1],
        quiet_ms=quiet,
        peak_kN=f[peak],
        peak_ms=t[peak],
        contact_kN=contact.max(),
        momentum_kN=mom.max(),
        added_kg=added,
        energy=drift,
        dt_drop=drop,
        hg=hg,
        part_he=phe,
        he_channels=len(he),
        history=sha(d / "history.npz"),
        h3d=sha(d / (k + ".h3d")),
    )


def job(m, c):
    k = m["key"]
    d = base / "runs" / k
    assert m["split"] == "val" and re.fullmatch("G0[12][a-f0-9]{7}", k)
    assert not d.exists()
    while True:
        if (base / "STOP").exists():
            raise InterruptedError("STOP before next job")
        mem = psutil.virtual_memory().available / 2**30
        space = shutil.disk_usage(base).free / 2**30
        busy = any(
            p.name().lower().startswith(("engine_win64", "starter_win64"))
            for p in psutil.process_iter()
        )
        if mem >= 3.75 and space > 24 and not busy:
            break
        status(k, "wait", free=mem, disk=space, other_FE=busy)
        time.sleep(60)
    d.mkdir(parents=True, exist_ok=False)
    for suf in ("k", "json", "rad"):
        src = source / (k + "." + suf)
        assert sha(src) == m[suf]
        dst = d / (k + ("_0001.rad" if suf == "rad" else "." + suf))
        shutil.copyfile(src, dst)
    cfg = dict(
        input=m,
        programs=c["programs"],
        threads=2,
        queue=sha(source / "manifest.json"),
        version=c["commit"],
    )
    save(
        d / "run.json",
        dict(
            config=cfg,
            config_sha256=hashlib.sha256(
                json.dumps(cfg, sort_keys=True).encode()
            ).hexdigest(),
            commit=c["commit"],
            start=time.time(),
        ),
    )
    status(k, "starter")
    tool(d, "starter", ["-i", k + ".k", "-np", "1", "-nt", "2"])
    rst = d / (k + "_0000_0001.rst")
    assert rst.stat().st_size > 0
    deck = d / (k + "_0001.rad")
    shutil.copyfile(deck, d / "after_starter.txt")
    shutil.copyfile(source / (k + ".rad"), deck)
    assert sha(deck) == m["rad"]
    status(k, "engine")
    tool(d, "engine", ["-i", deck.name, "-nt", "2"])
    status(k, "verify")
    report = review(d, k, rd(source / (k + ".json")))
    save(d / "receipt.json", report)
    status(k, "checked", report=report)
    return report


if __name__ == "__main__":
    c = rd(source / "manifest.json")
    assert sha(P(__file__)) == c["worker"]
    for k, v in c["programs"].items():
        assert sha(ex / (k + "_win64.exe")) == v
    assert sha(P(qc.__file__)) == c["qc"]
    assert len(c["jobs"]) == len(set(a["key"] for a in c["jobs"])) == 16
    with (base / "consumer.json").open("x") as f:
        json.dump(
            dict(
                pid=os.getpid(), at=time.time(), manifest=sha(source / "manifest.json")
            ),
            f,
        )
    try:
        for m in c["jobs"]:
            z = job(m, c)
            if not z["accepted"]:
                status(m["key"], "QC_hold", report=z)
                break
        else:
            status(m["key"], "val_FE_complete")
    except Exception:
        status(m["key"], "review", detail=traceback.format_exc()[-1200:])
        raise
