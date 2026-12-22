"""Trace the first invalid state without mutating the production code, loads or integration step."""

import sys, subprocess
import numpy as np
from context import rd, sha, rows, record, now, dump, table
from impact32 import D, BASE, dynamic, multi, HA, SOL, DEST, commit


def instrumentation(src):
    def patch(old, new):
        nonlocal src
        assert src.count(old) == 1
        src = src.replace(old, new)

    patch(
        "double rr=dot(off,off);",
        """double rr=dot(off,off);
        if(!isfinite(rr)){
            fprintf(stderr,"contact projection %d %d %d %d\\n",p.i,p.a,p.b,p.c);
            throw runtime_error("contact projection");
        }""",
    )
    patch(
        "model.forces(x.data(),v.data(),f.data(),dt);",
        """auto inspect=[&](const char *stage){
        for(int i:model.active)if(!isfinite(dot(f[i],f[i]))) {
            fprintf(stderr,"nonfinite force node %d\\n",i);
            throw runtime_error(stage);
        }
    };
    model.forces(x.data(),v.data(),f.data(),dt);
    inspect("shell");""",
    )
    patch(
        "contact_list.detect(x.data(),self_peak,v.data(),f.data(),friction,&model.elastic);",
        """inspect("plate");
        contact_list.detect(x.data(),self_peak,v.data(),f.data(),friction,&model.elastic);
        inspect("contact");""",
    )
    patch(
        "fill(f.begin(),f.end(),V{});",
        """try {
            fill(f.begin(),f.end(),V{});""",
    )
    patch(
        "cycles++;",
        """cycles++;
        } catch(const std::exception &error){
            double energy=model.elastic+model.dissip+.5*mass*vz*vz;
            for(int i:model.active)energy+=.5*model.mass[i]*dot(v[i],v[i]);
            double *d=diag+frame*10;
            d[0]=cycles;d[1]=t+s*dt;d[2]=dt;d[6]=peak;d[8]=energy/initial;d[9]=self_peak;
            fprintf(stderr,"cause=%s start_ms=%.12g step_ms=%.12g cycle=%d\\n",error.what(),d[1],dt,cycles);
            return -1000-frame;
        }""",
    )
    return "#include <cstdio>\n" + src


def main(key):
    assert key in ["G01a0182bb", "G01c6094eb", "G02614b070", "G02c2edc6e"]
    row = next(r for r in rows(BASE / "out/verified.csv") if r["key"] == key)
    assert row["split"] == "train"
    prior = rd(D / key[1:3] / "run.json")["config"]
    out = D / "trace" / key
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in prior["files"].items():
        data = subprocess.check_output(
            [
                "git",
                "-C",
                str(HA),
                "show",
                prior["solver"] + ":src/hidennbench/solvers/" + name,
            ]
        )
        (out / name).write_bytes(data)
        assert sha(out / name) == digest
    step = prior["pinned"]["step"]
    record(out, dict(original=prior, train=key, solver=prior["solver"]))
    src = out / "trace.cpp"
    src.write_text(instrumentation((out / "impact_assembly.cpp").read_text()))
    lib = out / "trace.so"
    subprocess.run(
        [
            *rd(DEST / "lock.json")["settings"]["compiler"],
            "-I",
            str(out),
            str(src),
            "-o",
            str(lib),
        ],
        check=True,
    )
    a, _ = dynamic(row)
    a["time"] = np.r_[np.arange(121) * 0.5, 60.05]
    try:
        multi.compute(a, lib, step)
    except ArithmeticError as exc:
        tb = exc.__traceback__
        while tb and tb.tb_frame.f_code != multi.compute.__code__:
            tb = tb.tb_next
        if tb is None:
            raise
        state = tb.tb_frame.f_locals
        frame = -1000 - state["rc"]
        assert 0 < frame < len(a["time"]), state["rc"]
        diag = state["diag"]
        entry = diag[frame]
        pred = state["pred"][:frame]
        np.savez_compressed(
            out / "prefix.npz", diag=diag[: frame + 1], u=pred, times=a["time"][:frame]
        )
        event = dict(
            key=key,
            cycle=int(entry[0]),
            start_ms=entry[1],
            step_ms=entry[2],
            platen_mm=entry[6],
            self_fraction=entry[9],
            ratio_partial=entry[8],
            last_ratio=diag[frame - 1, 8],
            frame=frame,
            src=sha(src),
            lib=sha(lib),
            at=now(),
        )
        table(out / "event.csv", [event])
        print(event)
    else:
        raise RuntimeError("exception not reproduced")


if __name__ == "__main__":
    main(sys.argv[1])
