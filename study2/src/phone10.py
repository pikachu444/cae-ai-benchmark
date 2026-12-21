"""Non-overlapping phone development cases, frozen 4 layers, no test access."""

from context import *
import panel10 as panel, quality09, psutil, shutil, traceback
from pair09 import measure

R = panel.base
root = R / "out/phone10"
quality09.root = root
msg = R / "out/status13.md"
spec = R / "conf/split.csv"


def run():
    assert (
        sha(spec) == "e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526"
    )
    jobs = [
        a for a in rows(spec) if a["split"] in ("train", "val") and a["case"] == "09"
    ]
    assert len(jobs) == 40 and sum(x["split"] == "train" for x in jobs) == 32
    if not (root / "run.json").exists():
        record(
            root,
            dict(
                code=commit(R),
                split=sha(spec),
                solver=sha(shutil.which("ccx")),
                jobs=jobs,
            ),
        )
    done = []

    def status(what):
        msg.write_text(
            f"### 연구2 09 정적 학습·검증 해석\n- 선형 4층, 국부 0.30 mm. 회수 검산 {len(done)}/40건. 기존 품질 보정 2건 포함. 시험 제외. {what}"
        )

    for a in jobs:
        key = a["key"]
        tag = key + "_L4_H30"
        src = R / "out/sensitivity" if a["group"] == "09train0" else root
        old = src != root
        d = src / (tag + "_Q1")
        try:
            if (root / "STOP").exists():
                return
            status(key + " 확인 중")
            if not old:
                before = src / tag
                if not before.exists():
                    f = R / "out/phone/step" / (key + ".step")
                    assert (
                        sha(f) == rd(R / "out/meta" / (key + ".json"))["artifact_sha"]
                    )
                    panel.make(tag)
                if rd(before / "mesh.json")["minSICN"]["PANEL"] >= 0.03:
                    d = before
                else:
                    quality09.stage(a)
                if not (d / "run.json").exists():
                    record(
                        d,
                        dict(
                            code=commit(R),
                            deck=sha(d / "fe.inp"),
                            split=sha(spec),
                            solver=sha(shutil.which("ccx")),
                        ),
                    )
                if not (d / "run.log").exists():
                    while (
                        psutil.virtual_memory().available < 4900 * 1024**2
                        or shutil.disk_usage(d).free < 18 * 2**30
                    ):
                        time.sleep(80)
                    if (root / "STOP").exists():
                        return
                    print(now(), key, "solve", flush=True)
                    panel.solve(d.name)
                assert (
                    "Job finished" in (d / "run.log").read_text()
                    and "*ERROR" not in (d / "run.log").read_text()
                )
                if not (d / "result.json").exists():
                    dump(d / "result.json", measure(d))
            r = rd(d / "result.json")
            assert (
                abs(r["rf_z_half_N"] - 2) < 0.001
                and sha(d / "fe.inp") == r["deck"]
                and rd(d / "mesh.json")["minSICN"]["PANEL"] >= 0.03
            )
            done.append(
                dict(
                    key=key,
                    split=a["split"],
                    path=str(d.relative_to(R)),
                    reused=old,
                    disp=sha(d / "u.npz"),
                    **r,
                )
            )
            table(root / "checked.csv", done)
            print(now(), key, r, flush=True)
        except Exception:
            traceback.print_exc()
            if panel.g.isInitialized():
                panel.g.finalize()
    status("검산 완료" if len(done) == 40 else "미검산 건 확인 필요")
    if len(done) == 40:
        dump(root / "complete.json", dict(sha=sha(root / "checked.csv")))


if __name__ == "__main__":
    run()
