from context import *
import zipfile, itertools, io

R = P(__file__).resolve().parents[1]
r = R / "run/dispatch10"
split = R / "conf/split.csv"
proof = R / "out/verified.csv"
task = "P2_VAL10"
allcases = rows(proof)
assert len(allcases) == len({x["key"] for x in allcases}) == 180
assert sha(split) == "e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526"
for e in ("01", "02", "09"):
    a = [t for t in allcases if t["case"] == e]
    assert len(a) == 60 and {t["layout"] for t in a if t["split"] == "structure"} == {
        "C"
    }
    assert all(t["layout"] != "C" for t in a if t["split"] != "structure")
    assert [
        sum(t["split"] == s for t in a)
        for s in ("train", "val", "interp", "extra", "structure")
    ] == [32, 8, 8, 8, 4]
assert all(
    all(
        i[k] == next(t for t in allcases if i["key"] == t["key"])[k]
        for k in ("case", "group", "split", "geom_hash", "layout")
    )
    for i in rows(split)
)
worker = R / "src/pc_val10.py"
compile(worker.read_text(), str(worker), "exec")
r.mkdir(exist_ok=False, parents=True)
packet = r / (task + ".zip")
jobs = []
cfg = dict(
    commit=commit(R),
    worker=sha(worker),
    split=sha(split),
    proof=sha(proof),
    qc="d0a4d8dcb8cb6947ea1f64e81a1132b2efbdda22df78e24c56a687f48a3a7aec",
    programs=dict(
        starter="606b8d9785bb79305ede5e1467fff6e07331678ae619fe9d4e118df6c5c1309e",
        engine="7530cba04c5e73fa93167496d5e11476318084c84fff9c6b0dfccc35267a81a9",
        th_to_csv="ad5b8a76b5a13aa695616f15af400ad1ea344a1afb37a2480f17aaa0ec758d01",
    ),
    jobs=jobs,
)
with zipfile.ZipFile(packet, "x", compression=8) as z:
    z.write(worker, worker.name)
    for j in range(4):
        for layout in range(2):
            for e in ("01", "02"):
                a = [t for t in allcases if t["group"] == e + "val" + str(j)][layout]
                k = a["key"]
                f = R / a["file"]
                g = f.with_suffix(".json")
                assert (
                    a["split"] == "val"
                    and sha(f) == a["artifact_sha"]
                    and f.name == k + ".k"
                )
                assert rd(g)["params"]["end_time"] == 60.05
                h = f"/H3D/DT\n0 0.05\n/H3D/NODA/DIS\n/H3D/NODA/DIS/TMAX\n/H3D/NODA/CONT/TMAX\n/RUN/{k}/1/\n60.05\n/TFILE/4\n0\n/STOP\n0 0 0 1 1\n/PARITH/OFF\n/TH/TITLE\n"
                z.write(f, f.name)
                z.write(g, g.name)
                z.writestr(k + ".rad", h)
                jobs.append(
                    dict(
                        key=k,
                        layout=a["layout"],
                        split="val",
                        k=sha(f),
                        json=sha(g),
                        rad=hashlib.sha256(h.encode()).hexdigest(),
                    )
                )
    dump(r / "manifest.json", cfg)
    z.write(r / "manifest.json", "manifest.json")
assert len(set(q["key"] for q in jobs)) == len(jobs) == 16
with zipfile.ZipFile(packet) as z:
    assert z.testzip() == None and len(z.namelist()) == 50
assert not {j["key"] for j in jobs} & {
    j["key"] for j in rd(R / "run/dispatch01/manifest.json")["jobs"]
}
msg = f"""# P2_VAL10 · 노트북 OpenCourant 검증 설계 16건
기존 담당 경로에서 한 번만 접수합니다. 수동 재실행은 하지 않습니다.
연구2 01·02 검증 설계 각 8건이며 학습 64건과 시험 40건은 제외합니다. 학습과 같은 60.05 ms, TMAX 및 매 주기 이력, 동일한 품질 기준과 바이너리를 사용합니다. 3 GiB 여유와 실행 여유분을 확인하고 다른 해석이 없을 때 한 건씩 처리합니다. 연구1 대기열과 GPU 작업은 시작하지 않습니다. 결과 위치는 Phase02/geometry_v2/P2_VAL10입니다.
소스 {commit(R)}, 분할 {sha(split)}, 배포 파일 {sha(packet)}.
"""
(r / "HANDOFF_laptop_P2_VAL10.md").write_text(msg)
dump(
    r / "run.json",
    dict(
        commit=commit(R),
        config_sha256=sha(r / "manifest.json"),
        packet=sha(packet),
        request=sha(r / "HANDOFF_laptop_P2_VAL10.md"),
        at=now(),
    ),
)
print(jobs[0]["key"], jobs[1]["key"], packet.stat().st_size, sha(packet))
