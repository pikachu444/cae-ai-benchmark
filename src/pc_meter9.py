"""Drive single-owner handoff to the existing laptop. The sole execution is a guarded speed meter."""

from context import V, rd, sha, dump, record, commit, table
from pc_link import pc, deliver
import subprocess, zipfile, io, base64, lzma, json, sys

R = V / "out/review9"
TAG = "P1_TIME09"
OUT = R / TAG
PRECHECK = """
import psutil
live=get(v.parents[1]/'Phase02/geometry_v2/P2_GEO01/live.json')
assert live['stage']=='train_FE_complete'
assert not any(p.name().lower().startswith(('starter_win64','engine_win64')) for p in psutil.process_iter())
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().split(',')
assert int(gpu[0])>4800 and int(gpu[1])<12
pre=psutil.virtual_memory().available/2**30
assert pre>=4.35,pre
p=v/'P1_TIME09'
"""


def stage():
    from dispatch9 import bundle
    from context import rows

    (wheel,) = (R / "pc-wheel").glob("*.whl")
    assert (
        sha(wheel) == "d30e57c72013c2a4fe441c2fcb8e77b14e152ad48b5464858e07e2ad9fbfceff"
    )
    assert (
        len(
            list(
                (V.parents[1] / "Phase02/geometry_v2/out/pc_01").glob("*/verified.json")
            )
        )
        == 64
    )
    print(pc(PRECHECK + "print(pre)"), flush=True)
    folder = OUT / "payload"
    folder.mkdir(parents=True, exist_ok=False)
    archive = folder / "code.zip"
    digest, encoded = bundle()
    archive.write_bytes(lzma.decompress(base64.b64decode(encoded)))
    assert sha(archive) == digest
    files = {p.name: p for p in [archive, wheel, V / "src/pc_clock9.py"]}
    names = {}
    for ex in ["E03", "E07", "E10"]:
        rid = rd(R / "prepared" / (ex + ".json"))["train"][0]
        names[ex] = rid
        for item in [ex, rid]:
            path = R / "prepared" / (item + ".pt")
            assert sha(path) == rd(R / "prepared/ready.json")[path.name]
            files[path.name] = path
    rates = rd(V / "conf/decision_v9.json")["lr"]["anchors"]
    spec = dict(
        files={n: sha(p) for n, p in files.items()},
        inputs=names,
        rates=rates,
        warm=2,
        keep=5,
        commit=commit(),
        task="meter_only",
        deadline_s=450,
        guard_gib=3.30,
    )
    record(OUT, spec)
    dump(OUT / "manifest.json", spec)
    files["manifest.json"] = OUT / "manifest.json"
    note = OUT / "HANDOFF_laptop_P1_TIME09.md"
    note.write_text(f"""# P1_TIME09 · 노트북 성능 계측
기존 PC 담당 경로에서 Codex가 한 번만 집행합니다. 사람이 재실행하지 않습니다. 연구2 해석 배치 64건 종료 확인 후 학습 자료의 E03·E07·E10 첫 설계에서 모델별 준비 2회, 측정 5회, 배치 1입니다. LR 탐색 및 본학습과 독립된 속도 계측입니다. 새 경로 Phase01/v2/P1_TIME09에 한정하고 기존 Python 환경은 변경하지 않습니다. 가용 메모리 4.35 GiB 이상에서 진입하며 3.30 GiB에서 계측을 중단합니다. 커밋 {commit()}, 설정 SHA-256 {sha(OUT / "manifest.json")}.
""")
    remote = "gdrive:crashtral-study/" + note.name
    subprocess.run(["rclone", "copyto", str(note), remote, "--immutable"], check=True)
    assert subprocess.check_output(["rclone", "cat", remote]) == note.read_bytes()
    for name, path in files.items():
        print(name, deliver(TAG, {name: path}), flush=True)
    status = pc(
        """
import zipfile
p=v/"P1_TIME09"
spec=get(p/"manifest.json")
assert not (p/"once.json").exists()
for name,digest in spec["files"].items():assert sha(p/name)==digest
for archive,folder in [(next(p.glob("*.whl")),"vendor"),(p/"code.zip","app")]:
  with zipfile.ZipFile(archive) as z:
    for n in z.namelist():assert (p/folder/n).resolve().is_relative_to((p/folder).resolve())
    z.extractall(p/folder)
print(sha(p/"manifest.json"))
""",
        120,
    )
    assert status.strip() == sha(OUT / "manifest.json")
    dump(OUT / "staged.json", dict(sha=status.strip()))


def run():
    assert rd(OUT / "staged.json")["sha"] == sha(OUT / "manifest.json")
    payload = (
        PRECHECK
        + """
spec=get(p/"manifest.json")
assert sha(p/"manifest.json")==expected
with (p/'once.json').open("x") as f:json.dump(dict(at=time.time(),manifest=expected),f)
start=time.monotonic()
low=pre
reason="exit"
with (p/"console.log").open("xb") as log:
 proc=subprocess.Popen([sys.executable,'-Bu',str(p/'pc_clock9.py')],cwd=p,stdout=log,stderr=subprocess.STDOUT,
  env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','TORCH_COMPILE_DISABLE':'1','CUDA_MODULE_LOADING':'LAZY','WANDB_MODE':'offline','HF_HUB_OFFLINE':'1','OPENBLAS_NUM_THREADS':'1'})
 while proc.poll() is None:
  low=min(low,psutil.virtual_memory().available/2**30)
  if low<spec['guard_gib'] or time.monotonic()-start>spec['deadline_s']:
   reason='RAM' if low<spec['guard_gib'] else 'deadline'
   proc.terminate()
   proc.wait()
   break
  time.sleep(.01)
stats=dict(reason=reason,start_gib=pre,lowest_gib=low,code=proc.returncode,elapsed=time.monotonic()-start)
(p/'exit.json').write_text(json.dumps(stats))
print(json.dumps(stats))
"""
    )
    print(pc("expected=" + repr(sha(OUT / "manifest.json")) + "\n" + payload, 490))


def collect():
    data = json.loads(
        pc("""
p=v/'P1_TIME09'
print(json.dumps(dict(manifest=sha(p/'manifest.json'),exit=get(p/'exit.json') if (p/'exit.json').exists() else None,
 records=[json.loads(x) for x in (p/'events.jsonl').read_text().splitlines()] if (p/'events.jsonl').exists() else [],
 tail=(p/'console.log').read_bytes()[-900:].decode('utf8','replace') if (p/'console.log').exists() else "")))
""")
    )
    assert data["manifest"] == sha(OUT / "manifest.json")
    if data["exit"]:
        dump(OUT / "collected.json", data)
    good = [x for x in data["records"] if x["kind"] == "measured"]
    print(
        len(good),
        data["exit"],
        [x for x in data["records"] if x["kind"] == "error"],
        data["tail"][-400:],
        flush=True,
    )
    if good:
        assert all(x["manifest"] == data["manifest"] and x["steps"] == 7 for x in good)
        table(OUT / "timing.csv", good)


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage()
    elif sys.argv[1] == "meter":
        run()
        collect()
    elif sys.argv[1] == "collect":
        collect()
