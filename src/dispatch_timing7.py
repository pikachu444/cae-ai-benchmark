"""Single owner. The laptop only profiles temporary GPU updates. No production launcher or GPU queue."""

from pc_link import pc, deliver
from context import V, COMP, sha, record, rd, commit, dump, subprocess, json
import sys

root = V / "out/review7"
inputs = root / "timing_input"
models = [
    "lite-5M",
    "lite-29M",
    "meshgraphnet",
    "meshgraphnet_ar",
    "transolver",
    "geotransolver",
    "figconvunet",
]


def stage(tag, names):
    out = root / tag
    payload = out / "delivery"
    payload.mkdir(parents=True)
    for src in (V / "src/armadillo").glob("*.py"):
        code = src.read_text()
        # Precomputed geometry and no mixed-solid query in this laptop test.
        if src.name == "adapter.py":
            code = code.replace("from .geometry import routing", "").replace(
                "    route = routing(mesh, config)",
                "    from .geometry import routing\n    route = routing(mesh, config)",
            )
        if src.name == "mixed.py":
            code = code.replace("from scipy.sparse import csr_matrix", "").replace(
                "    graph = csr_matrix",
                "    from scipy.sparse import csr_matrix\n    graph = csr_matrix",
            )
        compile(code, src.name, "exec")
        (payload / src.name).write_text(code)
    paths = {"armadillo/" + p.name: p for p in payload.glob("*.py")}
    paths.update(
        {
            p.name: p
            for p in [
                V / "conf/armadillo.json",
                V / "src/timing7_gpu.py",
                V / "src/l2_core.py",
                V / "src/fit_l2.py",
                *inputs.glob("E*"),
            ]
        }
    )
    base = COMP / "work/src632/src"
    paths_base = {
        str(p.relative_to(base)): sha(p)
        for p in (base / "crashbench").rglob("*.py")
        if p.relative_to(base).parts[1] in ("models", "data", "train", "__init__.py")
    }
    spec = dict(
        intent="timing_only",
        warmup=2,
        measure=5,
        batch=1,
        seed=41,
        models=names,
        commit=commit(),
        examples=rd(inputs / "ready.json"),
        files={key: sha(path) for key, path in paths.items()},
        sources=paths_base,
        base="C:/SourceCodes/CAE-AI-Benchmark/Phase01/v2/dyn01/code",
        data="C:/SourceCodes/crashtral-study/data",
        min_ram_gib=2,
        guard_gib=2.20,
        deadline_s=420,
        armadillo=sha(V / "conf/armadillo.json"),
        timing_input=sha(inputs / "run.json"),
    )
    record(out, spec)
    dump(out / "manifest.json", spec)
    paths["manifest.json"] = out / "manifest.json"
    note = out / ("HANDOFF_laptop_" + tag + ".md")
    note.write_text(f"""# {tag} · RTX 3060 속도 실측
리더 지시 4번에 따른 일회성 시간 측정입니다. 실행 주체는 기존 Oracle–노트북 연결 한 곳입니다. 사람이 별도로 실행하지 않습니다. FE 유지, 본학습 및 가중치 저장 금지. 검증·시험 데이터 접근 금지.
- E03·E07·E10 학습 입력. 대상 {", ".join(names)}. 배치 1, 준비 2회, 측정 5회. 모델별·예제별 중앙값과 최대 GPU 할당 메모리 기록.
- 여유 RAM 2 GiB 이상. 2.20 GiB 안전선에서 해당 측정만 중단합니다. 자동 재실행 없음.
- 커밋 {commit()}, 설정 SHA-256 {sha(out / "manifest.json")}. 비공개 로컬 경로 Phase01/v2/{tag}.
""")
    dest = "gdrive:crashtral-study/" + note.name
    subprocess.run(["rclone", "copyto", str(note), dest, "--immutable"], check=True)
    assert subprocess.check_output(["rclone", "cat", dest]) == note.read_bytes()
    print("spec verified", flush=True)
    print(deliver(tag, paths), flush=True)
    result = json.loads(
        pc(
            "p=v/"
            + repr(tag)
            + "\n"
            + r"""
import psutil
spec=get(p/'manifest.json')
for name,expected in spec['files'].items():assert sha(p/name)==expected
base=P(spec['base'])
diff=[name for name,h in spec['sources'].items() if not (base/name).exists()or sha(base/name)!=h]
print(json.dumps(dict(diff=diff,ram=psutil.virtual_memory().available/2**30)))
"""
        )
    )
    print(result, flush=True)
    dump(out / "staged.json", result)


def measure(tag):
    out = root / tag
    if rd(out / "staged.json")["diff"]:
        raise ValueError("unverified dependency")
    result = pc(
        "p=v/"
        + repr(tag)
        + "\n"
        + r"""
import psutil
cfg=get(p/'manifest.json')
pre=psutil.virtual_memory().available/2**30
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().strip().split(',')
if pre<2.65 or int(gpu[0])<4800 or int(gpu[1])>12:raise RuntimeError('preflight resources '+str((pre,gpu)))
with (p/'once.json').open('x')as stream:json.dump(dict(manifest=sha(p/'manifest.json'),at=time.time(),pre=pre),stream)
start=time.monotonic()
lowest=pre
reason="exit"
with (p/'console.log').open('xb')as log:
 child=subprocess.Popen([sys.executable,'-Bu',str(p/'timing7_gpu.py')],cwd=p,stdout=log,stderr=subprocess.STDOUT,
     env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'})
 while child.poll() is None:
  lowest=min(lowest,psutil.virtual_memory().available/2**30)
  if lowest<cfg['guard_gib'] or time.monotonic()-start>cfg['deadline_s']:
   reason="RAM" if lowest<cfg['guard_gib'] else "deadline"
   child.terminate()
   child.wait()
   break
  time.sleep(.025)
stats=dict(start_gib=pre,lowest_gib=lowest,elapsed=time.monotonic()-start,code=child.returncode,reason=reason)
(p/'exit.json').write_text(json.dumps(stats))
print(json.dumps(stats))
""",
        timeout=470,
    )
    print(result, flush=True)


def read(tag):
    out = root / tag
    evidence = json.loads(
        pc(
            "p=v/"
            + repr(tag)
            + "\n"
            + r"""
print(json.dumps(dict(manifest=sha(p/'manifest.json'),exit=get(p/'exit.json')if(p/'exit.json').exists()else None,
 records=[json.loads(x)for x in (p/'timings.jsonl').read_text().splitlines()]if(p/'timings.jsonl').exists()else [],
 tail=(p/'console.log').read_bytes()[-1350:].decode('utf-8','replace') if(p/'console.log').exists()else "")))
"""
        )
    )
    assert evidence["manifest"] == sha(out / "manifest.json")
    if evidence["exit"]:
        dump(out / "collected.json", evidence)
    print(len(evidence["records"]), evidence["exit"], evidence["tail"][-580:])


if __name__ == "__main__":
    action, tag = sys.argv[1:3]
    assert (
        tag.startswith("P1_TIME07") and tag.isalnum() or tag in ["P1_TIME07", "P1_TIME07B", "P1_TIME07C"]
    )
    if action == "stage":
        stage(tag, sys.argv[3:] or models)
    elif action == "measure":
        measure(tag)
    elif action == "read":
        read(tag)
