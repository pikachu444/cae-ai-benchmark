"""Read-only recovery of a stopped E8 worker. Never clear STOP or reassign its wave."""
from context import V, now, commit, rd, sha, dump
from protocol7 import json_sha
from pc_link import pull, pc
import json
import torch

root = V / "out/review15/pc/utf8"
remote = "P1_E8_15_UTF8"
worker = rd(root / "manifest.json")
plan = worker["plan"]
spec = plan["jobs"][0]
job = spec["id"]


def collect():
    assert __debug__ and rd(root / (job + ".exit.json"))["code"] != 0
    assert not (V / "out/review10/datasets/thermal/confirmed.json").exists()
    assert not (V / "out/review10/cae-main-thermal-v10").exists()
    checks = json.loads(pc(f"p=v/{remote!r}\nj={job!r}\n" + """
import psutil
assert (p/'STOP').is_file() and not psutil.pid_exists(get(p/'pid.json')['pid'])
assert get(p/'pid.json')['job']==j
assert [x.name for x in p.glob('*.once')]==[j+'.once']
names=['issue.json','events.jsonl','runtime.json','identity.json','pause.pt']
print(json.dumps({n:sha(p/j/n) for n in names}))
"""))
    dest = root / "paused" / job
    dest.mkdir(parents=True, exist_ok=True)
    for key, expected in checks.items():
        pull(dest / key, remote + "/" + job + "/" + key, expected)
    issue = rd(dest / "issue.json")
    event = json.loads((dest / "events.jsonl").read_text().splitlines()[-1])
    record = torch.load(dest / "pause.pt", weights_only=True, map_location="cpu", mmap=True)
    assert event["event"] == "stopped"
    assert issue["pause"] == checks["pause.pt"]
    assert issue["message"] == event["reason"] == record["stopped"] == "RAM_below_3_GiB"
    assert event["session"] == record["worker"] == rd(dest / "identity.json")["session"]
    assert record["session"] == worker["session"]
    assert record["run_id"] == plan["run_id"] == event["run_id"]
    assert record["spec"] == spec and record["commit"] == plan["tag"]
    assert record["config_sha256"] == json_sha([plan, spec])
    assert record["updates"] == event["step"] == record["samples"] == record["supervised_times"]
    assert record["state"] and record["optimizers"] and record["pool"]
    assert all(torch.isfinite(t).all() for t in record["state"].values())
    result = dict(at=now(), commit=commit(), code=sha(__file__), config=record["config_sha256"],
                  train=plan["tag"], updates=record["updates"], stop=event["reason"],
                  stopped_unix=event["unix"], files=checks, id=job, held=len(plan["jobs"])-1)
    dump(root / "verified_pause.json", result)
    (V / "out/status00-!0015pc.md").write_text(
        f"- 노트북 전용 E8 6건 중 GeoTransolver {record['updates']}/8,000회 후 여유 RAM 3 GiB 미만 감지로 중단. "
        f"체크포인트 회수 후 SHA-256·설정·갱신 횟수 검산 완료. 후속 5건 보류. "
        f"Kaggle 배정 차단 유지. Phase01/v2/out/review15/pc/utf8/verified_pause.json 참조."
    )
    print(result["id"], result["updates"], checks["pause.pt"], result["stop"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    collect()
