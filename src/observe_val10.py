from pc_link import *
import numpy as np, traceback

R = P(__file__).resolve().parents[1]
o = R / "out/pc_val10"
root = "Phase02/geometry_v2/P2_VAL10"
q = rd(R / "run/dispatch10/manifest.json")
remote = "root=v.parents[1]/" + repr(root) + "\n"


def check():
    info = json.loads(
        pc(
            remote
            + r"""
import re
a=get(root/'live.json')
rr={x.parent.name:get(x)for x in (root/'runs').glob('*/receipt.json')}
f=root/'runs'/a['k']/'engine.log'
if f.exists():
 t=re.findall('TIME= +([\\d.]+) +\\n?',f.read_text('latin1')[-3800:])
 s=re.findall('FRAME=.+?TIME= +([\\d.]+)',f.read_text('latin1')[-5800:])
 if s:a['sim_ms']=s[-1]
print(json.dumps(dict(accepted=get(root/'received.json'),consumer=get(root/'consumer.json'),live=a,receipts=rr)))
""",
            90,
        )
    )
    assert info["consumer"]["manifest"] == sha(R / "run/dispatch10/manifest.json")
    dump(o / "live.json", info)
    for k, result in info["receipts"].items():
        d = o / k
        d.mkdir(exist_ok=True)
        if (d / "verified.json").exists():
            continue
        f = d / "history.npz"
        path = root + "/runs/" + k + "/history.npz"
        if not f.exists():
            t = f.with_suffix(".partial")
            with t.open("wb") as h:
                subprocess.run(
                    cmd,
                    input=(
                        base
                        + "\nwith (v.parents[1]/"
                        + repr(path)
                        + ").open('rb')as f:shutil.copyfileobj(f,sys.stdout.buffer)\n"
                    ).encode(),
                    stdout=h,
                    check=True,
                    timeout=480,
                )
            assert sha(t) == result["history"]
            os.replace(t, f)
        assert sha(f) == result["history"]
        data = np.load(f)
        z = data["a"]
        a = rd(R / "out/decks" / k / (k + ".json"))
        assert z.shape[0] == result["samples"] and np.isfinite(z).all()
        force = a["params"]["mass"] * z[:, 3]
        assert (
            abs(force.max() - result["peak_kN"]) < 1.0e-6
            and abs(z[force.argmax(), 0] - result["peak_ms"]) < 1.0e-6
        )
        dump(
            d / "verified.json", dict(result, source=sha(f), commit=commit(R), at=now())
        )
    live = info["live"]
    n = len(info["receipts"])
    ok = sum(a["accepted"] for a in info["receipts"].values())
    note = {
        "starter": "시작 처리",
        "engine": "충돌 해석",
        "wait": "메모리·디스크·솔버 대기",
        "checked": "현장 검산",
        "verify": "이력 추출 중",
        "QC_hold": "품질 검토 대기",
        "review": "오류 확인 필요",
        "val_FE_complete": "검증용 해석 종료",
    }.get(live["stage"], live["stage"])
    m = live.get("sim_ms", "")
    ms = (" " + m + " ms") if m else ""
    msg = f"### Drive 노트북 인계 P2_VAL10\n- 수신 확인. 연구2 01·02 검증 설계 16건 중 해석·이력 회수 {n}, QC 통과 {ok}. 최근 {live['k']} {note}{ms}. 시험 응답은 열지 않았습니다."
    if live["stage"] == "review":
        msg += "\n- " + live["detail"].splitlines()[-1][:140]
    print(now(), msg, flush=True)
    (R / "out/status14.md").write_text(msg)
    return live["stage"] in ("val_FE_complete", "QC_hold", "review")


if __name__ == "__main__":
    if not (o / "run.json").exists():
        record(
            o,
            dict(
                request=sha(R / "run/dispatch10/manifest.json"),
                commit=commit(R),
                period=90,
            ),
        )
    while True:
        try:
            if check():
                break
        except Exception:
            traceback.print_exc()
        time.sleep(90)
