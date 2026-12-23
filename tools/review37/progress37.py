"""Read-only aggregation of active development slots for the existing private publisher."""

import sys
import time
from datetime import datetime,timedelta
from context import V,rd,dump,sha,now,table,commit
from policy37 import D,TASKS,key,RATES
from effective36 import view,estimate,state,speed
from forecast34 import hourly,KST
from revision36 import PC,ROOT,MAIN,D as OLD,validate
from rollout37 import Revision,replacement
from monitor36 import OUT,diagnostic
from guard34 import mutex
from account36 import classify,intervals,stream,local,P


def overlay():
    q,plan=view()
    for model,r in q.get("output37",{}).get("decisions",{}).items():
        if not r.get("revision"):
            continue
        rev=Revision(model)
        assert r["revision"]==sha(rev.sign) and r["decision"]=="adopt"
        assert sha(rev.map)==rd(rev.sign)["files"]["map.json"]
        mapping=rd(rev.map)
        q=replacement(q,mapping,rd(rev.book))
        for k,new in mapping.items():
            plan[new]=dict(plan.pop(k),id=new)
    assert len(validate(q,plan))==102
    return q,plan


def reading(k,row):
    if not k.startswith("rms37-"):
        return state(k,row)
    root=Revision(row["spec"]["model"]).base
    observed=rd(root/"current.json")
    live=observed["states"][k]
    assert observed["known"] and live["job"]["run_id"]==row["run_id"]
    return live["state"],False


def pending_cost(tasks,live,weights,sizes):
    remaining=0.
    for k,s in tasks.items():
        fraction=1.
        if live.get("key")==k:
            fraction-=live.get("state",{}).get("step",0)/s["updates"]
            assert 0<=fraction<=1
        remaining+=fraction*hourly(s,weights,sizes)
    return remaining


def forecast(q,plan):
    weights=rd(PC/"summary.json")["forecast"]["per_update"]
    sizes=rd(V/"out/review22/mesh/sizes.json")
    factor=speed()
    e=estimate(q,plan,now(),weights,sizes,factor,reading)
    tasks={}
    completed=[]
    for t in TASKS:
        k=key(*t)
        w=D/"gpu"/k
        if (w/"receipt.json").exists():
            r=rd(w/"receipt.json")
            assert sha(w/"verified.json")==r["proof"]
            completed.append(r)
        else:
            tasks[k]=rd(w/"manifest.json")["jobs"][k]
    live=rd(D/"live.json") if (D/"live.json").exists() else {}
    comparison=pending_cost(tasks,live,weights,sizes)
    estimate_hours=e["conditional"]["regular_hours"]+comparison
    uncertain=[s for k,s in plan.items() if s["model"] in RATES and s["track"] in ("p1_dynamic","p2_collision")
               and q["jobs"][k]["stage"]=="verified" and s["model"] not in q.get("output37",{}).get("decisions",{})]
    possible=sum(hourly(s,weights,sizes) for s in uncertain)
    e.update(code=commit(),source=sha(__file__),comparison_regular_h=comparison,
             comparison_limited_h=comparison*factor,probes_done=len(completed),
             additional_if_all_adopt=len(uncertain),extra_limited_h=possible*factor)
    for label,h in (("regular",estimate_hours),("limited",estimate_hours*factor)):
        start=datetime.fromisoformat(e["at"]).astimezone(KST)
        e[label]={"hours":h,"end":(start+timedelta(hours=h)).isoformat(timespec="minutes")}
    return e,completed,live


def timing(plan):
    event=rd(P/"last_events.json")
    path=P/"power_events"/event["path"]
    assert sha(path)==event["sha"]
    periods=intervals(rd(path))
    frames=list(stream(PC/"device.jsonl"))+list(stream(OLD/"power.jsonl"))
    assert all(a["t"]<=b["t"] for a,b in zip(frames,frames[1:]))
    files=[(k,V/"out/review21"/k) for k in plan]
    files.extend((f.parent.name,f.parent) for f in D.glob("gpu/*/receipt.json"))
    answer=[]
    for k,w in files:
        if not (w/"verified.json").exists():continue
        v=rd(w/"verified.json")
        assert sha(w/"result.json")==v["result"] and sha(w/"run.json")==v["config"]
        j,r=rd(w/"run.json"),rd(w/"result.json")
        b,e=j["started"],r["ended"]
        assert j["run_id"]==r["run_id"]
        flags=classify(b,e,periods,frames,j.get("solo",True),event["at"]>=e)
        answer.append(dict(id=k,run_id=j["run_id"],start=local(b),end=local(e),**flags))
    return answer


def rowtext(sample):
    return (f'|{sample["model"]}|{sample["ex"]}|{sample["seed"]}|{sample.get("arm","본실행")}|'
            f'{sample["case_pct"]:.3f}|{sample["case_mm"]:.4f}|{sample["zero"]:.0f}|'
            f'{sample["train_mean"]:.2f}|{sample["matched_mean"]:.2f}|')


def status():
    q,plan=overlay()
    e,seen,live=forecast(q,plan)
    dump(D/"forecast.json",e)
    timing_rows=timing(plan)
    table(D/"timing.csv",timing_rows)
    at=datetime.fromisoformat(e["at"]).astimezone(KST)
    snap=[f'### 37차 출력 척도 검증과 본실행 · {at:%m월 %d일 %H시 %M분} KST',""]
    if list(D.glob("issue-*.json")):
        snap.append("인수인계 또는 실행 오류 기록이 있다. 재전송 전에 원격 실행과 장부 일치 여부를 확인한다.")
    labels={"adopt":"채택","retain":"원조건 유지"}
    decision=rd(OLD/"decision.json")
    snap.append(f'36차 GeoTransolver 판정은 **{labels[decision["decision"]]}**. 37차 신규 대조는 {len(seen)}/20건 검산. 독립 시험 미채점.')
    if e["current"]:
        snap.append(f'노트북 본실행 `{e["current"]}` {e["step"]:,}/8,000회.')
    if live and live["key"] not in {r["id"] for r in seen}:
        snap.append(f'최근 노트북 대조 기록 `{live["key"]}` {live.get("state",{}).get("step",0):,}/8,000회.')
    for model,result in q.get("output37",{}).get("decisions",{}).items():
        snap.append(f'{model} 판정은 {labels[result["decision"]]}.')
    counts=e["counts"]
    snap.append(f'본실행 102건 중 검산 승인 {counts.get("verified",0)}건, 이상 확인 {counts.get("investigate",0)}건, '
                f'부모 장부 반영 대기 {counts.get("awaiting_ledger",0)}건, 외부 별도 배정 {counts.get("k2",0)}건.')
    snap.append(f'노트북 조건부 완료 예상은 저전력 {e["limited"]["end"][:16]}, 통상 전력 {e["regular"]["end"][:16]} KST. '
                '보류 해제와 연속 실행을 가정한다. 정적·연구2는 추정치이며 추후 채택에 따른 추가 재실행과 외부 배정은 제외했다.')
    snap.append('시간 비교에는 동시 실행, 절전 구간 중첩, 저전력 및 계측 공백을 제외한다. 기준 파일은 `out/review37/timing.csv`다.')
    snaps=[q["jobs"][k]["score"] for k in plan if k.startswith(("rms36-","rms37-")) and q["jobs"][k].get("score")]
    if seen or snaps:
        snap.extend(["","변형체 검증 설계 평균, 상대 L2와 세 기준선은 %다.",
                     "|모델|예제|시드|조건|L2|RMSE (mm)|0|학습 평균|절점 평균|",
                     "|---|---|---:|---|---:|---:|---:|---:|---:|"])
        snap.extend(rowtext(s) for s in snaps+seen)
    snap+=["","36차 아래 표는 기존 체크포인트 원인 분석과 대조 결과다. 추가 본실행 결과는 위에서 구분한다.",""]
    draft=OUT.with_suffix(".tmp37")
    draft.write_text("\n".join(snap)+"\n"+diagnostic())
    draft.replace(OUT)
    return e


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--follow"]
    with mutex(D/"status.lock"):
        while not (OLD/"release.json").exists() or not (D/"hold.json").exists():
            time.sleep(5)
        while True:
            try:
                result=status()
                print(now(),result["current"],result["step"],result["probes_done"],flush=True)
                if (D/"closure.json").exists() and not result["tasks"]:break
            except (FileNotFoundError,KeyError,ValueError,AssertionError) as err:
                print(now(),repr(err),flush=True)
            time.sleep(115)
