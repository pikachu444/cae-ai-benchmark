"""Read local receipts only. Feed the existing private status publisher during the six comparisons."""
import sys,time,fcntl
from datetime import datetime, timezone,timedelta
from report36 import diagnostic
from policy36 import ROOT as D
from context import V,rd,sha,rows

OUT=V/'out/status00-!000000000000000036.md'

def report():
    if (D/'release.json').is_file():
        return False
    x=rd(D/'live.json')
    w=D/'gpu'/x['key']
    assert x['job']['manifest']==sha(w/'manifest.json')
    assert x['job']['session']==rd(w/'manifest.json')['session']
    f=D/'pairs.csv'
    completed=len(rows(f))-2 if f.exists() else 0
    stamp=datetime.fromisoformat(x['at']).astimezone(timezone(timedelta(hours=9)))
    text=diagnostic()+f"""
{stamp:%m월 %d일 %H시 %M분} KST 관측. 36차 대조 6건 중 {completed}건 회수·검산. 최근 노트북 기록은 `{x['key']}` {x.get('state',{}).get('step',0):,}/8,000회다. 대조 중에는 같은 GPU의 본실행 대기열이 직전 작업의 종료 지점에서 대기한다. 전력·절전 설정은 유지했다. 독립 시험 미채점.
"""
    tmp=OUT.with_suffix('.next')
    tmp.write_text(text)
    tmp.replace(OUT)
    return True

if __name__=='__main__':
    assert sys.argv[1:]==['--observe']
    with (D/'drive.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while report():
            time.sleep(105)
