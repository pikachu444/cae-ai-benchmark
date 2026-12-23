"""Produce only aggregate development diagnostics. No independent score paths."""
import sys,statistics,math,hashlib
from context import rows,rd,sha,V,table,now,commit,dump
from policy36 import ROOT as D,SETS,TASKS,key
from aggregate36 import EX,detail,complete
from guard34 import PC

def official():
    root=V/'out/review24/official'
    tree=rd(root/'tree.json')
    assert tree['sha']=='84ffe103a9e228335ca59987ed3674c0c2715195'
    for n in ['conf/bumper_geotransolver_time_conditional.yaml','datapipes/datapipe.py','models/rollout.py','train.py','conf/training/default.yaml','metrics/losses.py']:
        b=(root/n).read_bytes()
        digest=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        assert next(x for x in tree['tree'] if x['path']=='examples/structural_mechanics/crash/'+n)['sha']==digest

def previous(ex):
    jobs=rd(PC/'owners.json')['jobs']
    (k,)=[k for k,j in jobs.items() if j['spec']['ex']==ex and j['spec']['model']=='geotransolver' and j.get('score')]
    j=jobs[k]
    work=V/'out/review21'/k
    assert sha(work/'verified.json')==j['score']['verified']
    assert sha(work/'result.json')==rd(work/'verified.json')['result']
    return j['score'],rd(work/'result.json')

def describe():
    official()
    head=['|예제|학습 수|검증 수|학습 L2|검증 L2|0|학습 평균|절점 평균|검증 RMSE (mm)|진폭비|CPU 최대차 (mm)|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    curves=[]
    unit=[]
    for ex in sorted(EX):
        s,r=previous(ex)
        d=rd(D/'signal'/(ex+'.json'))
        _,a=detail(ex)
        assert abs(s['pooled_mm']-a['rmse'])<1e-7
        train,delta='계산 중','계산 중'
        if (D/ex/'done.json').exists():
            t,v=complete(ex)
            assert abs(s['case_pct']-v['relative_pct'])<1e-6
            train=f"{t['relative_pct']:.2f}"
            delta=f"{v['delta']:.7f}"
        head.append(f"|{ex}|{d['train']}|{d['val']}|{train}|{s['case_pct']:.2f}|100|{s['train_mean']:.2f}|{s['matched_mean']:.2f}|{s['case_mm']:.3f}|{a['amp']:.3f}|{delta}|")
        assert len(r['trace'])==40 and r['supervised_times']==r['updates']==8000
        for n,item in enumerate(r['trace'],1):
            assert math.isclose(item['lr'][0],3e-7+.5*(.00005-3e-7)*(1+math.cos(n*math.pi/40)),rel_tol=1e-7)
            curves.append(dict(ex=ex,zero=s['zero'],train_mean=s['train_mean'],matched_mean=s['matched_mean'],**item))
        unit.append(dict(ex=ex,**{k:d[k] for k in ('pool','rms_mm','max_z','scale','std')},amp=a['amp'],other_norm=a['other_norm']))
    table(D/'curves_all.csv',curves)
    table(D/'units.csv',unit)
    return '\n'.join(head)

def diagnostic():
    text=describe()
    p=D/'forecast.json'
    body='### 36차 GeoTransolver 원인 점검\n\n'
    body+='검증과 학습의 변형체 변위 상대 L2는 설계별 산술평균(%)이다. 진폭비는 전체 변형체 검증 성분을 합친 예측 RMS / 해석 RMS다. 학습 평균과 절점 평균은 같은 검증 설계의 기준선이다.\n\n'+text+'\n\n'
    if (D/'pairs.csv').exists():
        body+='출력 척도 비교는 본실행과 분리했다. 기준선은 위 표와 동일하다.\n\n|예제|시드|조건|검증 L2 (%)|0|학습 평균|절점 평균|\n|---|---:|---|---:|---:|---:|---:|\n'
        for row in rows(D/'pairs.csv'):
            body+=f"|{row['ex']}|{row['seed']}|{row['arm']}|{float(row['case_pct']):.3f}|100|{float(row['train_mean']):.2f}|{float(row['matched_mean']):.2f}|\n"
    return body

if __name__=='__main__':
    assert sys.argv[1:]==['--summary']
    text=diagnostic()
    path=D/'development.md'
    path.write_text(text)
    print(text)
