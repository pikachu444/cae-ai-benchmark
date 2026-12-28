"""Render an offline snapshot from a pinned 8k edition and verified 24k records."""
from dataset import *
from html import escape
from io import BytesIO
import zipfile,re
from collections import defaultdict
from contextlib import contextmanager
import msvcrt
@contextmanager
def publication():
    with (BASE/'publication.lock').open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        try:yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
labels={'geotransolver':'GeoTransolver','meshgraphnet_ar':'MeshGraphNet-AR','meshgraphnet':'MeshGraphNet',
        'transolver':'Transolver','figconvunet':'FIGConvUNet','lite-5M':'Crashtral lite-5M','lite-29M':'Crashtral lite-29M'}
def table(head,values,guide=False):
    def row(items,h=False):
        cells=['th' if h or guide and i==0 else 'td' for i in range(len(items))]
        return '<tr>'+''.join('<'+c+'>'+escape(str(x))+'</'+c+'>' for x,c in zip(items,cells))+'</tr>'
    return ('<div class="tw"><table class="num">' if guide else '<table>')+'<thead>'+row(head,True)+'</thead><tbody>'+''.join(row(line) for line in values)+'</tbody></table>'+('</div>' if guide else '')
def one(s,x,y):
    assert s.count(x)==1,x[:80]
    return s.replace(x,y,1)
def mm(n):
    return format(n,'.7f' if n<.001 else '.6f' if n<.1 else '.4f')
def desc(j):return ('연구2 ' if j['track'].startswith('p2_') else '')+j['ex']+' '+labels[j['model']]
def format_pair(j,x):
    return f"{j['base_pct']:.3f}% → {x['relative_pct']:.3f}%, {mm(j['base_mm'])} → {mm(x['rmse_mm'])} mm"
def combined(q,st,results):
    by_id={j['id']:j for j in q}
    cloud={};summary=[];events=[];review=st['review'].copy()
    names={'RESERVED':'배정 확보','SENDING':'제출 확인 중','QUEUED':'GPU 배정 대기','RUNNING':'세션 실행 중',
           'COMPLETE':'출력 수집·검산 중','VERIFIED':'검산 완료','ERROR':'실행 오류','REFUSED':'제출 거절',
           'REVIEW':'검산 보류','NO_QUOTA':'GPU 할당량 갱신 대기','HOLD':'배정 보류','UNSUBMITTED':'제출 전',
           'CANCEL_ACKNOWLEDGED':'취소됨','CANCEL_REQUESTED':'취소 요청됨','NEW_SCRIPT':'시작 대기'}
    for folder_path in sorted((BASE/'kaggle').glob('cae-long42-*')):
        if not (folder_path/'state.json').exists():continue
        info=read(folder_path/'batch.json');v=read(folder_path/'state.json')
        phase=v['state'];name=names.get(phase,'상태 확인 중')
        ids=[i['id'] for i in info['targets']]
        assert info['slug']==folder_path.name
        text=[]
        for k in ids:
            assert k not in cloud and k in by_id and k not in old
            assert (folder(by_id[k])/'STOP').read_text().strip()=='Kaggle '+folder_path.name
            if k in results:assert results[k].get('slug')==folder_path.name
            if k in review and review[k]=='stopped':review.pop(k)
            if k not in results and phase in ('ERROR','REVIEW','REFUSED','CANCEL_ACKNOWLEDGED'):
                review[k]='verification' if phase=='REVIEW' else 'cloud'
            obs=v.get('points',{}).get(k,{})
            cloud[k]=dict(slug=info['slug'],state=phase,checked=v['checked'],**obs)
            entry=desc(by_id[k])
            if phase=='RUNNING' and obs:entry+=f" (최근 검증 {obs['step']:,}회)"
            text.append(entry)
        if phase!='VERIFIED':
            when=datetime.fromisoformat(v['checked'])
            delayed=' · 재확인 필요' if time.time()-when.timestamp()>900 else ''
            summary.append('Kaggle에서 '+', '.join(text)+f" · {name} ({when:%m/%d %H:%M} KST 확인{delayed}).")
        reserved=datetime.fromisoformat(v['reserved'])
        events.append((reserved,[f"Kaggle 배정 ({reserved:%H:%M:%S})",info['slug']+' · '+', '.join(text),
            '노트북에서 동일 조합을 제외함. '+name+' · '+v['checked'][:16].replace('T',' ')+' KST']))
    assert all(k in cloud for k,x in results.items() if x.get('slug'))
    assert not (results.keys() & review.keys())
    assert st['current'] not in cloud or st['stage']!='running'
    checked=sum(bool(v.get('slug')) for v in results.values())
    if cloud and not summary:summary.append(f'Kaggle 배정 {checked}건을 모두 검산했습니다.')
    outstanding=102-len(results)-len(review)
    count=sum(k not in results and k not in review for k in cloud)
    return dict(st,at=stamp(),verified=len(results),review=review,new=len(results)-4,outstanding=outstanding,
                kaggle=cloud,cloud_verified=checked,cloud_outstanding=count,local_outstanding=outstanding-count,
                local_verified=len(results)-checked,cloud_summary=' '.join(summary),local_snapshot=st['at']),events
def build(q,st,results):
    n=len(results); assert st['verified']==n and len(q)==102
    by_id={j['id']:j for j in q}
    when=datetime.fromisoformat(st['at'])
    day=when.strftime('%Y-%m-%d')
    date=f'{when.month}월 {when.day}일 {when:%H:%M} KST'
    assert n+st['outstanding']+len(st['review'])==102
    daily=defaultdict(list)
    for k,v in results.items():
        j=by_id[k]
        assert v['source']==j['source'] and v['id']==k and v['updates']==24000 and v['example']==j['ex'] and v['model']==j['model']
        assert v['reused']==(k in old)
        assert v['convergence'] in ['no_plateau_at_N','plateau_observed']
    assert set(old)<=results.keys()
    first=HERE/'baseline.zip'
    assert sha(first)=='0986d3ecb3614113287a1ef7803274b4038cfac0f6fbf8b6efba7deb0062f5bc'
    with zipfile.ZipFile(first) as z:
        files=z.namelist();orig=[z.read(k).decode('utf8') for k in files]
    r,a,m,w=orig
    tag='<script id="report-data" type="application/json">'
    start=r.index(tag+'{')+len(tag);end=r.index('</script>',start)
    D=json.loads(r[start:end])
    current=by_id.get(st['current'])
    stage=st['stage']
    status=(f"24,000회 학습 102건 중 {n}건을 검산했습니다. 기존 4건과 새로 마친 {n-4}건입니다."
            if n>4 else "24,000회 학습 102건 중 기존 4건을 검산해 반영했습니다. 남은 98건은 노트북에서 한 건씩 실행합니다.")
    if current:
        active={'running':'실행 중','queued':'배정 대기','waiting_for_ac':'전원 연결 대기','waiting_for_memory':'메모리 확보 대기','waiting_for_slot':'기존 작업 종료 대기','waiting_for_disk':'저장 공간 확보 대기','stopped':'중지'}.get(stage,stage)
        status+=f" 노트북에서 {desc(current)} {active} ({st['step']:,}/24,000회)."
    if st.get('cloud_summary'):status+=' '+st['cloud_summary']
    if st['review']:status+=f" 확인이 필요한 {len(st['review'])}건은 집계에서 제외했습니다."
    more=sum(x['convergence']=='no_plateau_at_N' for x in results.values())
    improved=sum(x['relative_pct']<by_id[k]['base_pct'] for k,x in results.items())
    comparison=f"같은 설계로 비교한 {n}건 중 {improved}건에서 8,000회보다 24,000회의 검증 상대 L2 오차가 작았습니다. 24,000회에도 오차가 평탄해지지 않은 경우는 {more}건입니다."
    if n<102:comparison+=' 아직 평가하지 않은 조합에는 이 결과를 적용할 수 없습니다.'
    notes='비교에는 본학습과 같은 E02 설계 40개와 E05 원자료 104개를 사용합니다. E02 설계 52개와 E05 두께 보강 A·B는 별도 실험입니다.'
    D['meta'].update(date=day,version='v2 검증 결과',preview=f'{date} 기준 · {status} 독립 시험 전이므로 신경망의 최종 순위는 정하지 않았습니다.')
    D['summary']['keys'][-1]['t']='8,000회 검산 완료'
    D['summary']['keys']+=[{'v':f'{n}/102','t':'24,000회 검산 완료 (기존 4건 포함)'},{'v':str(102-n),'t':'24,000회 검산 전 (진행 중 포함)'}]
    D['summary']['lead'].append(comparison)
    D['training'].append(['24,000회 후속 학습','설계 분할, 학습률 설정, 시드 41과 배치 1을 유지하고 24,000회 일정으로 처음부터 학습합니다. 200회마다 검증하고 마지막 가중치로 비교합니다. '+notes])
    D['conclusions'][0]='8,000회 본학습을 마친 102건 중 83건에서 검증 오차가 평탄해지지 않았습니다. '+comparison
    D['limits'][1]='8,000회와 24,000회 모두 정해 둔 횟수에서 학습을 마칩니다. 학습을 마친 시점의 오차에는 모델별 수렴 속도의 차이도 반영됩니다. 24,000회 결과는 검산이 끝나는 대로 추가합니다.' if n<102 else '두 학습 횟수 모두 마지막 검증의 오차를 사용했습니다. 학습을 마친 시점의 오차에는 모델별 수렴 속도의 차이도 반영됩니다.'
    D['repro'][-1]=D['repro'][-1].replace('후속 실험은','처음 마친 후속 실험 15건은')
    D['repro'].append(f"24,000회 비교는 {date} 기준입니다. 기존 4건은 long39, 이후 결과는 long42에서 실행 ID별로 검증 형상, 마지막 갱신 횟수, 변위장 및 체크포인트의 일치를 확인했습니다.")
    detail=defaultdict(list)
    for j in q:
        if j['id'] in results:detail[j['ex']].append((j,results[j['id']]))
    guides=[]
    for section,headline,cardset in [(D['s1']['dyn'],'연구1 동적',D['s1']['examples'][:10]),(D['s1']['sta'],'연구1 정적',D['s1']['examples'][10:]),(D['s2'],'연구2 형상 변화',D['s2']['examples'])]:
        section['title']+=' · 8,000회' if section is not D['s1']['sta'] else ' · 신경망 8,000회'
        # Extra detail goes into existing note and example fields. No new report code or CSS.
        pairs=[]
        for card in cardset:
            items=detail[card['id']]
            if not items:continue
            lines=[];short=[]
            for j,x in items:
                model=labels[j['model']]
                mark='△' if x['convergence']=='no_plateau_at_N' else ''
                lines.append(model+' '+format_pair(j,x)+mark)
                short.append(f"{model} {x['relative_pct']:.3f}%{mark} ({mm(x['rmse_mm'])} mm)")
                pairs.append([j['ex'],model,f"{j['base_pct']:.3f}",f"{x['relative_pct']:.3f}"+mark,mm(j['base_mm']),mm(x['rmse_mm'])])
            card['note']=((card.get('note') or '')+' 8,000회 → 24,000회 검증 결과 · '+' / '.join(lines)).strip()
            section['notes'].append('24,000회 · '+card['id']+' '+card['name']+' · '+', '.join(short))
        count=sum(len(t['vals'].keys() & {'geo','mgn','mgnar','trans','fig','cs','cm'}) for t in section['rows'])
        section['notes'].insert(0,f"24,000회 검산 {len(pairs)}/{count}건. 표와 막대는 8,000회 신경망 결과입니다. 아래의 24,000회 값은 검증 상대 L2 오차와 RMSE이며, △는 해당 시점까지 오차가 평탄해지지 않았다는 뜻입니다.")
        if pairs:guides.append('<h3>'+headline+' · 업데이트 횟수별 검증 오차</h3>'+table(['예제','알고리즘','8,000회 (%)','24,000회 (%)','8,000회 (mm)','24,000회 (mm)'],pairs,True))
    r=r[:start]+json.dumps(D,ensure_ascii=False,indent=1,allow_nan=False)+r[end:]
    insert='<h3>8,000회와 24,000회 비교</h3><p>'+date+' 기준 · '+status+'</p><p>'+comparison+'</p><p class="small">'+notes+' 표의 %는 검증 상대 L2 오차, mm는 검증 RMSE입니다. △는 24,000회까지도 오차가 평탄해지지 않았다는 뜻입니다. 두 실험 모두 시드 41과 마지막 가중치를 사용했습니다.</p>'+''.join(guides)
    a=one(a,'줄었습니다.</p></section>\n<section id="mgn">','줄었습니다.</p>'+insert+'</section>\n<section id="mgn">')
    w=one(w,'현재 상태 (12월 28일 00:48 KST)',f'현재 상태 ({date})')
    w=one(w,'현재-상태-12월-28일-0048',when.strftime('현재-상태-%m월-%d일-%H%M'))
    w=one(w,'동일 조건의 결과는 다시 쓰며, 24,000회 확대 범위는 미정입니다.',status+' '+notes)
    for k,x in sorted(results.items(),key=lambda item:item[1]['ended']):
        if k in old:continue
        dt=datetime.fromisoformat(x['finished']);j=by_id[k]
        location='Kaggle T4' if x.get('slug') else '노트북'
        daily[dt.date()].append([desc(j)+f' ({dt:%H:%M:%S})',f"{location} · {k} · {j['train_count']}개 학습, {len(j['val'])}개 검증",'8,000회 → 24,000회 · '+format_pair(j,x)+' · '+('정체 관찰' if x['convergence']=='plateau_observed' else '정체 미관찰')])
    header=['작업','이유와 결정','결과']
    today=datetime(2026,12,28).date()
    daily[today].insert(0,['24,000회 순차 학습 시작 (01:14:29)','기존 E01·E05의 lite-5M과 Transolver 4건을 재사용. '+notes,'나머지 98건을 노트북에 한 건씩 배정. E01 FIGConvUNet부터 시작함'])
    if st.get('kaggle'):
        daily[today].append(['Kaggle 기존 대기 2건 취소 (06:38 확인)','12월 22일 제출한 cae-v16-crash-impact와 cae-v16-r28-phone의 버전 1','두 건 모두 취소 확인 (CANCEL_ACKNOWLEDGED). 기존 학습 결과는 그대로 보존함'])
    for dt,row in sorted(st.get('cloud_events',[])):daily[dt.date()].append(row)
    blocks=''
    for dt,group in sorted(daily.items()):
        if dt==today:
            pos=w.index('</tbody></table>',w.index('<h2 id="12월-28일-검증-결과-반영">'))
            w=w[:pos]+table(header,group).split('<tbody>')[1].split('</tbody>')[0]+w[pos:]
        else:
            blocks+=f'<h2 id="long-{dt}">{dt.month}월 {dt.day}일 · 24,000회 학습</h2>'+table(header,group)+'\n'
    w=one(w,'<h2 id="결과물-위치">',blocks+'<h2 id="결과물-위치">')
    # Only confirmed problems are recorded. A running job is not counted as a mistake.
    extra='<p>24,000회 후속 학습 · '+date+f' 기준으로 {n}건의 검산을 마쳤습니다. 실행별 결과는 <a href="CAE_worklog.html">작업일지</a>에 기록합니다.</p>'
    if st['review']:
        errs=[[desc(by_id[k]),'결과 반영 보류','검산 불일치' if v=='verification' else '실행 중단 원인 미확인','원본 실행 기록 보존. 수동 확인 전 집계에서 제외'] for k,v in st['review'].items()]
        extra+='<h3>24,000회 확인 대기</h3>'+table(['대상','영향','원인','조치'],errs)
    m=one(m,'<h3 id="12월-27일">',extra+'<h3 id="12월-27일">')
    docs=[r,a,m,w]
    assert len(detail)>0 and sum(len(v) for v in detail.values())==n
    assert all(j['id'] in w for j in q if j['id'] in results and j['id'] not in old)
    for text,source in zip(docs,orig):
        assert re.findall(r'<style.*?</style>',text,re.S)==re.findall(r'<style.*?</style>',source,re.S)
        assert re.findall(r'<script>.*?</script>',text,re.S)==re.findall(r'<script>.*?</script>',source,re.S)
        assert '24,000회 확대 범위는 미정' not in text
    data={name:txt.encode('utf8') for name,txt in zip(files,docs)}
    stream=BytesIO()
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for k,b in data.items():archive.writestr(k,b)
    with zipfile.ZipFile(stream) as z:assert z.testzip() is None
    data['CAE_20261228.zip']=stream.getvalue()
    return data
def publish():
    with publication():
        st=read(BASE/'current.json')
        q=jobs()
        results={p.stem:read(p) for p in (BASE/'verified').glob('*.json')}
        st,events=combined(q,st,results)
        dump(BASE/'unified.json',st)
        data=build(q,dict(st,cloud_events=events),results)
        from trends42 import make_trends
        trends=make_trends(q,results,datetime.fromisoformat(st['at']),labels)
        checks={}
        for name,b in data.items():
            dest=PROJECT/'outputs'/name
            atomic(dest,b)
            checks[name]=sha(dest)
            assert checks[name]==hashlib.sha256(b).hexdigest()
        dest=PROJECT/'outputs'/'CAE_24k_trends.html'
        atomic(dest,trends)
        assert sha(dest)==hashlib.sha256(trends).hexdigest()
        dump(BASE/'trends.json',dict(at=stamp(),verified=len(results),file=dest.name,sha256=sha(dest)))
        dump(BASE/'published.json',dict(at=stamp(),as_of=st['at'],verified=len(results),current=st['current'],step=st['step'],kaggle=st['kaggle'],files=checks))
        print(st['at'],len(results),st['current'],st['step'],'HTML + ZIP OK',flush=True)
