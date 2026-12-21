"""Fill the last report-data block. This never publishes drafts or reads leaderboard preview scores."""
from draft import *
from case_summary import ci

import math,copy
out=V/'out/html_v2'
keys={'lite-5M':'cs','lite-29M':'cm','meshgraphnet_ar':'mgnar','meshgraphnet':'mgn','transolver':'trans','geotransolver':'geo','figconvunet':'fig','chidenn':'ch','hidenn_td':'td','pod180':'pod'}
def expected(e):
 if len(e)==2 and not e.startswith('E'):return {a['key']for a in rows(B/'conf/split.csv')if a['case']==e and a['split']=='structure'}
 if len(e)==2:return set(rd(REP/(e+'.json'))['split']['test'])
 return {a['run_id']for a in rows(V/'conf/index.csv')if a['split']=='test' and a['run_id'].startswith(e+'_')}
def value(e,m,arr):
 groups={}
 for a in arr:
  group=groups.setdefault(a['case'],{})
  seed=int(a['seed']);assert seed not in group and math.isfinite(float(a['rel_pct'])) and float(a['rel_pct'])>=0
  group[seed]=float(a['rel_pct'])
 assert set(groups)==expected(e)
 ns=[0] if m in ('ch','td','pod') else [41]
 assert all(sorted(r)==ns for r in groups.values())
 v=ci([sum(groups[k].values())/len(ns)for k in sorted(groups)])
 flag='‡'if any(a['stop']in ('failed','worse_than_mean')for a in arr)else '†'if any(a['stop']=='step_cap' for a in arr)else ''
 return dict(**v,flag=flag,sig=True)
def flags(vals):
 good=[v for v in vals.values()if v is not None and v['flag']!='‡']
 if len(good)<2:return
 winner=min(good,key=lambda a:a['v'])
 for v in good:
  if v is not winner and v['lo']<=winner['hi']:v['sig']=False
def render(dst,verified):
 src=html.read_bytes();before,b=src.rsplit(marker.encode(),1);raw,after=b.split(b'</script>',1)
 j=json.loads(raw);f=rd(dest/'facts.json')
 j['meta'].update(date=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%Y-%m-%d'),version='v2 · 검산 자료',preview='기준해와 분할을 확인한 결과만 표시합니다. 빈칸은 미측정 또는 미검증입니다.')
 j['summary']['lead']=['연구1은 해석 조건에 따른 예측력을, 연구2는 형상 변화에 대한 일반화를 비교합니다.','상용 HiDeNN-AI의 측정값은 없습니다.']
 lr=V/'out/review10/cae-p1-expand-v10/verified.json'
 rates='확장 탐색 중'
 if lr.exists():
  assert rd(lr)['extension_sha']==sha(lr.parent/'validation.csv')
  rates=', '.join(k+' '+format(d['rate'],'.4g')+(' (경계)' if d['edge'] else '') for k,d in rd(lr)['selected'].items())
 j['training']=[['배치 크기','1'],['학습률','E03·E07·E10 검증, 후보당 800회, 예제별 상대 L2 비의 기하평균 최소. '+rates],['학습 예산','실행마다 8,000회 갱신, 처리 샘플·감독 시점 별도 기록'],['수렴 기록','200회마다 검증, 워밍업 이후 개선 0.2% 미만 8회 연속 정체 여부만 기록'],['체크포인트 선택','8,000회 종료 시점'],['시드','신경망 1시드(41)'],['학습 장비','Kaggle T4']]
 j['conclusions']=[]
 j['limits']=['C-HiDeNN과 HiDeNN-TD는 자체 구현입니다.','연구2의 구조 제외 시험은 예제당 4개 설계입니다.',
  'E03 FIGConvUNet 격자 범위 대조에서 원 범위의 검증 상대 L2는 40.931%, 학습 경계에 5% 여유를 둔 범위는 42.627%였습니다. 원 범위가 1.696%p 낮았습니다(95% 짝지은 부트스트랩 구간 1.201~2.241%p, 15건, 시드 41, 학습률 2e−4, 800회, 두 조건 모두 축 교정). E10 격자 이탈을 고려해 기본은 학습 경계 +5%로 유지했습니다. 이 대조는 독립 시험과 학습률 선정에서 제외했습니다.']
 j['repro']=['집계 코드 '+commit(),'분할 '+sha(V/'conf/index.csv'),'연구2 분할 '+sha(B/'conf/split.csv')]
 if lr.exists(): j['repro'].append('학습률 선택 '+sha(lr))
 j['s1']['sub']='연구1 동적과 정적 결과를 분리합니다.'
 panels=[j['s1']['dyn'],j['s1']['sta'],j['s2']]
 for section in [j['s1'],j['s2']]:
  for r in section['examples']:
   e=r['id'];facts=f[e];counts=facts['counts']
   image='figures/'+e+'_compare.png';fig=dst.parent/image;meta=fig.with_suffix('.json')
   if not (fig.is_file() and meta.is_file() and rd(meta).get('version')=='v2' and rd(meta)['sha']==sha(fig) and rd(meta).get('checkpoint_sha256') and (e not in ['E09','E10']or rd(meta).get('rigid_hidden')is True)):image=''
   r.update(desc=facts['desc'],vars=facts['vars'],split=facts.get('split') or ('학습 %d · 검증 %d · 시험 %d'%tuple(counts)),img=image,note='')
 j['summary']['figure']['img']=''
 for panel,title in zip(panels,['동적 변형체 상대 L2 (%)','정적 변위장 상대 L2 (%)','구조 제외 형상 상대 L2 (%)']):
  panel['title']=title;panel['notes']=['† 예산 상한 종료. ‡ 학습 실패 또는 평균 예측보다 큰 오차. 시드 평균 뒤 시험 케이스를 5,000회 재표본했습니다.']
  for row in panel['rows']:
   e=row['ex'].split()[0]
   vals=row['vals']={m:None for m in panel['cols'] if m!='|'}
   for m in vals:
    if (e,m)in verified:vals[m]=value(e,m,verified[e,m])
   flags(vals)
 payload=json.dumps(j,ensure_ascii=False,allow_nan=False,indent=1).replace('<',r'\u003c').encode()
 result=before+marker.encode()+b'\n'+payload+b'\n</script>'+after
 assert result.split(marker.encode())[:-1]==src.split(marker.encode())[:-1]
 assert result.rsplit(marker.encode(),1)[1].split(b'</script>',1)[1]==after
 assert json.loads(result.rsplit(marker.encode(),1)[1].split(b'</script>',1)[0])==j
 dst.write_bytes(result);return j
if __name__=='__main__':
 evidence={};proof={}
 for meta in sorted((V/'out/published_metrics').glob('*/*/verification.json')):
  m=rd(meta);path=meta.parent/'cases.csv'
  assert m['verified'] and m['unit']=='%' and m['selection'] in ('body_relative_l2','physical_solver','POD','TD')
  assert m['sha']==sha(path) and m['version']=='v2'
  if m['example']=='E9':assert m['reference']==sha(V/'out/E9_new_reference/manifest.json')
  key=m['example'],keys[m['model']];assert key not in evidence
  evidence[key]=rows(path);proof[str(key)]=sha(meta)
 path=out/('build_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
 record(path,dict(html=sha(html),facts=sha(dest/'facts.json'),proof=proof,method='case bootstrap',reps=5000))
 target=path/'CAE_report_v2.html';j=render(target,evidence)
 assert sum(v is not None for p in (j['s1']['dyn'],j['s1']['sta'],j['s2'])for r in p['rows']for v in r['vals'].values())==len(evidence)
 print('JSON only, fixed prefix and suffix, verified cells',len(evidence),sha(target))
