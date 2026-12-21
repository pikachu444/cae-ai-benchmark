"""Fill the last report-data block. This never publishes drafts or reads leaderboard preview scores."""
from draft import *
from case_summary import ci
from protocol import seeds
import math,copy
out=V/'out/html_v2'
keys={'crashtral_s':'cs','crashtral_m':'cm','meshgraphnet_ar':'mgnar','meshgraphnet':'mgn','transolver':'trans','geotransolver':'geo','figconvunet':'fig','chidenn':'ch','hidenn_td':'td','pod180':'pod'}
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
 ns=seeds(e) if len(e)==3 and m not in ('ch','td','pod') else [0] if m in ('ch','td','pod')else [41]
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
 j['training']=[['배치 크기','동적 4'],['학습률','전 동적 신경망 E04·E08 검증, 3개 후보 각 1,600 step'],['학습 예산','동적 최대 40,000 step, 수렴 우선, 감사 중 실행 보류'],['조기 종료','준비 30 step 뒤 최소 1,600 step, 인내 8회'],['체크포인트 선택','검증 변형체 상대 L2'],['시드','선행 E04·E08 직접 예측은 3시드 배정, 나머지 1시드, E02·E06·E10은 3시드 예정'],['학습 장비','Kaggle T4 및 RTX 3060']]
 j['conclusions']=[];j['limits']=['C-HiDeNN과 HiDeNN-TD는 자체 구현입니다.','연구2의 구조 제외 시험은 예제당 4개 설계입니다.']
 j['repro']=['집계 코드 '+commit(),'분할 '+sha(V/'conf/index.csv'),'연구2 분할 '+sha(B/'conf/split.csv')]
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
